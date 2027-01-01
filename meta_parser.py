#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
meta_parser.py — 原图元数据深度解析器
支持：
1. NovelAI V3 / V4 / V4.5 / V5 标准 PNG 块（Comment / Description / Source）
2. NovelAI 隐写 Alpha 通道元数据（stealth_pngcomp / stealth_pnginfo，gzip/明文 LSB）
3. SD WebUI / Forge（parameters）与 ComfyUI（prompt / workflow）
4. WebP / JPEG EXIF 注释提取
5. 提示词拆解为：正向意图标签集（intended_tags）、负向排除标签集（negative_tags）、角色槽位与生成参数
"""

from __future__ import annotations

import gzip
import io
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

STEALTH_MAGIC_COMP = b"stealth_pngcomp"
STEALTH_MAGIC_INFO = b"stealth_pnginfo"
STEALTH_RGB_COMP = b"stealth_rgbcomp"
STEALTH_RGB_INFO = b"stealth_rgbinfo"

# NovelAI / SD 权重与语法清洗正则
NAI_WEIGHT_RE = re.compile(r"(-?\d+(?:\.\d+)?)::(.*?)::", re.DOTALL)
SD_WEIGHT_RE = re.compile(r"\(([^():]+):(-?\d+(?:\.\d+)?)\)")
TAG_PREFIX_RE = re.compile(r"^(?:source#|target#|mutual#|artist:|character:|copyright:|meta:|style:)", re.IGNORECASE)

# 非内容类：质量词 / 画风渲染词 / 材质光影词 / 媒介词 / 通用负向样板词（不纳入“提示词还原度/漏画/漂移”评价体系）
NON_VISUAL_META_WORDS = {
    # 质量与美学评分词
    "masterpiece", "best_quality", "high_quality", "great_quality", "amazing_quality",
    "good_quality", "normal_quality", "low_quality", "worst_quality", "bad_quality",
    "very_aesthetic", "aesthetic", "displeasing", "very_displeasing", "absurdres",
    "highres", "incredibly_absurdres", "huge_filesize", "lowres", "newest", "recent",
    "latest", "old", "early", "mid", "2020", "2021", "2022", "2023", "2024", "2025",
    "2026", "2027", "year_2023", "year_2024", "year_2025", "year_2026", "year_2027",
    # 分级与审查词
    "general", "sensitive", "sfw",
    # 画风 / 媒介 / 线稿 / 渲染手法词
    "realistic", "photorealistic", "hyperrealistic", "real", "photo", "photo_(medium)",
    "photography", "animation", "anime", "anime_style", "anime_coloring", "anime_screenshot",
    "official_art", "official_style", "game_cg", "illustration", "digital_media",
    "traditional_media", "watercolor", "watercolor_(medium)", "oil_painting", "painting",
    "painting_(medium)", "acrylic_paint", "colored_pencil", "sketch", "rough_sketch",
    "lineart", "no_lineart", "thick_lineart", "thin_lineart", "colored_lineart", "outline",
    "flat_color", "cel_shading", "soft_shading", "painterly", "impasto", "pixel_art",
    "retro_artstyle", "1990s_(style)", "1980s_(style)", "2000s_(style)", "chibi_inset",
    "3d", "cgi", "render", "blender", "unreal_engine", "ray_tracing", "monochrome", "greyscale",
    # 光学 / 景深 / 后期滤镜 / 材质光影修饰词
    "depth_of_field", "bokeh", "blurry", "blurry_background", "blurry_foreground",
    "motion_blur", "sharp_focus", "focus", "chromatic_aberration", "film_grain", "noise",
    "scan_artifacts", "jpeg_artifacts", "compression_artifacts", "dithering", "halftone",
    "screentone", "bloom", "glow", "lens_flare", "light_rays", "sunbeam", "god_rays",
    "cinematic_lighting", "dramatic_lighting", "volumetric_lighting", "soft_lighting",
    "natural_lighting", "ambient_lighting", "studio_lighting", "backlighting", "rim_lighting",
    "chiaroscuro", "high_contrast", "contrast", "saturation", "vibrant", "pastel_colors",
    "warm_lighting", "cool_lighting", "colorful", "limited_palette", "dark_theme", "light_theme",
    "shiny", "shiny_skin", "shiny_hair", "glossy", "glossy_skin", 
    "wet_skin", "subsurface_scattering", "detailed", "highly_detailed", "intricate_details",
    "detailed_background", "detailed_face", "detailed_eyes", "beautiful_detailed_eyes",
    # 文字 / 水印 / 负向解剖样板词
    "no_text", "text", "english_text", "japanese_text", "chinese_text", "korean_text",
    "commentary", "commentary_request", "translated", "translation_request", "dated",
    "signature", "watermark", "web_address", "username", "artist_name", "twitter_username",
    "patreon_username", "weibo_username", "logo", "too_many_watermarks", "sample_watermark",
    "bad_anatomy", "bad_hands", "bad_feet", "bad_proportions", "artistic_error",
    "extra_digits", "fewer_digits", "missing_fingers", "extra_fingers", "fused_fingers",
    "mutated_hands", "poorly_drawn_hands", "poorly_drawn_face", "mutation", "deformed",
    "ugly", "error", "cropped", "out_of_frame", "duplicate", "morbid", "mutilated",
    "negative_space", "blank_page", "border", "white_border", "black_border", "letterboxed",
    "pillarboxed", "multiple_views",
}


def _decode_stealth_bits(bits: np.ndarray) -> Optional[Dict[str, Any]]:
    """从按列扫描提取出的 1D uint8 (0/1) 位流中解码 NovelAI stealth_pngcomp/info。"""
    if bits.size < 152:  # 15 bytes magic (120 bits) + 4 bytes length (32 bits)
        return None
    magic_bytes = np.packbits(bits[:120]).tobytes()
    if magic_bytes not in (STEALTH_MAGIC_COMP, STEALTH_MAGIC_INFO, STEALTH_RGB_COMP, STEALTH_RGB_INFO):
        return None
    length_bytes = np.packbits(bits[120:152]).tobytes()
    bit_len = int.from_bytes(length_bytes, "big")
    if bit_len <= 0 or 152 + bit_len > bits.size:
        return None
    payload_bits = bits[152 : 152 + bit_len]
    payload_bytes = np.packbits(payload_bits).tobytes()
    try:
        if magic_bytes in (STEALTH_MAGIC_COMP, STEALTH_RGB_COMP):
            raw_text = gzip.decompress(payload_bytes).decode("utf-8", errors="replace")
        else:
            raw_text = payload_bytes.decode("utf-8", errors="replace")
        return json.loads(raw_text)
    except Exception:
        return None


def extract_stealth_nai_metadata(img: Image.Image) -> Optional[Dict[str, Any]]:
    """快速提取 NovelAI Alpha / RGB 隐写元数据（列优先 LSB 扫描）。"""
    try:
        if img.mode == "RGBA":
            arr = np.asarray(img)
            # NovelAI 隐写按列 (x 从 0 到 W-1, y 从 0 到 H-1) 取 Alpha 通道最低位
            alpha_lsb = (arr[:, :, 3].T.reshape(-1) & 1).astype(np.uint8)
            res = _decode_stealth_bits(alpha_lsb)
            if res is not None:
                return res
        # RGB 隐写兜底
        rgb = np.asarray(img.convert("RGB"))
        # 列优先交错 R, G, B 最低位
        rgb_t = np.transpose(rgb, (1, 0, 2)).reshape(-1)
        rgb_lsb = (rgb_t & 1).astype(np.uint8)
        return _decode_stealth_bits(rgb_lsb)
    except Exception:
        return None


def normalize_tag(raw: str) -> str:
    """将单个标签标准化为小写下划线形式。"""
    s = raw.strip()
    if not s:
        return ""
    # 去掉 NAI/SD 括号
    s = s.strip("{}[]()\"' ")
    s = TAG_PREFIX_RE.sub("", s).strip()
    # 如果包含多句英文自然语言（超过 5 个词或带句号），不视为 Danbooru tag
    if "." in s or "!" in s or "?" in s or "。" in s or len(s.split()) > 5:
        return ""
    # 过滤纯中文/日文句子（留给自然语言文本栏，不混入 tag 集）
    if re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", s):
        return ""
    s = re.sub(r"\s+", "_", s.lower())
    s = s.strip("_,-")
    if len(s) < 2 or s.isdigit():
        return ""
    return s


def extract_tags_from_prompt(text: str) -> Tuple[List[str], List[str], List[str]]:
    """
    从提示词文本中提取：
    - positive_tags: 正向意图 Danbooru 标签（去重保序）
    - inline_negative_tags: 通过 `-1::...::` 写在正向框里的负权重标签
    - prose_segments: 自然语言长句段落（方便展示与语义检索）
    """
    if not text:
        return [], [], []

    pos_tags: List[str] = []
    neg_tags: List[str] = []
    prose: List[str] = []
    seen_pos = set()
    seen_neg = set()

    def _add_chunk(chunk: str, target_neg: bool = False) -> None:
        # 按逗号、竖线、换行拆分
        for part in re.split(r"[,|\n]+", chunk):
            raw = part.strip()
            if not raw:
                continue
            # 检查 SD 权重语法 (tag:1.2)
            m_sd = SD_WEIGHT_RE.fullmatch(raw)
            if m_sd:
                raw = m_sd.group(1).strip()
                w = float(m_sd.group(2))
                if w < 0:
                    target_neg = True
            t = normalize_tag(raw)
            if t:
                if target_neg:
                    if t not in seen_neg:
                        seen_neg.add(t)
                        neg_tags.append(t)
                else:
                    if t not in seen_pos:
                        seen_pos.add(t)
                        pos_tags.append(t)
            else:
                if len(raw) >= 12 and not raw.startswith("{"):
                    prose.append(raw)

    # 先剥离 NAI 显式权重块 `w::content::`
    cursor = 0
    for m in NAI_WEIGHT_RE.finditer(text):
        if m.start() > cursor:
            _add_chunk(text[cursor : m.start()], target_neg=False)
        weight = float(m.group(1))
        inner = m.group(2)
        _add_chunk(inner, target_neg=(weight < 0))
        cursor = m.end()
    if cursor < len(text):
        _add_chunk(text[cursor:], target_neg=False)

    return pos_tags, neg_tags, prose


def _parse_nai_comment_obj(comment_obj: Dict[str, Any], desc_fallback: str = "") -> Dict[str, Any]:
    """解析 NovelAI V3 / V4 / V4.5 / V5 的 Comment JSON 对象。"""
    base_prompt = ""
    char_prompts: List[str] = []
    neg_prompt = ""

    v4p = comment_obj.get("v4_prompt")
    if isinstance(v4p, dict):
        cap = v4p.get("caption") or {}
        base_prompt = str(cap.get("base_caption") or "").strip()
        for cc in cap.get("char_captions") or []:
            if isinstance(cc, dict):
                c_txt = str(cc.get("char_caption") or "").strip()
                if c_txt:
                    char_prompts.append(c_txt)
    if not base_prompt:
        base_prompt = str(comment_obj.get("prompt") or desc_fallback or "").strip()

    v4n = comment_obj.get("v4_negative_prompt")
    if isinstance(v4n, dict):
        ncap = v4n.get("caption") or {}
        neg_parts = [str(ncap.get("base_caption") or "").strip()]
        for cc in ncap.get("char_captions") or []:
            if isinstance(cc, dict) and cc.get("char_caption"):
                neg_parts.append(str(cc.get("char_caption")).strip())
        neg_prompt = ", ".join([p for p in neg_parts if p])
    if not neg_prompt:
        neg_prompt = str(comment_obj.get("uc") or "").strip()

    combined_positive = "\n".join([base_prompt] + [f"|{c}" for c in char_prompts]).strip()

    pos_tags, inline_neg, prose = extract_tags_from_prompt(combined_positive)
    neg_tags_raw, _, _ = extract_tags_from_prompt(neg_prompt)
    all_neg = list(dict.fromkeys(inline_neg + neg_tags_raw))

    params = {
        "seed": comment_obj.get("seed"),
        "steps": comment_obj.get("steps"),
        "scale": comment_obj.get("scale"),
        "sampler": comment_obj.get("sampler"),
        "noise_schedule": comment_obj.get("noise_schedule"),
        "sm": comment_obj.get("sm"),
        "sm_dyn": comment_obj.get("sm_dyn"),
        "cfg_rescale": comment_obj.get("cfg_rescale"),
        "width": comment_obj.get("width"),
        "height": comment_obj.get("height"),
    }
    params = {k: v for k, v in params.items() if v is not None}

    return {
        "source_engine": "NovelAI",
        "base_prompt": base_prompt,
        "char_prompts": char_prompts,
        "full_positive": combined_positive,
        "negative_prompt": neg_prompt,
        "intended_tags": pos_tags,
        "negative_tags": all_neg,
        "prose_segments": prose,
        "params": params,
    }


def _parse_a1111_parameters(raw: str) -> Dict[str, Any]:
    """解析 SD WebUI / Forge 的 parameters 字符串。"""
    neg_idx = raw.find("Negative prompt:")
    steps_idx = raw.find("\nSteps:")
    if steps_idx == -1:
        steps_idx = raw.find("Steps:")

    pos_str = raw
    neg_str = ""
    param_str = ""

    if neg_idx != -1:
        pos_str = raw[:neg_idx].strip()
        if steps_idx != -1 and steps_idx > neg_idx:
            neg_str = raw[neg_idx + len("Negative prompt:") : steps_idx].strip()
            param_str = raw[steps_idx:].strip()
        else:
            neg_str = raw[neg_idx + len("Negative prompt:") :].strip()
    elif steps_idx != -1:
        pos_str = raw[:steps_idx].strip()
        param_str = raw[steps_idx:].strip()

    pos_tags, inline_neg, prose = extract_tags_from_prompt(pos_str)
    neg_tags_raw, _, _ = extract_tags_from_prompt(neg_str)
    all_neg = list(dict.fromkeys(inline_neg + neg_tags_raw))

    params: Dict[str, Any] = {}
    if param_str:
        for item in param_str.split(","):
            if ":" in item:
                k, v = item.split(":", 1)
                params[k.strip()] = v.strip()

    return {
        "source_engine": "SD-WebUI",
        "base_prompt": pos_str,
        "char_prompts": [],
        "full_positive": pos_str,
        "negative_prompt": neg_str,
        "intended_tags": pos_tags,
        "negative_tags": all_neg,
        "prose_segments": prose,
        "params": params,
    }


def _parse_comfyui_prompt(prompt_str: str) -> Dict[str, Any]:
    """从 ComfyUI prompt JSON 中抽取 CLIPTextEncode 正负提示词。"""
    try:
        graph = json.loads(prompt_str)
    except Exception:
        return {}
    if not isinstance(graph, dict):
        return {}
    texts: List[str] = []
    for _, node in graph.items():
        if not isinstance(node, dict):
            continue
        cls = str(node.get("class_type") or "")
        inputs = node.get("inputs") or {}
        if "Text" in cls or "Prompt" in cls or "CLIP" in cls:
            t = inputs.get("text") or inputs.get("positive") or inputs.get("string")
            if isinstance(t, str) and t.strip():
                texts.append(t.strip())
    pos_str = texts[0] if texts else ""
    neg_str = texts[1] if len(texts) > 1 else ""
    pos_tags, inline_neg, prose = extract_tags_from_prompt(pos_str)
    neg_tags_raw, _, _ = extract_tags_from_prompt(neg_str)
    return {
        "source_engine": "ComfyUI",
        "base_prompt": pos_str,
        "char_prompts": [],
        "full_positive": pos_str,
        "negative_prompt": neg_str,
        "intended_tags": pos_tags,
        "negative_tags": list(dict.fromkeys(inline_neg + neg_tags_raw)),
        "prose_segments": prose,
        "params": {"nodes": len(graph)},
    }


def parse_image_metadata(image_path: str | Path) -> Dict[str, Any]:
    """
    统一入口：解析任意原图的生成元数据（支持 NovelAI 标准块 + Alpha 隐写 + SD WebUI + ComfyUI + WebP EXIF）。
    """
    path = Path(image_path)
    result: Dict[str, Any] = {
        "has_metadata": False,
        "metadata_source": "none",
        "source_engine": "Unknown",
        "width": 0,
        "height": 0,
        "base_prompt": "",
        "char_prompts": [],
        "full_positive": "",
        "negative_prompt": "",
        "intended_tags": [],
        "negative_tags": [],
        "prose_segments": [],
        "params": {},
        "software": "",
        "raw_keys": [],
    }

    with Image.open(path) as img:
        result["width"], result["height"] = img.size
        info = dict(img.info or {})
        result["raw_keys"] = sorted([str(k) for k in info.keys()])
        result["software"] = str(info.get("Software") or info.get("Source") or "")

        # 1) NovelAI 标准 PNG Comment
        if "Comment" in info:
            raw_comment = info["Comment"]
            if isinstance(raw_comment, bytes):
                raw_comment = raw_comment.decode("utf-8", errors="replace")
            try:
                c_obj = json.loads(raw_comment)
                if isinstance(c_obj, dict):
                    parsed = _parse_nai_comment_obj(c_obj, str(info.get("Description") or ""))
                    result.update(parsed)
                    result["has_metadata"] = True
                    result["metadata_source"] = "png_chunk:Comment"
                    return result
            except Exception:
                pass

        # 2) SD WebUI / Forge parameters
        if "parameters" in info:
            raw_p = info["parameters"]
            if isinstance(raw_p, bytes):
                raw_p = raw_p.decode("utf-8", errors="replace")
            parsed = _parse_a1111_parameters(str(raw_p))
            result.update(parsed)
            result["has_metadata"] = True
            result["metadata_source"] = "png_chunk:parameters"
            return result

        # 3) ComfyUI prompt
        if "prompt" in info:
            raw_c = info["prompt"]
            if isinstance(raw_c, bytes):
                raw_c = raw_c.decode("utf-8", errors="replace")
            parsed = _parse_comfyui_prompt(str(raw_c))
            if parsed:
                result.update(parsed)
                result["has_metadata"] = True
                result["metadata_source"] = "png_chunk:comfy_prompt"
                return result

        # 4) WebP / JPEG EXIF UserComment
        try:
            exif = img.getexif()
            if exif:
                for tag_id, val in exif.items():
                    if isinstance(val, bytes):
                        txt = val.decode("utf-8", errors="ignore")
                    else:
                        txt = str(val)
                    if "v4_prompt" in txt or '"steps"' in txt:
                        m = re.search(r"\{.*\}", txt, re.DOTALL)
                        if m:
                            c_obj = json.loads(m.group(0))
                            parsed = _parse_nai_comment_obj(c_obj)
                            result.update(parsed)
                            result["has_metadata"] = True
                            result["metadata_source"] = f"exif:{tag_id}"
                            return result
                    elif "Negative prompt:" in txt or "Steps:" in txt:
                        idx = txt.find("ASCII\x00\x00\x00")
                        clean_txt = txt[idx + 8 :] if idx != -1 else txt
                        parsed = _parse_a1111_parameters(clean_txt)
                        result.update(parsed)
                        result["has_metadata"] = True
                        result["metadata_source"] = f"exif:{tag_id}"
                        return result
        except Exception:
            pass

        # 5) NovelAI 隐写 Alpha / RGB 通道（当 PNG 文本块被剥离时自动触发）
        stealth_obj = extract_stealth_nai_metadata(img)
        if isinstance(stealth_obj, dict):
            # 隐写对象可能是外层带 Comment 字符串，也可能直接是 Comment JSON
            if "Comment" in stealth_obj and isinstance(stealth_obj["Comment"], str):
                try:
                    inner = json.loads(stealth_obj["Comment"])
                    parsed = _parse_nai_comment_obj(inner, str(stealth_obj.get("Description") or ""))
                except Exception:
                    parsed = _parse_nai_comment_obj(stealth_obj)
            else:
                parsed = _parse_nai_comment_obj(stealth_obj)
            result.update(parsed)
            result["has_metadata"] = True
            result["metadata_source"] = "nai_stealth_lsb"
            return result

        # 6) 仅有 Description 文本块兜底
        if "Description" in info and str(info["Description"]).strip():
            desc = str(info["Description"]).strip()
            pos_tags, inline_neg, prose = extract_tags_from_prompt(desc)
            result.update(
                {
                    "has_metadata": True,
                    "metadata_source": "png_chunk:Description",
                    "source_engine": "NovelAI/PNG",
                    "base_prompt": desc,
                    "full_positive": desc,
                    "intended_tags": pos_tags,
                    "negative_tags": inline_neg,
                    "prose_segments": prose,
                }
            )
            return result

    return result


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        out = parse_image_metadata(sys.argv[1])
        print(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        print("Usage: python meta_parser.py <image_path>")

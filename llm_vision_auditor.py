#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
llm_vision_auditor.py — DeepSeek / OpenAI 兼容多模态 Vision 审核与语义向量生成引擎（纯多模态 VLM 语义管线）
功能：
1. 自动剥离画师串/渲染前置块（以 `unfinished_small_objects` / `chibi inset` 负权重行为界）
2. A 库「审核 + 向量一鱼四吃」：一次返回真还原度、自然语言生效点、真漏画/真漂移、电影维度、五维语义向量标签（vector_tags）、中文摘要与复盘教训，并直接构建 L2 归一化语义向量入库
3. B 库「2×3 编号拼图（Contact Sheet）」一键拆动作块运镜骨架：1 次请求直出 Astra §6.2 完整 JSON
4. 固定前缀吃满 DeepSeek 自动上下文缓存（~90% 命中折扣），实时日志与 token 统计
"""

from __future__ import annotations

import base64
import io
import json
import math
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
from PIL import Image, ImageDraw

from studio_db import DEFAULT_LLM_SYSTEM_PROMPT, StudioDB, load_config
from taxonomy import (
    FACET_ACTION,
    FACET_LAYOUT,
    FACET_OUTFIT,
    FACET_SETTING,
    FACET_SUBJECT,
)

JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)

_ROUND_FACE_PREFIX_RE = re.compile(r"^\s*(?:-?\d+(?:\.\d+)?::\s*)?round_face\s*(?:::)?\s*,?\s*", re.IGNORECASE)


def sanitize_outbound_prompt(text: str) -> str:
    """标准化外发提示词的多余标点与空白。"""
    if not text:
        return ""
    s = re.sub(r",\s*,+", ", ", text)
    s = re.sub(r"^\s*[,;]+\s*", "", s)
    return s.strip()


def extract_clean_prompt_for_llm(
    base_prompt: str,
    char_prompts: List[str],
) -> Dict[str, Any]:
    """
    抛开画师串/质量渲染前置块，只提取真正有价值的「主体提示词 + 全部角色槽位」发送给 DS：
    1) 优先以 `unfinished_small_objects` 所在行末尾作为切分界线（常见渲染前置块标准锚点）；
    2) 其次兼容旧版 `-1::chibi inset::` 锚点；
    3) 自动剔除开头的 `2::round_face::` ，且绝不截断角色槽位。
    """
    raw = str(base_prompt or "").strip()
    cut_mode = "full"
    cleaned_base = raw

    low = raw.lower()
    anchor_idx = low.find("unfinished_small_objects")
    if anchor_idx >= 0:
        nl = raw.find("\n", anchor_idx)
        if nl >= 0:
            cleaned_base = raw[nl + 1 :].strip()
        else:
            # 同一行没有换行时，跳过该行尾部的 -1::close_up::
            close_idx = low.find("close_up::", anchor_idx)
            if close_idx >= 0:
                cleaned_base = raw[close_idx + len("close_up::") :].strip()
            else:
                end_col = raw.find("::", anchor_idx)
                cleaned_base = raw[end_col + 2 :].strip() if end_col >= 0 else raw[anchor_idx + 24 :].strip()
        cut_mode = "anchor:unfinished_small_objects"
    else:
        # 兼容早期画师串末尾锚点
        m_old = re.search(r"-1::chibi[\s_]+inset::\s*,?", raw, re.IGNORECASE)
        if m_old and m_old.end() < len(raw) * 0.85:
            cleaned_base = raw[m_old.end() :].strip()
            cut_mode = "anchor:chibi_inset"

    cleaned_base = _ROUND_FACE_PREFIX_RE.sub("", cleaned_base).strip()
    cleaned_base = sanitize_outbound_prompt(cleaned_base)
    cleaned_chars = [sanitize_outbound_prompt(c) for c in (char_prompts or []) if str(c).strip()]

    return {
        "cut_mode": cut_mode,
        "has_standard_anchor": cut_mode == "anchor:unfinished_small_objects",
        "clean_base": cleaned_base,
        "clean_chars": cleaned_chars,
    }


_F_SUBJECT_STR = "|".join(FACET_SUBJECT)
_F_ACTION_STR = "|".join(FACET_ACTION)
_F_OUTFIT_STR = "|".join(FACET_OUTFIT)
_F_SETTING_STR = "|".join(FACET_SETTING)
_F_LAYOUT_STR = "|".join(FACET_LAYOUT)


def build_ds_semantic_vector(review: Dict[str, Any]) -> Dict[str, float]:
    """
    基于六维正交分面分类学（taxonomy.py）构建三库统一（a_items / a_refs / 灵感词典）的受控语义向量：
    - F1 subject 主体关系 (1.40)
    - F2 action 动作与互动 (1.50)
    - F3 outfit 服饰状态 (1.20)
    - F4 setting 场景氛围 (1.10)
    - F5 cinema 电影景别/角度/俯仰/版式/张力 (1.20)
    - F6 danbooru_tags 标准 Danbooru 视觉词 (1.00)
    （兼容旧版 archetype / vector_tags 字段）
    """
    weights: Dict[str, float] = {}

    def _add(key: str, w: float) -> None:
        if key:
            weights[key] = max(weights.get(key, 0.0), w)

    # 六维正交分面 facets（新主标准）
    facets = review.get("facets") or {}
    if isinstance(facets, dict):
        facet_weights = {"subject": 1.40, "action": 1.50, "outfit": 1.20, "setting": 1.10}
        for fk, fw in facet_weights.items():
            vals = facets.get(fk) or []
            if isinstance(vals, str):
                vals = [vals]
            for v in vals:
                tok = str(v or "").strip()
                if tok:
                    _add(f"f_{fk}:{tok}", fw)

    # 兼容旧版 archetype
    for arch in review.get("archetype") or []:
        tok = str(arch or "").strip()
        if tok:
            _add(f"arch:{tok}", 1.30)

    # F5 固定电影维度轴
    cin = review.get("cinema") or {}
    if isinstance(cin, dict):
        for k in ("scale", "yaw", "pitch", "layout"):
            if cin.get(k):
                _add(f"cin_{k}:{str(cin[k]).strip()}", 1.20)
        if cin.get("tension") is not None:
            _add(f"cin_tension:{cin['tension']}", 0.85)

    # F6 标准 Danbooru 英文词元
    for raw_t in review.get("danbooru_tags") or []:
        tok = re.sub(r"\s+", "_", str(raw_t or "").strip().lower()).strip("_,.")
        if len(tok) >= 2:
            _add(f"tag:{tok}", 1.00)

    # 兼容旧版 vector_tags
    vtags = review.get("vector_tags") or {}
    if isinstance(vtags, dict) and not (review.get("danbooru_tags") or []):
        for grp, arr in vtags.items():
            for t in arr or []:
                tok = re.sub(r"\s+", "_", str(t or "").strip().lower())
                if tok:
                    _add(f"{grp}:{tok}", 0.90)

    if not weights:
        return {}
    norm = math.sqrt(sum(v * v for v in weights.values())) or 1.0
    return {k: round(v / norm, 5) for k, v in sorted(weights.items(), key=lambda x: x[1], reverse=True)[:84]}


# 固定不变的前缀说明（A 库原图体检 + 六维正交分面标准向量，对齐 灵感词典）
A_AUDIT_RUBRIC = f"""[TASK: A_LIBRARY_SEMANTIC_AUDIT_AND_FACETED_TAXONOMY]
You will receive:
1) An anime illustration (resized JPEG).
2) The CLEANED generation prompt (artist & rendering headers already stripped), including Scene/Base Prompt and Character Slots.

=== STRICT ANTI-NOISE & 6-FACET TAXONOMY RULES (MUST OBEY) ===
1. COMPLETELY IGNORE style, rendering, lighting, camera-filter, and boilerplate wrapper tags even if present in the prompt. NEVER report these in `real_missed`, `real_drifted`, or `lesson`, and NEVER deduct `llm_fidelity` for them:
   - Quality/era/artist tags: masterpiece, best_quality, very_aesthetic, absurdres, highres, newest, year_*, any artist:*
   - Rendering/line/texture tags: realistic, photo, 3d, no_lineart, bold_lines, outlines, fine_fabric*, detailed_fabric*, cloth_simulation, ray_tracing*, chiaroscuro, volumetric/volunmatic, depth_of_field, depthness, high_complexity, shiny_skin, real_skin, round_face, lower_eyelid*, tear_film, muted_colors, dim_lighting, dark_room, backlighting, flashlight/手电筒光照
   - Static-card wrapper atmosphere tags: DO NOT complain about missing `motion_lines`, `speed_lines`, `sweat`, or `sound_effects` UNLESS the image is clearly an intense action shot or multi-panel comic where the prose explicitly demands them.
2. FOCUS 100% ON HIGH-VALUE VISUAL QA: character identity consistency, multi-character binding & bleed, outfit & legwear accuracy, pose/prop/framing accuracy, panel layout & text readability. Return `[]` if nothing substantive is missing or drifted.
3. 6-FACET ORTHOGONAL CLASSIFICATION (CRITICAL):
   - Every value inside `facets` MUST ONLY pick from its closed enum below (aligned with the prompt codex).
   - `danbooru_tags` MUST ONLY use 10 to 18 STRICT standard lowercase_underscore Danbooru English visual tags actually visible in the image (zero artist/char/quality words).

Output STRICT valid JSON only with this exact schema:
{{
  "llm_fidelity": 0-100 integer representing TRUE visual fidelity to substantive prompt elements,
  "prose_hits": ["up to 5 concise Chinese phrases of key layout/action/outfit/expression details that succeeded"],
  "real_missed": ["up to 5 truly missing SUBSTANTIVE elements. Empty [] if none"],
  "real_drifted": ["up to 5 truly unintended visual errors. Empty [] if none"],
  "facets": {{
    "subject": ["pick 1-2 ONLY from: {_F_SUBJECT_STR}"],
    "action": ["pick 1-3 ONLY from: {_F_ACTION_STR}"],
    "outfit": ["pick 1-2 ONLY from: {_F_OUTFIT_STR}"],
    "setting": ["pick 1-2 ONLY from: {_F_SETTING_STR}"]
  }},
  "cinema": {{
    "scale": "远景|全身|中景|半身|近景|特写|局部大特写",
    "yaw": "正面|斜前|侧面|背面|POV第一人称",
    "pitch": "平视|仰拍|俯拍",
    "layout": "{_F_LAYOUT_STR}",
    "tension": 1-5 integer
  }},
  "danbooru_tags": ["10 to 18 STRICT standard lowercase_underscore Danbooru English visual tags"],
  "cn_summary": "1-2 concise Chinese sentences describing character look, pose, outfit, composition, and mood for semantic search",
  "lesson": "1 crisp actionable Chinese sentence focused on concrete prompt fixes; write '主体还原稳妥，可直接复用' if no real defect"
}}"""

# A 素材杂图库专用 Prompt（纯看图反推六维正交分类 + 标准 Danbooru 向量 + 可偷师卖点 + NAI V5 复刻骨架）
A_REF_VECTOR_RUBRIC = f"""[TASK: A_REF_VISUAL_REVERSE_ENGINEERING_AND_FACETED_TAXONOMY]
You will receive a single reference anime illustration (WITHOUT original AI generation prompt) plus optional source tags.
Classify it cleanly into the 6 orthogonal facets (aligned with the prompt codex) and distill the transferable composition/pose trick.

=== STRICT RULES ===
1. Every value inside `facets` MUST ONLY pick from its exact closed enum below.
2. `danbooru_tags` MUST contain 12 to 20 STRICT standard lowercase_underscore Danbooru English visual tags visible in the image (no artist/char/copyright/quality words).
3. `stealable_trick` MUST pinpoint in 1 crisp Chinese sentence WHY this reference works visually (framing, contrast, micro-expression, prop/limb choreography) — abstract away specific IP names.
4. `repro_prompt` MUST be a clean character-agnostic NovelAI V5 English tag+prose skeleton (40-80 words) reproducing this exact pose, angle, framing, and mood on ANY character.

Output STRICT valid JSON only with this exact schema:
{{
  "facets": {{
    "subject": ["pick 1-2 ONLY from: {_F_SUBJECT_STR}"],
    "action": ["pick 1-3 ONLY from: {_F_ACTION_STR}"],
    "outfit": ["pick 1-2 ONLY from: {_F_OUTFIT_STR}"],
    "setting": ["pick 1-2 ONLY from: {_F_SETTING_STR}"]
  }},
  "cinema": {{
    "scale": "远景|全身|中景|半身|近景|特写|局部大特写",
    "yaw": "正面|斜前|侧面|背面|POV第一人称",
    "pitch": "平视|仰拍|俯拍",
    "layout": "{_F_LAYOUT_STR}",
    "tension": 1-5 integer
  }},
  "danbooru_tags": ["12 to 20 STRICT standard lowercase_underscore Danbooru English visual tags"],
  "cn_summary": "1-2 concise Chinese sentences describing pose, outfit, framing, expression, and atmosphere for semantic search",
  "stealable_trick": "1 crisp Chinese sentence pinpointing the most transferable visual/composition/expression trick worth borrowing",
  "repro_prompt": "clean character-agnostic NovelAI V5 English tag+prose skeleton to reproduce this composition/pose"
}}"""

B_SKELETON_RUBRIC = """[TASK: B_LIBRARY_STORYBOARD_ACTION_BLOCK_EXTRACTION]
You will receive a numbered contact sheet image showing consecutive comic/illustration panels labeled P1, P2, ..., PN in reading order.
Extract a reusable cinematography & choreography skeleton (abstract away character names and specific IP props so it can transfer across stories).

Output STRICT valid JSON only with this exact schema:
{
  "title": "concise Chinese skeleton title, e.g. 推近切头→视线引导→绕轴切侧面(5格)",
  "narrative_goal": "what emotional/action beat this sequence achieves",
  "state_in": "starting posture/spatial state at P1",
  "state_out": "ending posture/spatial state at PN",
  "keep_skeleton": "core reusable shot-scale & camera-angle progression with arrows →",
  "swap_flesh": "what can be freely replaced (characters, outfits, setting, props)",
  "constraints": "continuity rules or preconditions for using this skeleton",
  "tags": "space-separated Chinese/English retrieval keywords",
  "frames": [
    {
      "scale": "远景|全身|中景|半身|近景|特写|局部大特写",
      "yaw": "正面|斜前|侧面|背面|POV第一人称",
      "pitch": "平视|仰拍|俯拍",
      "layout": "单格|2koma|小窗特写|无框重叠|切头推近",
      "beat": "2-4 char Chinese pacing beat (e.g. 建立/升温/推近/停顿/转折/峰值/余韵)",
      "note": "concise Chinese note on framing, sightline, micro-motion, or camera shift"
    }
  ]
}
Ensure frames array length equals the exact number of panels N."""


def normalize_chat_url(base_url: str) -> str:
    u = str(base_url or "https://api.deepseek.com/v1").strip().rstrip("/")
    if u.endswith("/chat/completions"):
        return u
    if u.endswith("/v1"):
        return u + "/chat/completions"
    return u + "/v1/chat/completions"


def encode_image_jpeg_b64(image_path: str | Path, max_side: int = 640, quality: int = 82) -> str:
    with Image.open(image_path) as im:
        im = im.convert("RGB")
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality, optimize=True)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def build_numbered_contact_sheet_b64(image_paths: List[str], cell_size: int = 440) -> str:
    """将 1~9 张动作块连图拼成带 P1..PN 鲜明红底白字编号的网格拼图（1 次请求看完整上下文）。"""
    n = len(image_paths)
    if n == 0:
        raise ValueError("未选择任何帧")
    cols = 2 if n <= 4 else 3
    rows = math.ceil(n / cols)
    pad = 8
    sheet_w = cols * cell_size + (cols + 1) * pad
    sheet_h = rows * cell_size + (rows + 1) * pad
    canvas = Image.new("RGB", (sheet_w, sheet_h), (18, 22, 30))
    draw = ImageDraw.Draw(canvas)

    for idx, raw_p in enumerate(image_paths):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (cell_size + pad)
        y0 = pad + r * (cell_size + pad)
        try:
            with Image.open(raw_p) as im:
                im = im.convert("RGB")
                im.thumbnail((cell_size, cell_size), Image.Resampling.LANCZOS)
                ox = x0 + (cell_size - im.width) // 2
                oy = y0 + (cell_size - im.height) // 2
                canvas.paste(im, (ox, oy))
        except Exception:
            draw.rectangle([x0, y0, x0 + cell_size, y0 + cell_size], fill=(40, 20, 25))
        # 画醒目编号角标 P1..PN
        draw.rectangle([x0, y0, x0 + 54, y0 + 28], fill=(220, 45, 70))
        draw.text((x0 + 12, y0 + 7), f"P{idx + 1}", fill=(255, 255, 255))

    # 控制整体长边不超过 1280px，兼顾清晰度与低 token 消耗
    canvas.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=82, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def normalize_models_url(base_url: str) -> str:
    u = str(base_url or "https://api.deepseek.com/v1").strip().rstrip("/")
    if u.endswith("/chat/completions"):
        u = u[: -len("/chat/completions")]
    if u.endswith("/models"):
        return u
    if u.endswith("/v1"):
        return u + "/models"
    return u + "/v1/models"


def _extract_json_from_text(text: str) -> Dict[str, Any]:
    s = (text or "").strip()
    if not s:
        raise ValueError("模型返回内容为空（可能是思考 token 耗尽或触发审核）")

    # 1) 优先提取最后一个 ```json ... ``` 代码块
    blocks = JSON_BLOCK_RE.findall(s)
    if blocks:
        for blk in reversed(blocks):
            try:
                obj = json.loads(re.sub(r",\s*([}\]])", r"\1", blk.strip()))
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass

    # 2) 用 JSONDecoder 扫描所有顶层 {...} 对象，优先取包含目标字段的最后一个完整 JSON
    decoder = json.JSONDecoder()
    candidates: List[Dict[str, Any]] = []
    pos = 0
    while pos < len(s):
        idx = s.find("{", pos)
        if idx < 0:
            break
        try:
            obj, end = decoder.raw_decode(s, idx)
            if isinstance(obj, dict):
                candidates.append(obj)
            pos = end
        except Exception:
            pos = idx + 1

    if candidates:
        for obj in reversed(candidates):
            if any(k in obj for k in ("llm_fidelity", "fidelity", "cn_summary", "danbooru_tags", "stealable_trick", "frames", "title")):
                return obj
        return candidates[-1]

    # 3) 兜底截取首尾花括号 + 去尾逗号
    i1 = s.find("{")
    i2 = s.rfind("}")
    if i1 >= 0 and i2 > i1:
        frag = re.sub(r",\s*([}\]])", r"\1", s[i1 : i2 + 1])
        try:
            obj = json.loads(frag)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

    raise ValueError(f"模型未返回合法 JSON，原始返回前220字：{text[:220]!r}")


def _call_vision_api(
    system_prompt: str,
    rubric_prefix: str,
    user_text: str,
    image_b64: str,
    cfg: Dict[str, Any],
    max_tokens: int = 4096,
) -> Tuple[Dict[str, Any], Dict[str, int]]:
    api_key = str(cfg.get("llm_api_key") or "").strip()
    if not api_key:
        raise ValueError("尚未填写 LLM API Key，请先在「💊 胶囊导出 & ⚙ 设置」页填入 DeepSeek / 中转站 Key")

    url = normalize_chat_url(cfg.get("llm_base_url") or "https://api.deepseek.com/v1")
    model = str(cfg.get("llm_model") or "deepseek-chat").strip()
    sys_full = (
        str(system_prompt or DEFAULT_LLM_SYSTEM_PROMPT).strip()
        + "\n\nKeep internal thinking ultra-brief (under 150 words) and output ONLY the final valid JSON object.\n\n"
        + rubric_prefix
    ).strip()

    payload = {
        "model": model,
        "temperature": 0.2,
        "max_tokens": max(2048, int(max_tokens)),
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": sys_full},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                ],
            },
        ],
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    proxies = None
    if cfg.get("llm_use_proxy") and cfg.get("proxy"):
        p = str(cfg["proxy"]).strip()
        proxies = {"http": p, "https": p}

    resp = requests.post(url, headers=headers, json=payload, timeout=120, proxies=proxies)
    # 遇到 429 限流自动退避重试 1 次
    if resp.status_code == 429:
        time.sleep(3.5)
        resp = requests.post(url, headers=headers, json=payload, timeout=120, proxies=proxies)
    # 若部分中转站/模型不支持 response_format=json_object 返回 400，自动去掉该字段重试一次
    if resp.status_code == 400 and "response_format" in resp.text.lower():
        payload.pop("response_format", None)
        resp = requests.post(url, headers=headers, json=payload, timeout=120, proxies=proxies)

    if resp.status_code >= 400:
        detail = resp.text[:320]
        raise RuntimeError(f"Vision API 报错 ({resp.status_code}): {detail}")

    try:
        data = resp.json()
    except Exception:
        ctype = resp.headers.get("Content-Type", "")
        raise RuntimeError(
            f"接口返回非 JSON（HTTP {resp.status_code}, Content-Type={ctype}），前200字：{resp.text[:200]!r}"
        )

    if isinstance(data, dict) and data.get("error"):
        raise RuntimeError(f"接口返回 error: {str(data['error'])[:260]}")

    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"API 未返回有效 choices: {str(data)[:240]}")
    msg_obj = choices[0].get("message") or {}
    finish = choices[0].get("finish_reason") or ""
    content = msg_obj.get("content") or ""
    if isinstance(content, list):
        content = "".join(str(x.get("text") or "") for x in content if isinstance(x, dict))
    reasoning = str(msg_obj.get("reasoning_content") or "")

    # 优先解析正式 content；仅当 content 为空且 reasoning 里真包含 JSON 时才兜底
    target_text = str(content).strip()
    if not target_text:
        if "{" in reasoning and "}" in reasoning:
            target_text = reasoning
        elif finish == "length":
            raise RuntimeError(
                f"思考 token 耗尽未输出正文 (finish_reason=length, max_tokens={payload['max_tokens']})"
            )
        else:
            raise RuntimeError(f"模型返回空正文 (finish_reason={finish})，思考片段：{reasoning[:160]!r}")

    parsed = _extract_json_from_text(target_text)
    usage_raw = data.get("usage") or {}
    cached = (
        usage_raw.get("prompt_cache_hit_tokens")
        or (usage_raw.get("prompt_tokens_details") or {}).get("cached_tokens")
        or 0
    )
    usage = {
        "prompt_tokens": int(usage_raw.get("prompt_tokens") or 0),
        "cached_tokens": int(cached or 0),
        "completion_tokens": int(usage_raw.get("completion_tokens") or 0),
    }
    return parsed, usage


def test_llm_connection(cfg: Dict[str, Any], test_vision: bool = True) -> Dict[str, Any]:
    """一键校验：1) /models 可用模型列表；2) 文本对话连通性；3) 32x32 极小图看图能力实测。"""
    api_key = str(cfg.get("llm_api_key") or "").strip()
    base_url = str(cfg.get("llm_base_url") or "https://api.deepseek.com/v1").strip()
    model = str(cfg.get("llm_model") or "deepseek-chat").strip()
    if not api_key:
        raise ValueError("请先填写 API Key 再测试连接")

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    proxies = None
    if cfg.get("llm_use_proxy") and cfg.get("proxy"):
        p = str(cfg["proxy"]).strip()
        proxies = {"http": p, "https": p}

    report: Dict[str, Any] = {
        "chat_url": normalize_chat_url(base_url),
        "models_url": normalize_models_url(base_url),
        "model": model,
        "models": [],
        "models_ok": False,
        "text_ok": False,
        "vision_ok": False,
        "latency_ms": 0,
        "details": [],
    }

    # 1) 拉取 /models
    try:
        r = requests.get(report["models_url"], headers=headers, timeout=15, proxies=proxies)
        if r.status_code == 200:
            mj = r.json()
            mlist = [str(x.get("id")) for x in (mj.get("data") or []) if isinstance(x, dict) and x.get("id")]
            mlist.sort()
            report["models"] = mlist[:80]
            report["models_ok"] = True
            report["details"].append(f"✅ /models 成功：共发现 {len(mlist)} 个模型")
        else:
            report["details"].append(f"⚠️ /models 返回 HTTP {r.status_code}（部分中转站不支持列举模型，继续测对话）")
    except Exception as exc:
        report["details"].append(f"⚠️ /models 拉取异常：{exc}")

    # 2) 纯文本最小连通测试
    t0 = time.perf_counter()
    try:
        r = requests.post(
            report["chat_url"],
            headers=headers,
            json={
                "model": model,
                "max_tokens": 32,
                "temperature": 0,
                "messages": [{"role": "user", "content": "Reply with ONLY the word OK."}],
            },
            timeout=25,
            proxies=proxies,
        )
        ms = round((time.perf_counter() - t0) * 1000, 1)
        report["latency_ms"] = ms
        if r.status_code >= 400:
            report["details"].append(f"❌ 文本对话失败 (HTTP {r.status_code}, {ms}ms)：{r.text[:220]}")
            return report
        dj = r.json()
        txt = ((dj.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        report["text_ok"] = True
        report["details"].append(f"✅ 文本对话连通（{ms}ms），回复：{str(txt).strip()[:60]!r}")
    except Exception as exc:
        report["details"].append(f"❌ 文本对话异常：{exc}")
        return report

    # 3) 极小 32x32 红色方块图 Vision 能力实测
    if test_vision:
        try:
            buf = io.BytesIO()
            Image.new("RGB", (32, 32), (220, 30, 30)).save(buf, format="JPEG", quality=80)
            tiny_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            t1 = time.perf_counter()
            r2 = requests.post(
                report["chat_url"],
                headers=headers,
                json={
                    "model": model,
                    "max_tokens": 60,
                    "temperature": 0,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": 'What color is this image? Reply valid JSON: {"color":"..."}'},
                                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{tiny_b64}"}},
                            ],
                        }
                    ],
                },
                timeout=30,
                proxies=proxies,
            )
            vms = round((time.perf_counter() - t1) * 1000, 1)
            if r2.status_code >= 400:
                report["details"].append(
                    f"❌ 看图(Vision)失败 (HTTP {r2.status_code}, {vms}ms)：当前模型 `{model}` 可能不支持 image_url！详情：{r2.text[:240]}"
                )
            else:
                vj = r2.json()
                vtxt = ((vj.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
                if str(vtxt).strip():
                    report["vision_ok"] = True
                    report["details"].append(f"✅ 看图(Vision)实测通过（{vms}ms），回复：{str(vtxt).strip()[:80]!r}")
                else:
                    report["details"].append(f"❌ 看图返回空内容：{str(vj)[:220]}")
        except Exception as exc:
            report["details"].append(f"❌ 看图(Vision)实测异常：{exc}")

    return report


def audit_a_item_with_llm(item: Dict[str, Any], cfg: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], Dict[str, float]]:
    """对单张 A 库实图执行去画师串净体提示词的 DeepSeek Vision 语义审核 + 五维向量构建。"""
    cfg = cfg or load_config()
    fp = Path(item["file_path"])
    if not fp.exists():
        raise FileNotFoundError(f"原图不存在: {fp}")

    max_side = int(cfg.get("llm_max_side") or 640)
    img_b64 = encode_image_jpeg_b64(fp, max_side=max_side)

    cleaned = extract_clean_prompt_for_llm(
        item.get("base_prompt") or item.get("full_positive") or "",
        item.get("char_prompts") or [],
    )
    parts = [f"[Scene / Base Prompt ({cleaned['cut_mode']})]\n{cleaned['clean_base'][:3200]}"]
    if cleaned["clean_chars"]:
        char_lines = [f"|Char #{i}: {c[:700]}" for i, c in enumerate(cleaned["clean_chars"], start=1)]
        parts.append("[Character Slots]\n" + "\n".join(char_lines))
    user_text = "\n\n".join(parts)

    parsed, usage = _call_vision_api(
        system_prompt=cfg.get("llm_system_prompt") or DEFAULT_LLM_SYSTEM_PROMPT,
        rubric_prefix=A_AUDIT_RUBRIC,
        user_text=user_text,
        image_b64=img_b64,
        cfg=cfg,
        max_tokens=4096,
    )
    if parsed.get("error") and parsed.get("llm_fidelity") is None:
        raise RuntimeError(f"模型拒答/返回错误：{parsed['error']}")
    # 兼容不同字段命名（确保 llm_fidelity 不会是 None）
    if parsed.get("llm_fidelity") is None:
        for alt in ("fidelity", "fidelity_score", "score", "visual_fidelity"):
            if parsed.get(alt) is not None:
                parsed["llm_fidelity"] = parsed[alt]
                break
    if isinstance(parsed.get("llm_fidelity"), str):
        m_num = re.search(r"\d+(?:\.\d+)?", parsed["llm_fidelity"])
        if m_num:
            parsed["llm_fidelity"] = int(round(float(m_num.group(0))))
    parsed["cut_mode"] = cleaned["cut_mode"]
    parsed["sent_prompt_preview"] = user_text[:1200]
    parsed["audited_sha256"] = str(item.get("sha256") or "")
    parsed["model"] = str(cfg.get("llm_model") or "deepseek-chat")
    parsed["reviewed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    parsed["usage"] = usage

    ds_vec = build_ds_semantic_vector(parsed)
    return parsed, ds_vec


def extract_b_skeleton_with_llm(
    frame_paths: List[str],
    hint: str = "",
    cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """把选中的 4~7 帧拼成编号拼图，1 次请求让 Vision LLM 自动提取 Astra §6.2 动作块运镜骨架。"""
    cfg = cfg or load_config()
    if not frame_paths:
        raise ValueError("请先在缩略图墙勾选至少 1 帧")
    sheet_b64 = build_numbered_contact_sheet_b64(frame_paths[:9])
    user_text = f"Panel count N = {len(frame_paths[:9])}. Labeled P1 to P{len(frame_paths[:9])}."
    if hint.strip():
        user_text += f"\nUser hint/context: {hint.strip()}"

    parsed, usage = _call_vision_api(
        system_prompt=cfg.get("llm_system_prompt") or DEFAULT_LLM_SYSTEM_PROMPT,
        rubric_prefix=B_SKELETON_RUBRIC,
        user_text=user_text,
        image_b64=sheet_b64,
        cfg=cfg,
        max_tokens=4096,
    )
    parsed["usage"] = usage
    return parsed


class LLMAuditQueue:
    """后台异步 LLM 批量审核队列（智能优先抽选自然语言/低WD14分/高折叠簇，实时统计 Token 与缓存命中）。"""

    def __init__(self, db: StudioDB) -> None:
        self.db = db
        self._lock = threading.Lock()
        self._stop = False
        self.state: Dict[str, Any] = {
            "running": False,
            "done": 0,
            "total": 0,
            "errors": 0,
            "last_error": "",
            "current": "",
            "prompt_tokens": 0,
            "cached_tokens": 0,
            "completion_tokens": 0,
            "message": "",
            "logs": [],
        }

    def _log(self, line: str) -> None:
        ts = time.strftime("%H:%M:%S")
        entry = f"[{ts}] {line}"
        print(f"[LLMQueue] {entry}", flush=True)
        with self._lock:
            logs = self.state.setdefault("logs", [])
            logs.append(entry)
            if len(logs) > 60:
                del logs[:-60]

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self.state)

    def stop(self) -> Dict[str, Any]:
        self._stop = True
        return self.status()

    def start(
        self,
        max_items: int = 50,
        strategy: str = "anchor_only",
        date_group: str = "",
        concurrency: int = 5,
    ) -> Dict[str, Any]:
        cfg = load_config()
        if not str(cfg.get("llm_api_key") or "").strip():
            raise ValueError("请先在设置页填写 LLM API Key 并保存")
        concurrency = min(16, max(1, int(concurrency or 5)))
        with self._lock:
            if self.state["running"]:
                return dict(self.state)
            self._stop = False
            self.state.update(
                {
                    "running": True,
                    "done": 0,
                    "total": 0,
                    "errors": 0,
                    "last_error": "",
                    "current": "",
                    "prompt_tokens": 0,
                    "cached_tokens": 0,
                    "completion_tokens": 0,
                    "concurrency": concurrency,
                    "message": "正在筛选待审图片队列...",
                    "logs": [],
                }
            )
        threading.Thread(
            target=self._run,
            args=(int(max_items), str(strategy), str(date_group), concurrency),
            daemon=True,
        ).start()
        return self.status()

    def _run(self, max_items: int, strategy: str, date_group: str, concurrency: int = 5) -> None:
        try:
            cfg = load_config()
            where = ["(llm_review_json = '{}' OR llm_review_json = '' OR llm_review_json IS NULL)"]
            params: List[Any] = []
            if date_group and date_group != "ALL":
                where.append("date_group = ?")
                params.append(date_group)
            if strategy == "liked":
                where.append("user_rating = 1")
            elif strategy == "anchor_only":
                where.append("LOWER(base_prompt) LIKE '%unfinished_small_objects%'")

            order_by = (
                "user_rating DESC, "
                "(LOWER(base_prompt) LIKE '%unfinished_small_objects%') DESC, "
                "(char_prompts_json != '[]') DESC, "
                "date_group DESC, id DESC"
            )
            sql = f"SELECT id, filename FROM a_items WHERE {' AND '.join(where)} ORDER BY {order_by} LIMIT ?"
            params.append(max_items)

            with self.db._conn() as conn:
                targets = [dict(r) for r in conn.execute(sql, params).fetchall()]

            with self._lock:
                self.state["total"] = len(targets)
                self.state["message"] = f"LLM 并发队列启动：共 {len(targets)} 张（{concurrency} 并发）..."
            self._log(
                f"启动批量审核：目标 {len(targets)} 张 | 并发={concurrency} | 模型={cfg.get('llm_model')} | "
                f"接口={normalize_chat_url(cfg.get('llm_base_url') or '')} | 代理={'开' if cfg.get('llm_use_proxy') else '关'}"
            )

            counters = {"done": 0, "errs": 0, "skipped_400": 0, "consec_sys": 0}
            total_n = len(targets)

            def _process_one(t: Dict[str, Any]) -> None:
                if self._stop:
                    return
                with self._lock:
                    self.state["current"] = t["filename"]
                try:
                    item = self.db.get_a_item(t["id"])
                    if not item:
                        return
                    expected_sha = str(item.get("sha256") or "")
                    review, ds_vec = audit_a_item_with_llm(item, cfg)
                    self.db.save_a_llm_review(
                        t["id"],
                        review,
                        ds_visual_vec=ds_vec,
                        expected_sha=expected_sha or None,
                    )
                    u = review.get("usage") or {}
                    with self._lock:
                        counters["done"] += 1
                        counters["consec_sys"] = 0
                        self.state["done"] = counters["done"]
                        self.state["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
                        self.state["cached_tokens"] += int(u.get("cached_tokens") or 0)
                        self.state["completion_tokens"] += int(u.get("completion_tokens") or 0)
                        self.state["message"] = (
                            f"LLM {concurrency}并发审核中 {counters['done']}/{total_n}（跳过过滤 {counters['skipped_400']} · 异常 {counters['errs']} · "
                            f"输入 {self.state['prompt_tokens']:,} / 缓存命中 {self.state['cached_tokens']:,} / "
                            f"输出 {self.state['completion_tokens']:,} tokens）"
                        )
                    self._log(
                        f"✅ A#{t['id']} {t['filename']} -> 真还原度 {review.get('llm_fidelity')}% | 向量 {len(ds_vec)}维 "
                        f"(in:{u.get('prompt_tokens',0)} cache:{u.get('cached_tokens',0)} out:{u.get('completion_tokens',0)})"
                    )
                except Exception as exc:
                    err_str = str(exc)
                    is_content_400 = ("(400)" in err_str and "inappropriate" in err_str.lower()) or ("模型拒答" in err_str)
                    if is_content_400:
                        cur_it = self.db.get_a_item(t["id"])
                        cur_sha = str((cur_it or {}).get("sha256") or "")
                        self.db.save_a_llm_review(
                            t["id"],
                            {
                                "skipped": True,
                                "skip_reason": "上游网关 400 拦截",
                                "model": str(cfg.get("llm_model") or ""),
                                "reviewed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                            },
                            expected_sha=cur_sha or None,
                        )
                        with self._lock:
                            counters["skipped_400"] += 1
                            self.state["errors"] = counters["errs"] + counters["skipped_400"]
                            self.state["last_error"] = err_str[:320]
                            self.state["message"] = (
                                f"LLM {concurrency}并发审核中 {counters['done']}/{total_n}（跳过过滤 {counters['skipped_400']} · 异常 {counters['errs']}）"
                            )
                        self._log(f"⏭️ A#{t['id']} {t['filename']} 上游网关 400 拦截，已自动跳过")
                        return

                    with self._lock:
                        counters["errs"] += 1
                        counters["consec_sys"] += 1
                        self.state["errors"] = counters["errs"] + counters["skipped_400"]
                        self.state["last_error"] = err_str[:320]
                        self.state["message"] = (
                            f"LLM {concurrency}并发审核中 {counters['done']}/{total_n}（跳过过滤 {counters['skipped_400']} · 异常 {counters['errs']}）"
                        )
                        trip = counters["consec_sys"] >= max(6, concurrency + 2)
                    self._log(f"❌ A#{t['id']} {t['filename']} 失败：{err_str}")
                    if trip:
                        self._stop = True
                        self._log("⛔ 连续多次系统/接口异常，已自动熔断停止，请检查接口或降低并发数")

            # 先单跑第 1 张预热前缀缓存（吃满后续所有并发请求的 90% 缓存命中），再开多线程并发
            if targets and not self._stop:
                _process_one(targets[0])

            rest = targets[1:]
            if rest and not self._stop:
                if concurrency <= 1:
                    for t in rest:
                        if self._stop:
                            break
                        _process_one(t)
                else:
                    with ThreadPoolExecutor(max_workers=concurrency) as pool:
                        futs = [pool.submit(_process_one, t) for t in rest]
                        for fut in as_completed(futs):
                            if self._stop:
                                break
                            try:
                                fut.result()
                            except Exception:
                                pass

            with self._lock:
                self.state["running"] = False
                self.state["message"] = (
                    f"LLM 审核结束：成功 {counters['done']}/{total_n}（跳过过滤 {counters['skipped_400']} · 异常 {counters['errs']} · "
                    f"总输入 {self.state['prompt_tokens']:,} / 缓存命中 {self.state['cached_tokens']:,} / "
                    f"输出 {self.state['completion_tokens']:,} tokens）"
                )
        except Exception as exc:
            self._log(f"❌ 队列异常终止：{exc}")
            with self._lock:
                self.state["running"] = False
                self.state["last_error"] = str(exc)[:320]
                self.state["message"] = f"LLM 队列异常: {exc}"


def analyze_a_ref_with_llm(ref_item: Dict[str, Any], cfg: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], Dict[str, float]]:
    """对单张 A 素材杂图（D站 / X / Pixiv / B转入）执行纯看图反推：受控大类 + 标准 Danbooru 向量 + 可偷师构图卖点 + NAI V5 复刻骨架。"""
    cfg = cfg or load_config()
    fp = Path(ref_item["file_path"])
    if not fp.exists():
        raise FileNotFoundError(f"素材图不存在: {fp}")
    max_side = int(cfg.get("llm_max_side") or 640)
    img_b64 = encode_image_jpeg_b64(fp, max_side=max_side)

    raw_tags = sanitize_outbound_prompt(str(ref_item.get("tags") or ""))
    user_text = (
        f"[Reference Source]: {ref_item.get('source_type','local')} | Title: {ref_item.get('title') or ref_item.get('filename')}\n"
        + (f"[Existing Source Tags (for reference only, verify visually)]: {raw_tags[:800]}" if raw_tags else "[No existing tags — analyze purely from image]")
    )

    parsed, usage = _call_vision_api(
        system_prompt=cfg.get("llm_system_prompt") or DEFAULT_LLM_SYSTEM_PROMPT,
        rubric_prefix=A_REF_VECTOR_RUBRIC,
        user_text=user_text,
        image_b64=img_b64,
        cfg=cfg,
        max_tokens=4096,
    )
    if parsed.get("error") and not parsed.get("danbooru_tags") and not parsed.get("cn_summary"):
        raise RuntimeError(f"模型拒答/返回错误：{parsed['error']}")

    parsed["model"] = str(cfg.get("llm_model") or "deepseek-chat")
    parsed["reviewed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    parsed["usage"] = usage
    ds_vec = build_ds_semantic_vector(parsed)
    return parsed, ds_vec


class ARefAuditQueue:
    """A 素材杂图库后台并发 DS 向量化队列（首张预热缓存 → 多线程并发）。"""

    def __init__(self, db: StudioDB) -> None:
        self.db = db
        self._lock = threading.Lock()
        self._stop = False
        self.state: Dict[str, Any] = {
            "running": False,
            "done": 0,
            "total": 0,
            "errors": 0,
            "last_error": "",
            "message": "",
            "logs": [],
        }

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self.state)

    def stop(self) -> Dict[str, Any]:
        self._stop = True
        return self.status()

    def _log(self, line: str) -> None:
        entry = f"[{time.strftime('%H:%M:%S')}] {line}"
        print(f"[ARefQueue] {entry}", flush=True)
        with self._lock:
            logs = self.state.setdefault("logs", [])
            logs.append(entry)
            if len(logs) > 50:
                del logs[:-50]

    def start(self, max_items: int = 100, concurrency: int = 5) -> Dict[str, Any]:
        cfg = load_config()
        if not str(cfg.get("llm_api_key") or "").strip():
            raise ValueError("请先在设置页填写 LLM API Key")
        concurrency = min(12, max(1, int(concurrency or 5)))
        with self._lock:
            if self.state["running"]:
                return dict(self.state)
            self._stop = False
            self.state.update(
                {"running": True, "done": 0, "total": 0, "errors": 0, "last_error": "", "message": "筛选未向量化杂图...", "logs": []}
            )
        threading.Thread(target=self._run, args=(int(max_items), concurrency), daemon=True).start()
        return self.status()

    def _run(self, max_items: int, concurrency: int) -> None:
        try:
            cfg = load_config()
            with self.db._conn() as conn:
                targets = [
                    dict(r)
                    for r in conn.execute(
                        "SELECT id, filename FROM a_refs WHERE llm_review_json = '{}' OR llm_review_json = '' OR llm_review_json IS NULL ORDER BY rating DESC, created_at DESC LIMIT ?",
                        (max_items,),
                    ).fetchall()
                ]
            total_n = len(targets)
            with self._lock:
                self.state["total"] = total_n
                self.state["message"] = f"A杂图并发向量化启动：{total_n} 张（{concurrency}并发）..."
            self._log(f"开始 A 素材杂图向量化：{total_n} 张 | 并发={concurrency}")

            counters = {"done": 0, "errs": 0, "skip": 0, "consec": 0}

            def _one(t: Dict[str, Any]) -> None:
                if self._stop:
                    return
                try:
                    rf = self.db.get_a_ref(t["id"])
                    if not rf:
                        return
                    rev, vec = analyze_a_ref_with_llm(rf, cfg)
                    self.db.save_a_ref_llm_review(t["id"], rev, ds_vec=vec)
                    with self._lock:
                        counters["done"] += 1
                        counters["consec"] = 0
                        self.state["done"] = counters["done"]
                        self.state["message"] = f"A杂图向量化中 {counters['done']}/{total_n}（跳过 {counters['skip']} · 异常 {counters['errs']}）"
                    self._log(f"✅ A杂图#{t['id']} -> 原型 {rev.get('archetype')} | {len(vec)}维向量")
                except Exception as exc:
                    err_s = str(exc)
                    if ("(400)" in err_s and "inappropriate" in err_s.lower()) or ("模型拒答" in err_s):
                        self.db.save_a_ref_llm_review(t["id"], {"skipped": True, "skip_reason": "上游网关 400 拦截"})
                        with self._lock:
                            counters["skip"] += 1
                            self.state["errors"] = counters["errs"] + counters["skip"]
                            self.state["last_error"] = err_s[:260]
                        self._log(f"⏭️ A杂图#{t['id']} 上游网关 400 拦截，已跳过")
                        return
                    with self._lock:
                        counters["errs"] += 1
                        counters["consec"] += 1
                        self.state["errors"] = counters["errs"] + counters["skip"]
                        self.state["last_error"] = err_s[:260]
                        trip = counters["consec"] >= max(5, concurrency + 2)
                    self._log(f"❌ A杂图#{t['id']} 失败：{err_s}")
                    if trip:
                        self._stop = True

            if targets and not self._stop:
                _one(targets[0])
            rest = targets[1:]
            if rest and not self._stop:
                with ThreadPoolExecutor(max_workers=concurrency) as pool:
                    futs = [pool.submit(_one, t) for t in rest]
                    for fut in as_completed(futs):
                        if self._stop:
                            break
                        try:
                            fut.result()
                        except Exception:
                            pass

            with self._lock:
                self.state["running"] = False
                self.state["message"] = f"A杂图向量化完成：成功 {counters['done']}/{total_n}（跳过 {counters['skip']} · 异常 {counters['errs']}）"
        except Exception as exc:
            self._log(f"❌ 队列异常：{exc}")
            with self._lock:
                self.state["running"] = False
                self.state["last_error"] = str(exc)[:260]
                self.state["message"] = f"A杂图队列异常：{exc}"

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
server.py — 分镜与双通道向量工坊本地 Web 服务（纯 Python 标准库 ThreadingHTTPServer，零额外 Web 框架依赖）
启动方式：python server.py --port 8765
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import shutil
import threading
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

from batch_dedup_scanner import (
    BatchDedupScanner,
    clean_duplicates_from_latest_report,
)
from capsule_builder import build_capsule_markdown
from llm_vision_auditor import (
    ARefAuditQueue,
    LLMAuditQueue,
    analyze_a_ref_with_llm,
    audit_a_item_with_llm,
    extract_b_skeleton_with_llm,
    extract_clean_prompt_for_llm,
    test_llm_connection,
)
from media_importer import (
    IMAGE_EXTS,
    diagnose_danbooru_gallery,
    fetch_danbooru_image_bytes,
    get_or_create_thumb,
    natural_sort_key,
    sanitize_filename,
    save_booru_post_to_a_ref,
    search_danbooru_gallery,
    smart_import,
    smart_import_a_ref,
)
from meta_parser import parse_image_metadata
from retriever_a import ChannelARetriever
from studio_db import (
    MEDIA_DIR,
    STUDIO_ROOT,
    StudioDB,
    ensure_dirs,
    file_sha256,
    load_config,
    save_config,
)
from taxonomy import FACET_SCHEMA_SUMMARY

STATIC_INDEX = STUDIO_ROOT / "static" / "index.html"

DB = StudioDB()
RETRIEVER_A = ChannelARetriever(DB)
BATCH_SCANNER = BatchDedupScanner(DB)
LLM_QUEUE = LLMAuditQueue(DB)
AREF_QUEUE = ARefAuditQueue(DB)


def _analyze_and_store_a(file_path: Path, filename: str) -> Dict[str, Any]:
    sha = file_sha256(file_path)
    meta = parse_image_metadata(file_path)
    return DB.upsert_a_item(
        sha=sha,
        filename=filename,
        file_path=str(file_path.resolve()),
        meta=meta,
        vision=None,
        diff={},
    )


def _disk_free_gb(drive: str) -> float:
    try:
        return round(shutil.disk_usage(drive).free / 1e9, 1)
    except Exception:
        return -1.0


class StudioHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        # 仅在报错或需要时输出简洁日志
        pass

    def _send_json(self, data: Any, status: int = 200) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _send_bytes(self, data: bytes, content_type: str, status: int = 200, cache_sec: int = 0) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        if cache_sec > 0:
            self.send_header("Cache-Control", f"public, max-age={cache_sec}")
        else:
            self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _read_json_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length") or "0")
        if length <= 0:
            return {}
        # 单次上传上限 80 MB（足够超高清 PNG）
        if length > 80 * 1024 * 1024:
            raise ValueError("请求体超过 80MB 限制")
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        try:
            if path in ("/", "/index.html"):
                html = STATIC_INDEX.read_bytes()
                self._send_bytes(html, "text/html; charset=utf-8")
                return

            if path == "/api/status":
                self._send_json(
                    {
                        "ok": True,
                        "db": DB.stats(),
                        "codex_count": len(RETRIEVER_A.codex_entries),
                        "codex_nonempty_prompts": RETRIEVER_A.codex_nonempty_prompts,
                        "codex_unique_tags": RETRIEVER_A.codex_unique_tags,
                        "codex_path": RETRIEVER_A.loaded_path,
                        "batch_scan": BATCH_SCANNER.status(),
                        "llm_queue": LLM_QUEUE.status(),
                        "disks_free_gb": {
                            "C": _disk_free_gb("C:\\"),
                            "D": _disk_free_gb("D:\\"),
                            "Root": _disk_free_gb(str(STUDIO_ROOT.anchor or "C:\\")),
                        },
                    }
                )
                return

            if path == "/api/config":
                cfg = load_config()
                # 脱敏返回 phpsessid 状态（前端可覆盖保存）
                safe = dict(cfg)
                safe["phpsessid_set"] = bool(cfg.get("phpsessid"))
                self._send_json({"ok": True, "config": safe})
                return

            if path == "/api/image":
                raw_p = (qs.get("path") or [""])[0]
                want_thumb = (qs.get("thumb") or ["0"])[0] == "1"
                img_path = Path(raw_p)
                if not raw_p or img_path.suffix.lower() not in IMAGE_EXTS or not img_path.exists():
                    self._send_json({"ok": False, "error": "图片不存在或格式不支持"}, status=404)
                    return
                serve_path = img_path
                if want_thumb:
                    t = get_or_create_thumb(img_path, max_side=380)
                    if t is not None:
                        serve_path = t
                ctype = mimetypes.guess_type(str(serve_path))[0] or "application/octet-stream"
                self._send_bytes(serve_path.read_bytes(), ctype, cache_sec=3600)
                return

            if path == "/api/a/dates":
                self._send_json({"ok": True, "dates": DB.list_a_dates()})
                return

            if path == "/api/a/items":
                q = (qs.get("q") or [""])[0]
                inc = (qs.get("inc") or [""])[0]
                exc = (qs.get("exc") or [""])[0]
                date_g = (qs.get("date") or [""])[0]
                sort_m = (qs.get("sort") or ["newest"])[0]
                page = int((qs.get("page") or ["1"])[0])
                page_size = int((qs.get("page_size") or ["60"])[0])
                sim_raw = (qs.get("similar_to") or [""])[0]
                sim_id = int(sim_raw) if sim_raw.isdigit() else None
                use_taste = (qs.get("taste") or ["0"])[0] == "1"
                res = RETRIEVER_A.search_real_a_items(
                    query=q,
                    include_tags=inc,
                    exclude_tags=exc,
                    date_group=date_g,
                    sort=sort_m,
                    page=page,
                    page_size=page_size,
                    similar_to_id=sim_id,
                    use_taste_direction=use_taste,
                )
                self._send_json({"ok": True, **res})
                return

            if path == "/api/a/variants":
                rep_id = int((qs.get("rep_id") or ["0"])[0])
                limit = min(200, max(10, int((qs.get("limit") or ["80"])[0])))
                self._send_json({"ok": True, "variants": DB.get_a_variants(rep_id, limit=limit)})
                return

            if path == "/api/a/batch_status":
                self._send_json(
                    {
                        "ok": True,
                        "batch_scan": BATCH_SCANNER.status(),
                        "llm_queue": LLM_QUEUE.status(),
                    }
                )
                return

            if path == "/api/taxonomy":
                self._send_json({"ok": True, "facets": FACET_SCHEMA_SUMMARY})
                return

            if path == "/api/a/codex_search":
                q = (qs.get("q") or [""])[0]
                inc = (qs.get("inc") or [""])[0]
                exc = (qs.get("exc") or [""])[0]
                f_subject = (qs.get("f_subject") or [""])[0]
                f_action = (qs.get("f_action") or [""])[0]
                f_outfit = (qs.get("f_outfit") or [""])[0]
                f_setting = (qs.get("f_setting") or [""])[0]
                f_layout = (qs.get("f_layout") or [""])[0]
                mode = (qs.get("mode") or ["balanced"])[0]
                top_k = int((qs.get("top_k") or ["24"])[0])
                res = RETRIEVER_A.search_codex(
                    query=q,
                    include_tags=inc,
                    exclude_tags=exc,
                    f_subject=f_subject,
                    f_action=f_action,
                    f_outfit=f_outfit,
                    f_setting=f_setting,
                    f_layout=f_layout,
                    mode=mode,
                    top_k=min(60, max(4, top_k)),
                )
                self._send_json({"ok": True, **res})
                return

            if path == "/api/a_refs":
                st = (qs.get("type") or [""])[0]
                q = (qs.get("q") or [""])[0]
                page = int((qs.get("page") or ["1"])[0])
                page_size = int((qs.get("page_size") or ["60"])[0])
                sim_raw = (qs.get("similar_to") or [""])[0]
                sim_id = int(sim_raw) if sim_raw.isdigit() else None
                res = DB.list_a_refs(source_type=st, query=q, page=page, page_size=page_size, similar_to_id=sim_id)
                self._send_json({"ok": True, **res})
                return

            if path == "/api/a_refs/llm_status":
                self._send_json({"ok": True, "aref_queue": AREF_QUEUE.status()})
                return

            if path == "/api/danbooru/search":
                tags = (qs.get("tags") or [""])[0]
                page = int((qs.get("page") or ["1"])[0])
                limit = int((qs.get("limit") or ["25"])[0])
                rating = (qs.get("rating") or ["g"])[0]
                order = (qs.get("order") or ["new"])[0]
                site = (qs.get("site") or ["safebooru"])[0]
                res = search_danbooru_gallery(
                    tags=tags, page=page, limit=limit, rating=rating, order=order, site=site, cfg=load_config()
                )
                self._send_json({"ok": True, **res})
                return

            if path == "/api/danbooru/img":
                raw_u = (qs.get("url") or [""])[0]
                fb_u = (qs.get("fallback") or [""])[0]
                try:
                    img_bytes, ctype = fetch_danbooru_image_bytes(raw_u, cfg=load_config(), fallback_url=fb_u)
                    self._send_bytes(img_bytes, ctype, cache_sec=3600)
                except Exception as exc:
                    print(f"[Booru Img Proxy ERROR] {exc} | url={raw_u[:120]}")
                    self._send_json({"ok": False, "error": str(exc)}, status=502)
                return

            if path == "/api/danbooru/diag":
                test_u = (qs.get("url") or [""])[0]
                res = diagnose_danbooru_gallery(test_url=test_u, cfg=load_config())
                self._send_json({"ok": True, **res})
                return

            if path == "/api/b/sources":
                self._send_json({"ok": True, "sources": DB.list_b_sources(limit=200)})
                return

            if path == "/api/b/blocks":
                q = (qs.get("q") or [""])[0]
                min_p = int((qs.get("min_p") or ["0"])[0])
                max_p = int((qs.get("max_p") or ["99"])[0])
                self._send_json({"ok": True, "blocks": DB.list_b_blocks(query=q, min_panels=min_p, max_panels=max_p)})
                return

            self._send_json({"ok": False, "error": f"未知路径: {path}"}, status=404)
        except Exception as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=500)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        try:
            body = self._read_json_body()

            if path == "/api/config":
                cfg = save_config(body)
                if "naicodex_path" in body:
                    RETRIEVER_A.load_codex(cfg.get("naicodex_path"))
                self._send_json(
                    {
                        "ok": True,
                        "config": cfg,
                        "codex_count": len(RETRIEVER_A.codex_entries),
                        "codex_nonempty_prompts": RETRIEVER_A.codex_nonempty_prompts,
                        "codex_unique_tags": RETRIEVER_A.codex_unique_tags,
                    }
                )
                return

            if path == "/api/a/upload":
                fname = sanitize_filename(Path(str(body.get("filename") or "upload.png")).stem, max_len=48)
                ext = Path(str(body.get("filename") or "upload.png")).suffix.lower()
                if ext not in IMAGE_EXTS:
                    ext = ".png"
                b64 = str(body.get("data_base64") or "")
                if "," in b64:
                    b64 = b64.split(",", 1)[1]
                raw_bytes = base64.b64decode(b64)
                ensure_dirs()
                import hashlib

                h12 = hashlib.sha256(raw_bytes).hexdigest()[:12]
                dest = MEDIA_DIR / "a_uploads" / f"{h12}_{fname}{ext}"
                if not dest.exists():
                    dest.write_bytes(raw_bytes)
                item = _analyze_and_store_a(dest, f"{fname}{ext}")
                self._send_json({"ok": True, "item": item})
                return

            if path == "/api/a/import_folder":
                folder = Path(str(body.get("folder") or "").strip().strip('"'))
                recursive = bool(body.get("recursive", False))
                max_files = min(200, max(1, int(body.get("max_files") or 60)))
                if not folder.exists() or not folder.is_dir():
                    raise FileNotFoundError(f"文件夹不存在: {folder}")
                it = folder.rglob("*") if recursive else folder.iterdir()
                files = [f for f in it if f.is_file() and f.suffix.lower() in IMAGE_EXTS]
                files.sort(key=lambda x: natural_sort_key(str(x)))
                files = files[:max_files]
                imported = []
                errors = []
                for f in files:
                    try:
                        imported.append(_analyze_and_store_a(f, f.name))
                    except Exception as exc:
                        errors.append({"file": f.name, "error": str(exc)})
                self._send_json({"ok": True, "count": len(imported), "errors": errors, "items": imported[:20]})
                return

            if path == "/api/a/promote_variant":
                rep_id = int(body["rep_item_id"])
                var_id = int(body["variant_id"])
                vlist = DB.get_a_variants(rep_id, limit=500)
                target = next((v for v in vlist if v["id"] == var_id), None)
                if not target:
                    raise ValueError("未找到该折叠变体")
                fp = Path(target["file_path"])
                if not fp.exists():
                    raise FileNotFoundError(f"原图文件不存在: {fp}")
                new_sha = file_sha256(fp)
                meta = parse_image_metadata(fp)
                updated = DB.swap_variant_to_rep(rep_id, var_id, new_sha, meta, None, {})
                self._send_json({"ok": True, "item": updated})
                return

            if path == "/api/a/batch_scan":
                folder = str(body.get("folder") or "").strip()
                threshold = float(body.get("threshold") or 0.95)
                ignore_artists = bool(body.get("ignore_artists", True))
                keep_strategy = str(body.get("keep_strategy") or "newest")
                st = BATCH_SCANNER.start(
                    root_folder=folder,
                    threshold=threshold,
                    ignore_artists=ignore_artists,
                    keep_strategy=keep_strategy,
                )
                self._send_json({"ok": True, "batch_scan": st})
                return

            if path == "/api/a/batch_stop":
                BATCH_SCANNER.stop()
                self._send_json({"ok": True, "batch_scan": BATCH_SCANNER.status()})
                return

            if path == "/api/a/clean_duplicates":
                permanent = bool(body.get("permanent", False))
                res = clean_duplicates_from_latest_report(permanent=permanent)
                self._send_json({"ok": True, **res})
                return

            if path == "/api/llm/test":
                merged = load_config()
                for k in ("llm_base_url", "llm_api_key", "llm_model", "llm_use_proxy", "proxy"):
                    if k in body:
                        merged[k] = body[k]
                res = test_llm_connection(merged, test_vision=bool(body.get("test_vision", True)))
                self._send_json({"ok": True, "report": res})
                return

            if path == "/api/a/llm_audit":
                item_id = int(body["id"])
                item = DB.get_a_item(item_id)
                if not item:
                    raise ValueError(f"未找到 A#{item_id}")
                review, ds_vec = audit_a_item_with_llm(item, load_config())
                expected_sha = str(item.get("sha256") or "")
                updated = DB.save_a_llm_review(
                    item_id,
                    review,
                    ds_visual_vec=ds_vec,
                    expected_sha=expected_sha or None,
                )
                self._send_json({"ok": True, "item": updated, "review": review})
                return

            if path == "/api/a/llm_queue_start":
                max_items = min(2000, max(1, int(body.get("max_items") or 50)))
                strategy = str(body.get("strategy") or "anchor_only")
                date_group = str(body.get("date") or "")
                concurrency = min(16, max(1, int(body.get("concurrency") or 5)))
                st = LLM_QUEUE.start(
                    max_items=max_items,
                    strategy=strategy,
                    date_group=date_group,
                    concurrency=concurrency,
                )
                self._send_json({"ok": True, "llm_queue": st})
                return

            if path == "/api/a/llm_queue_stop":
                self._send_json({"ok": True, "llm_queue": LLM_QUEUE.stop()})
                return

            if path == "/api/b/llm_extract_block":
                frame_paths = body.get("frame_paths") or []
                hint = str(body.get("hint") or "")
                res = extract_b_skeleton_with_llm(frame_paths, hint=hint, cfg=load_config())
                self._send_json({"ok": True, "skeleton": res})
                return

            if path == "/api/a/feedback":
                item_id = int(body["id"])
                updated = DB.update_a_feedback(
                    item_id=item_id,
                    rating=body.get("user_rating"),
                    user_tags=body.get("user_tags"),
                    user_note=body.get("user_note"),
                )
                self._send_json({"ok": True, "item": updated})
                return

            if path == "/api/b/ext_upload_page":
                src_type = str(body.get("source_type") or "pixiv")
                src_ref = str(body.get("source_ref") or "").strip()
                item_id = sanitize_filename(str(body.get("item_id") or src_ref.split(":")[-1] or "item"), max_len=32)
                title = str(body.get("title") or item_id).strip()
                author = str(body.get("author") or "").strip()
                tags = body.get("tags") or []
                page_idx = int(body.get("page_index") or 0)
                ext = str(body.get("ext") or ".png").lower()
                if not ext.startswith("."):
                    ext = "." + ext
                if ext not in IMAGE_EXTS:
                    ext = ".png"
                b64 = str(body.get("data_base64") or "")
                if "," in b64:
                    b64 = b64.split(",", 1)[1]
                raw_bytes = base64.b64decode(b64)
                ensure_dirs()
                bucket = "pixiv" if src_type == "pixiv" else "x"
                folder_name = f"{item_id}_{sanitize_filename(title, max_len=40)}"
                out_dir = MEDIA_DIR / bucket / folder_name
                out_dir.mkdir(parents=True, exist_ok=True)
                dest = out_dir / f"{item_id}_p{page_idx:03d}{ext}"
                dest.write_bytes(raw_bytes)

                source_record = None
                if bool(body.get("finalize", False)):
                    all_imgs = [
                        str(f.resolve())
                        for f in out_dir.iterdir()
                        if f.is_file() and f.suffix.lower() in IMAGE_EXTS
                    ]
                    all_imgs.sort(key=natural_sort_key)
                    source_record = DB.upsert_b_source(
                        source_type=src_type,
                        source_ref=src_ref or f"{bucket}:{item_id}",
                        title=title,
                        author=author,
                        tags=[str(t) for t in tags],
                        image_paths=all_imgs,
                    )
                self._send_json({"ok": True, "saved_path": str(dest), "source": source_record})
                return

            if path == "/api/a_refs/ext_upload_page":
                src_type = str(body.get("source_type") or "pixiv")
                src_ref = str(body.get("source_ref") or "").strip()
                item_id = sanitize_filename(str(body.get("item_id") or src_ref.split(":")[-1] or "item"), max_len=32)
                title = str(body.get("title") or item_id).strip()
                author = str(body.get("author") or "").strip()
                tags = body.get("tags") or []
                page_idx = int(body.get("page_index") or 0)
                ext = str(body.get("ext") or ".png").lower()
                if not ext.startswith("."):
                    ext = "." + ext
                if ext not in IMAGE_EXTS:
                    ext = ".png"
                b64 = str(body.get("data_base64") or "")
                if "," in b64:
                    b64 = b64.split(",", 1)[1]
                raw_bytes = base64.b64decode(b64)
                ensure_dirs()
                bucket = "pixiv" if src_type == "pixiv" else "x"
                folder_name = f"{item_id}_{sanitize_filename(title, max_len=40)}"
                out_dir = MEDIA_DIR / bucket / folder_name
                out_dir.mkdir(parents=True, exist_ok=True)
                dest = out_dir / f"{item_id}_p{page_idx:03d}{ext}"
                dest.write_bytes(raw_bytes)
                ref_item = DB.upsert_a_ref(
                    source_type=src_type,
                    file_path=str(dest),
                    filename=dest.name,
                    source_ref=f"{src_ref or bucket + ':' + item_id}:{page_idx}",
                    title=f"{title} (P{page_idx+1})",
                    author=author,
                    tags=", ".join(str(t) for t in tags),
                )
                self._send_json({"ok": True, "saved_path": str(dest), "item": ref_item})
                return

            if path == "/api/a_refs/llm_analyze":
                rid = int(body["id"])
                rf = DB.get_a_ref(rid)
                if not rf:
                    raise ValueError(f"未找到 A杂图#{rid}")
                rev, vec = analyze_a_ref_with_llm(rf, load_config())
                updated = DB.save_a_ref_llm_review(rid, rev, ds_vec=vec)
                self._send_json({"ok": True, "item": updated, "review": rev})
                return

            if path == "/api/a_refs/llm_queue_start":
                max_items = min(500, max(1, int(body.get("max_items") or 100)))
                concurrency = min(12, max(1, int(body.get("concurrency") or 5)))
                st = AREF_QUEUE.start(max_items=max_items, concurrency=concurrency)
                self._send_json({"ok": True, "aref_queue": st})
                return

            if path == "/api/a_refs/llm_queue_stop":
                self._send_json({"ok": True, "aref_queue": AREF_QUEUE.stop()})
                return

            if path == "/api/a_refs/import":
                raw_text = str(body.get("inputs") or "").strip()
                lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
                if not lines:
                    raise ValueError("请输入至少一条 Danbooru / X / Pixiv 链接或本地图片/目录路径")
                cfg = load_config()
                imported = []
                errors = []
                for ln in lines:
                    try:
                        items = smart_import_a_ref(ln, DB, cfg)
                        imported.extend(items)
                    except Exception as exc:
                        errors.append({"input": ln, "error": str(exc)})
                self._send_json({"ok": True, "imported": imported, "count": len(imported), "errors": errors})
                return

            if path == "/api/a_refs/feedback":
                rid = int(body["id"])
                updated = DB.update_a_ref_feedback(
                    rid=rid,
                    rating=body.get("rating"),
                    tags=body.get("tags"),
                    note=body.get("note"),
                    title=body.get("title"),
                )
                self._send_json({"ok": True, "item": updated})
                return

            if path == "/api/b/transfer_to_a_refs":
                source_id = body.get("source_id")
                frame_paths = body.get("frame_paths") or []
                src = DB.get_b_source(int(source_id)) if source_id else None
                if not frame_paths and src:
                    frame_paths = src.get("image_paths") or []
                if not frame_paths:
                    raise ValueError("没有可转入的图片路径")
                tags_str = ", ".join(src.get("tags") or []) if src else ""
                author = src.get("author") or "" if src else ""
                base_title = src.get("title") or "B库转入" if src else "B库转入"
                added = []
                for i, fp in enumerate(frame_paths, start=1):
                    p = Path(str(fp))
                    if not p.exists():
                        continue
                    item = DB.upsert_a_ref(
                        source_type="b_transfer",
                        file_path=str(p),
                        filename=p.name,
                        source_ref=f"b_source:{src['id']}" if src else "",
                        title=f"{base_title} (P{i})",
                        author=author,
                        tags=tags_str,
                    )
                    added.append(item)
                self._send_json({"ok": True, "count": len(added), "items": added})
                return

            if path == "/api/b/import":
                raw_text = str(body.get("inputs") or "").strip()
                recursive = bool(body.get("recursive", False))
                custom_title = str(body.get("title") or "")
                lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
                if not lines:
                    raise ValueError("请输入至少一个 Pixiv/X 链接或本地目录路径")
                results = []
                errors = []
                for ln in lines:
                    try:
                        src = smart_import(ln, DB, recursive=recursive, custom_title=custom_title if len(lines) == 1 else "")
                        results.append(src)
                    except Exception as exc:
                        errors.append({"input": ln, "error": str(exc)})
                self._send_json({"ok": True, "imported": results, "errors": errors})
                return

            if path == "/api/danbooru/save_post":
                cfg = load_config()
                posts_in = body.get("posts")
                if not isinstance(posts_in, list):
                    p_single = body.get("post")
                    posts_in = [p_single] if isinstance(p_single, dict) else []
                saved_items = []
                errs = []
                for p in posts_in:
                    try:
                        saved_items.append(save_booru_post_to_a_ref(p, DB, cfg=cfg))
                    except Exception as exc:
                        errs.append({"id": p.get("id") if isinstance(p, dict) else "?", "error": str(exc)})
                self._send_json({"ok": True, "count": len(saved_items), "items": saved_items, "errors": errs})
                return

            if path == "/api/b/block":
                blk = DB.save_b_block(body)
                self._send_json({"ok": True, "block": blk})
                return

            if path == "/api/capsule/export":
                res = build_capsule_markdown(
                    db=DB,
                    goal=str(body.get("goal") or ""),
                    character_locks=str(body.get("character_locks") or ""),
                    invariants=str(body.get("invariants") or ""),
                    forbid=str(body.get("forbid") or ""),
                    b_block_ids=body.get("b_block_ids") or [],
                    a_item_ids=body.get("a_item_ids") or [],
                    codex_picks=body.get("codex_picks") or [],
                    a_ref_ids=body.get("a_ref_ids") or [],
                )
                self._send_json({"ok": True, **res})
                return

            self._send_json({"ok": False, "error": f"未知接口: {path}"}, status=404)
        except Exception as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=400)

    def do_DELETE(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
        try:
            rid = int((qs.get("id") or ["0"])[0])
            delete_files = (qs.get("delete_files") or ["0"])[0] == "1"
            deleted_count = 0
            delete_errors: List[str] = []

            if path == "/api/a/item":
                if delete_files:
                    item = DB.get_a_item(rid)
                    if item and item.get("file_path"):
                        fp = Path(item["file_path"])
                        if fp.exists() and fp.is_file():
                            try:
                                fp.unlink()
                                deleted_count += 1
                            except Exception as exc:
                                delete_errors.append(str(exc))
                ok = DB.delete_a_item(rid)
                self._send_json({"ok": ok, "deleted_files": deleted_count, "delete_errors": delete_errors})
                return

            if path == "/api/b/source":
                if delete_files:
                    src = DB.get_b_source(rid)
                    if src:
                        parent_dirs = set()
                        for raw_p in src.get("image_paths") or []:
                            fp = Path(raw_p)
                            if fp.exists() and fp.is_file():
                                parent_dirs.add(fp.parent)
                                try:
                                    fp.unlink()
                                    deleted_count += 1
                                except Exception as exc:
                                    delete_errors.append(f"{fp.name}: {exc}")
                        # 若删除原图后目录已空（例如 Pixiv/X 下载子目录），顺手清理空目录
                        for pd in sorted(parent_dirs, key=lambda x: len(str(x)), reverse=True):
                            try:
                                if pd.exists() and pd.is_dir() and not any(pd.iterdir()):
                                    pd.rmdir()
                            except Exception:
                                pass
                ok = DB.delete_b_source(rid)
                self._send_json({"ok": ok, "deleted_files": deleted_count, "delete_errors": delete_errors})
                return

            if path == "/api/danbooru/save_post":
                cfg = load_config()
                posts_in = body.get("posts")
                if not isinstance(posts_in, list):
                    p_single = body.get("post")
                    posts_in = [p_single] if isinstance(p_single, dict) else []
                saved_items = []
                errs = []
                for p in posts_in:
                    try:
                        saved_items.append(save_booru_post_to_a_ref(p, DB, cfg=cfg))
                    except Exception as exc:
                        errs.append({"id": p.get("id") if isinstance(p, dict) else "?", "error": str(exc)})
                self._send_json({"ok": True, "count": len(saved_items), "items": saved_items, "errors": errs})
                return

            if path == "/api/b/block":
                self._send_json({"ok": DB.delete_b_block(rid)})
                return
            self._send_json({"ok": False, "error": f"未知删除路径: {path}"}, status=404)
        except Exception as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=400)


def main() -> None:
    parser = argparse.ArgumentParser(description="分镜与双通道向量工坊 Web UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    # 强制把可能的 HF 环境变量锁到 D 盘，绝不污染 C 盘
    os.environ["HF_HOME"] = str(STUDIO_ROOT / "models" / "hf")
    ensure_dirs()

    httpd = ThreadingHTTPServer((args.host, args.port), StudioHandler)
    print(f"[Storyboard Studio] 已启动: http://{args.host}:{args.port}")
    print(f"[Storyboard Studio] 灵感词典加载: {len(RETRIEVER_A.codex_entries)} 条 ({RETRIEVER_A.loaded_path})")
    print(f"[Storyboard Studio] 审核与语义向量引擎: DeepSeek Vision (纯 VLM 多模态管线)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[Storyboard Studio] 已停止。")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()

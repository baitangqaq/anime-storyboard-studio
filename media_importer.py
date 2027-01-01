#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
media_importer.py — 通道 B 多源素材导入器（Pixiv / X-Twitter / 本地漫画图包）+ 极速缩略图缓存
- Pixiv 下载至 ./media/pixiv\
- X 推文原图下载至 ./media/x\
- 本地漫画目录零拷贝原地引用（自然排序 1, 2, ..., 10）
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import requests
from requests.adapters import HTTPAdapter
from PIL import Image

from studio_db import CACHE_DIR, MEDIA_DIR, StudioDB, load_config

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
PIXIV_ID_RE = re.compile(r"(?:pixiv\.net/(?:[a-z]{2}/)?artworks/|illust_id=)(\d{5,12})")
PXIMG_RE = re.compile(r"^https?://i\.pximg\.net/.+?/(\d{5,12})_p(\d+)\.[a-zA-Z0-9]+")
X_URL_RE = re.compile(r"(?:x\.com|twitter\.com|fxtwitter\.com|vxtwitter\.com)/([A-Za-z0-9_]+)/status/(\d+)")

SAFE_NAME_RE = re.compile(r'[\\/:*?"<>|\r\n\t]+')


def natural_sort_key(path_str: str) -> List[Any]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", str(path_str))]


def sanitize_filename(name: str, max_len: int = 48) -> str:
    clean = SAFE_NAME_RE.sub("_", (name or "").strip()).strip(". _")
    return (clean[:max_len] if clean else "untitled")


def _build_session(cfg: Dict[str, Any], referer: str = "") -> requests.Session:
    sess = requests.Session()
    sess.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
            ),
        }
    )
    if referer:
        sess.headers["Referer"] = referer
    proxy = str(cfg.get("proxy") or "").strip()
    if proxy:
        sess.proxies = {"http": proxy, "https": proxy}
    return sess


def get_or_create_thumb(image_path: str | Path, max_side: int = 380) -> Optional[Path]:
    src = Path(image_path)
    if not src.exists() or not src.is_file():
        return None
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(f"{src.resolve()}|{src.stat().st_mtime_ns}|{max_side}".encode("utf-8")).hexdigest()
    thumb = CACHE_DIR / f"{key}.jpg"
    if thumb.exists():
        return thumb
    try:
        with Image.open(src) as im:
            im = im.convert("RGB")
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            im.save(thumb, format="JPEG", quality=82, optimize=True)
        return thumb
    except Exception:
        return None


def import_pixiv(url_or_id: str, db: StudioDB, cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """抓取 Pixiv 单图/多页漫画作品全部原图到 D 盘并登记到 b_sources。"""
    cfg = cfg or load_config()
    raw = url_or_id.strip()
    m = PIXIV_ID_RE.search(raw)
    if m:
        illust_id = m.group(1)
    elif raw.isdigit() and 5 <= len(raw) <= 12:
        illust_id = raw
    else:
        pm = PXIMG_RE.match(raw)
        if pm:
            illust_id = pm.group(1)
        else:
            raise ValueError(f"无法识别 Pixiv 链接或作品 ID: {raw}")

    sess = _build_session(cfg, referer="https://www.pixiv.net/")
    sess.headers["Accept"] = "application/json"
    phpsessid = str(cfg.get("phpsessid") or "").strip()
    if phpsessid:
        sess.cookies.set("PHPSESSID", phpsessid, domain=".pixiv.net")

    meta_resp = sess.get(f"https://www.pixiv.net/ajax/illust/{illust_id}", timeout=20)
    meta_resp.raise_for_status()
    meta_json = meta_resp.json()
    if meta_json.get("error"):
        raise RuntimeError(f"Pixiv 接口报错: {meta_json.get('message') or '请检查 PHPSESSID 与代理'}")
    body = meta_json.get("body") or {}
    title = str(body.get("title") or f"pixiv_{illust_id}")
    author = str(body.get("userName") or "")
    tags = [str(t.get("tag")) for t in ((body.get("tags") or {}).get("tags") or []) if isinstance(t, dict) and t.get("tag")]

    pages_resp = sess.get(f"https://www.pixiv.net/ajax/illust/{illust_id}/pages", timeout=20)
    pages_resp.raise_for_status()
    pages_json = pages_resp.json()
    if pages_json.get("error"):
        raise RuntimeError(f"获取分页失败: {pages_json.get('message')}")
    pages = pages_json.get("body") or []
    if not pages:
        raise RuntimeError("未获取到任何图片分页（部分登录可见作品需在设置中填写有效 PHPSESSID）")

    out_dir = MEDIA_DIR / "pixiv" / f"{illust_id}_{sanitize_filename(title)}"
    out_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: List[str] = []
    for idx, p in enumerate(pages):
        urls = p.get("urls") or {}
        img_url = urls.get("original") or urls.get("regular") or urls.get("small")
        if not img_url:
            continue
        ext = Path(urlparse(img_url).path).suffix.lower() or ".jpg"
        dest = out_dir / f"{illust_id}_p{idx:03d}{ext}"
        if not dest.exists() or dest.stat().st_size == 0:
            r = sess.get(img_url, timeout=30)
            r.raise_for_status()
            dest.write_bytes(r.content)
            time.sleep(0.15)
        saved_paths.append(str(dest))

    if not saved_paths:
        raise RuntimeError("所有分页下载均失败")

    return db.upsert_b_source(
        source_type="pixiv",
        source_ref=f"pixiv:{illust_id}",
        title=title,
        author=author,
        tags=tags,
        image_paths=saved_paths,
    )


def import_x_tweet(url: str, db: StudioDB, cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """通过 FxTwitter / VxTwitter 公开 JSON 接口抓取推文全部高画质原图到 D 盘并登记到 b_sources。"""
    cfg = cfg or load_config()
    raw = url.strip()
    m = X_URL_RE.search(raw)
    if not m:
        raise ValueError(f"无法识别 X / Twitter 推文链接: {raw}")
    username, tweet_id = m.group(1), m.group(2)

    sess = _build_session(cfg)
    sess.headers["Accept"] = "application/json"

    media_urls: List[str] = []
    title = ""
    author = username
    tags: List[str] = []
    errors: List[str] = []

    # 1) FxTwitter 优先
    try:
        r = sess.get(f"https://api.fxtwitter.com/{username}/status/{tweet_id}", timeout=20)
        if r.status_code == 200:
            data = r.json()
            tw = data.get("tweet") or {}
            author_obj = tw.get("author") or {}
            author = str(author_obj.get("name") or author_obj.get("screen_name") or username)
            raw_text = str(tw.get("text") or "").strip()
            title = raw_text.splitlines()[0][:60] if raw_text else f"@{username}_{tweet_id}"
            tags = re.findall(r"#([^\s#]+)", raw_text)
            media = tw.get("media") or {}
            for ph in media.get("photos") or []:
                u = ph.get("url")
                if u:
                    media_urls.append(u)
            if not media_urls:
                for item in media.get("all") or []:
                    u = item.get("url") or item.get("thumbnail_url")
                    if u and item.get("type") == "photo":
                        media_urls.append(u)
    except Exception as exc:
        errors.append(f"fxtwitter: {exc}")

    # 2) VxTwitter 兜底
    if not media_urls:
        try:
            r = sess.get(f"https://api.vxtwitter.com/{username}/status/{tweet_id}", timeout=20)
            if r.status_code == 200:
                data = r.json()
                author = str(data.get("user_name") or data.get("user_screen_name") or username)
                raw_text = str(data.get("text") or "").strip()
                title = title or (raw_text.splitlines()[0][:60] if raw_text else f"@{username}_{tweet_id}")
                tags = tags or re.findall(r"#([^\s#]+)", raw_text)
                for m_item in data.get("media_extended") or []:
                    if m_item.get("type") == "image" and m_item.get("url"):
                        media_urls.append(str(m_item["url"]))
                if not media_urls:
                    for u in data.get("mediaURLs") or []:
                        media_urls.append(str(u))
        except Exception as exc:
            errors.append(f"vxtwitter: {exc}")

    if not media_urls:
        hint = "；".join(errors) if errors else "该推文不含图片，或需检查本地代理/推文受限"
        raise RuntimeError(f"未获取到 X 推文图片（{hint}）")

    out_dir = MEDIA_DIR / "x" / f"{sanitize_filename(username)}_{tweet_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: List[str] = []
    for idx, img_url in enumerate(media_urls):
        # 请求 Twitter 原图画质
        dl_url = img_url
        if "pbs.twimg.com/media/" in dl_url and "name=" not in dl_url:
            sep = "&" if "?" in dl_url else "?"
            dl_url = f"{dl_url}{sep}name=orig"
        path_part = urlparse(img_url).path
        ext = Path(path_part).suffix.lower()
        if ext not in IMAGE_EXTS:
            ext = ".jpg"
        dest = out_dir / f"{tweet_id}_p{idx:02d}{ext}"
        if not dest.exists() or dest.stat().st_size == 0:
            rr = sess.get(dl_url, timeout=30)
            rr.raise_for_status()
            dest.write_bytes(rr.content)
        saved_paths.append(str(dest))

    return db.upsert_b_source(
        source_type="x",
        source_ref=f"x:{tweet_id}",
        title=title or f"@{username}_{tweet_id}",
        author=author,
        tags=tags,
        image_paths=saved_paths,
    )


def import_local_folder(
    folder_path: str,
    db: StudioDB,
    recursive: bool = False,
    custom_title: str = "",
) -> Dict[str, Any]:
    """原地扫描本地漫画/图包目录（零拷贝），按自然页码排序登记到 b_sources。"""
    p = Path(folder_path.strip().strip('"'))
    if not p.exists() or not p.is_dir():
        raise FileNotFoundError(f"本地目录不存在: {p}")

    it = p.rglob("*") if recursive else p.iterdir()
    files = [str(f.resolve()) for f in it if f.is_file() and f.suffix.lower() in IMAGE_EXTS]
    files.sort(key=natural_sort_key)
    if not files:
        raise RuntimeError(f"目录内未发现图片文件（可尝试勾选递归扫描子目录）: {p}")

    title = custom_title.strip() or p.name
    return db.upsert_b_source(
        source_type="local",
        source_ref=f"local:{str(p.resolve()).lower()}",
        title=title,
        author="本地图包",
        tags=["local_pack"],
        image_paths=files,
    )


DANBOORU_POST_RE = re.compile(r"(?:danbooru\.donmai\.us|safebooru\.donmai\.us)/posts/(\d+)")


def import_danbooru_to_a_refs(url_or_id: str, db: StudioDB, cfg: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """从 Danbooru 公开 JSON API 抓取原图 + 角色/作品/画师/通用标签，入库到 A 素材杂图库 (`a_refs`)。"""
    cfg = cfg or load_config()
    raw = url_or_id.strip()
    m = DANBOORU_POST_RE.search(raw)
    if m:
        post_id = m.group(1)
    elif raw.isdigit() and 4 <= len(raw) <= 10:
        post_id = raw
    else:
        raise ValueError(f"无法识别 Danbooru 链接或 Post ID: {raw}")

    sess = _build_session(cfg)
    sess.headers["User-Agent"] = "StoryboardStudio/1.0 (local-personal-tool)"
    sess.headers["Accept"] = "application/json"

    resp = sess.get(f"https://danbooru.donmai.us/posts/{post_id}.json", timeout=20)
    resp.raise_for_status()
    post = resp.json()
    img_url = post.get("file_url") or post.get("large_file_url") or post.get("preview_file_url")
    if not img_url:
        raise RuntimeError(f"Danbooru #{post_id} 无可用图片直链（可能是黄金会员受限图）")

    ext = Path(urlparse(img_url).path).suffix.lower() or f".{post.get('file_ext') or 'jpg'}"
    if ext not in IMAGE_EXTS:
        raise RuntimeError(f"Danbooru #{post_id} 非静态图片格式 ({ext})")

    out_dir = MEDIA_DIR / "danbooru"
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"danbooru_{post_id}{ext}"
    if not dest.exists() or dest.stat().st_size == 0:
        fallback_u = post.get("large_file_url") or post.get("preview_file_url") or ""
        img_bytes, _ = fetch_danbooru_image_bytes(img_url, cfg=cfg, fallback_url=fallback_u)
        dest.write_bytes(img_bytes)

    artist = str(post.get("tag_string_artist") or "").strip()
    chars = str(post.get("tag_string_character") or "").strip()
    cpr = str(post.get("tag_string_copyright") or "").strip()
    gen = str(post.get("tag_string_general") or "").strip()
    tags_joined = ", ".join([t for t in [chars, cpr, gen] if t][:3]).replace(" ", ", ")
    # 清理多余逗号
    tags_clean = ", ".join([x.strip() for x in tags_joined.split(",") if x.strip()][:35])
    title = f"Danbooru #{post_id}" + (f" · {chars}" if chars else "")

    item = db.upsert_a_ref(
        source_type="danbooru",
        file_path=str(dest),
        filename=dest.name,
        source_ref=f"danbooru:{post_id}",
        title=title[:80],
        author=artist,
        tags=tags_clean,
    )
    return [item]


def import_x_to_a_refs(url: str, db: StudioDB, cfg: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """抓取 X/Twitter 推文全部原图直接入库 A 素材杂图库 (`a_refs`)，不污染 B 库漫画源。"""
    cfg = cfg or load_config()
    raw = url.strip()
    m = X_URL_RE.search(raw)
    if not m:
        raise ValueError(f"无法识别 X / Twitter 推文链接: {raw}")
    username, tweet_id = m.group(1), m.group(2)

    sess = _build_session(cfg)
    sess.headers["Accept"] = "application/json"

    media_urls: List[str] = []
    title = ""
    author = username
    tags: List[str] = []
    errors: List[str] = []

    try:
        r = sess.get(f"https://api.fxtwitter.com/{username}/status/{tweet_id}", timeout=20)
        if r.status_code == 200:
            data = r.json()
            tw = data.get("tweet") or {}
            author_obj = tw.get("author") or {}
            author = str(author_obj.get("name") or author_obj.get("screen_name") or username)
            raw_text = str(tw.get("text") or "").strip()
            title = raw_text.splitlines()[0][:60] if raw_text else f"@{username}_{tweet_id}"
            tags = re.findall(r"#([^\s#]+)", raw_text)
            media = tw.get("media") or {}
            for ph in media.get("photos") or []:
                if ph.get("url"):
                    media_urls.append(str(ph["url"]))
            if not media_urls:
                for item in media.get("all") or []:
                    u = item.get("url") or item.get("thumbnail_url")
                    if u and item.get("type") == "photo":
                        media_urls.append(str(u))
    except Exception as exc:
        errors.append(f"fxtwitter: {exc}")

    if not media_urls:
        try:
            r = sess.get(f"https://api.vxtwitter.com/{username}/status/{tweet_id}", timeout=20)
            if r.status_code == 200:
                data = r.json()
                author = str(data.get("user_name") or data.get("user_screen_name") or username)
                raw_text = str(data.get("text") or "").strip()
                title = title or (raw_text.splitlines()[0][:60] if raw_text else f"@{username}_{tweet_id}")
                tags = tags or re.findall(r"#([^\s#]+)", raw_text)
                for m_item in data.get("media_extended") or []:
                    if m_item.get("type") == "image" and m_item.get("url"):
                        media_urls.append(str(m_item["url"]))
                if not media_urls:
                    for u in data.get("mediaURLs") or []:
                        media_urls.append(str(u))
        except Exception as exc:
            errors.append(f"vxtwitter: {exc}")

    if not media_urls:
        hint = "；".join(errors) if errors else "该推文不含图片或需检查代理"
        raise RuntimeError(f"未获取到 X 推文图片（{hint}）")

    out_dir = MEDIA_DIR / "x" / f"{sanitize_filename(username)}_{tweet_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    items: List[Dict[str, Any]] = []
    tags_str = ", ".join(tags)
    for idx, img_url in enumerate(media_urls):
        dl_url = img_url
        if "pbs.twimg.com/media/" in dl_url and "name=" not in dl_url:
            sep = "&" if "?" in dl_url else "?"
            dl_url = f"{dl_url}{sep}name=orig"
        ext = Path(urlparse(img_url).path).suffix.lower()
        if ext not in IMAGE_EXTS:
            ext = ".jpg"
        dest = out_dir / f"{tweet_id}_p{idx:02d}{ext}"
        if not dest.exists() or dest.stat().st_size == 0:
            rr = sess.get(dl_url, timeout=30)
            rr.raise_for_status()
            dest.write_bytes(rr.content)
        items.append(
            db.upsert_a_ref(
                source_type="x",
                file_path=str(dest),
                filename=dest.name,
                source_ref=f"x:{tweet_id}:{idx}",
                title=f"{title or username} (P{idx+1})",
                author=author,
                tags=tags_str,
            )
        )
    return items


def _resolve_proxy(cfg: Optional[Dict[str, Any]] = None) -> Tuple[str, str, str]:
    """返回 (config_proxy, system_proxy, effective_proxy)，自动继承 Windows 系统代理给 curl/httpx。"""
    cfg = cfg or load_config()
    cfg_proxy = str(cfg.get("proxy") or "").strip()
    sys_proxies = urllib.request.getproxies() or {}
    sys_proxy = str(sys_proxies.get("https") or sys_proxies.get("http") or "").strip()
    if sys_proxy and "://" not in sys_proxy:
        sys_proxy = f"http://{sys_proxy}"
    if cfg_proxy and "://" not in cfg_proxy:
        cfg_proxy = f"http://{cfg_proxy}"
    eff = cfg_proxy or sys_proxy
    return cfg_proxy, sys_proxy, eff


def _booru_referer_for_host(host: str) -> str:
    h = (host or "").lower()
    if h == "yande.re" or h.endswith(".yande.re"):
        return "https://yande.re/"
    if h == "safebooru.donmai.us":
        return "https://safebooru.donmai.us/"
    return "https://danbooru.donmai.us/"


def _is_allowed_booru_host(host: str) -> bool:
    h = (host or "").lower()
    return (
        h == "donmai.us"
        or h.endswith(".donmai.us")
        or h == "yande.re"
        or h.endswith(".yande.re")
    )


def search_danbooru_gallery(
    tags: str = "",
    page: int = 1,
    limit: int = 25,
    rating: str = "g",  # g | s | all
    order: str = "new",   # new | score | favcount | random
    site: str = "safebooru",  # safebooru | danbooru | yandere
    cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """多站 Booru 在线画廊检索（参考 Aaalice BooruGalleryNode：Danbooru / Safebooru / Yande.re）。"""
    cfg = cfg or load_config()
    site_key = str(site or "danbooru").strip().lower()
    if site_key not in ("danbooru", "safebooru", "yandere"):
        site_key = "danbooru"

    sess = _build_session(cfg)
    sess.headers["User-Agent"] = "StoryboardStudio/1.0 (local-personal-tool)"
    sess.headers["Accept"] = "application/json"

    lim = min(50, max(10, int(limit or 25)))
    pg = max(1, int(page or 1))
    tag_parts = [t.strip() for t in str(tags or "").split() if t.strip()]

    # ---- Yande.re (Moebooru API, 高清插画且图床无 Cloudflare 拦截) ----
    if site_key == "yandere":
        y_tags = list(tag_parts)
        if rating == "g" and not any(t.startswith("rating:") for t in y_tags):
            y_tags.append("rating:safe")
        elif rating == "q" and not any(t.startswith("rating:") for t in y_tags):
            y_tags.append("rating:questionable")
        elif rating == "e" and not any(t.startswith("rating:") for t in y_tags):
            y_tags.append("rating:explicit")
        if order == "score" and not any(t.startswith("order:") for t in y_tags):
            y_tags.append("order:score")
        elif order == "random" and not any(t.startswith("order:") for t in y_tags):
            y_tags.append("order:random")
        q_tags = " ".join(y_tags)
        params: Dict[str, Any] = {"limit": lim, "page": pg}
        if q_tags:
            params["tags"] = q_tags
        resp = sess.get("https://yande.re/post.json", params=params, timeout=20)
        resp.raise_for_status()
        raw_posts = resp.json()
        if not isinstance(raw_posts, list):
            raise RuntimeError(f"Yande.re 返回异常: {str(raw_posts)[:200]}")
        rmap = {"s": "g", "q": "q", "e": "e"}
        posts = []
        for p in raw_posts:
            if not isinstance(p, dict) or not p.get("id"):
                continue
            r_norm = rmap.get(str(p.get("rating") or "s"), "g")
            if rating in ("g", "q", "e") and r_norm != rating:
                continue
            prev_u = str(p.get("preview_url") or "")
            samp_u = str(p.get("sample_url") or p.get("jpeg_url") or prev_u)
            orig_u = str(p.get("file_url") or samp_u or prev_u)
            if not prev_u:
                prev_u = samp_u or orig_u
            if not prev_u:
                continue
            posts.append(
                {
                    "id": int(p["id"]),
                    "site": "yandere",
                    "rating": r_norm,
                    "score": int(p.get("score") or 0),
                    "fav_count": 0,
                    "width": int(p.get("width") or 0),
                    "height": int(p.get("height") or 0),
                    "ext": str(p.get("file_ext") or "jpg").lower(),
                    "preview_url": prev_u,
                    "fallback_url": samp_u if samp_u != prev_u else orig_u,
                    "large_url": samp_u or prev_u,
                    "file_url": orig_u,
                    "artist": str(p.get("author") or ""),
                    "character": "",
                    "copyright": "",
                    "general": str(p.get("tags") or ""),
                    "post_url": f"https://yande.re/post/show/{p['id']}",
                }
            )
        if order in ("score", "favcount"):
            posts.sort(key=lambda x: x["score"], reverse=True)
        return {"posts": posts, "page": pg, "tags": q_tags, "site": site_key}

    # ---- Danbooru / Safebooru ----
    base_url = "https://safebooru.donmai.us" if site_key == "safebooru" else "https://danbooru.donmai.us"
    if rating in ("g", "s", "q", "e") and not any(t.startswith("rating:") for t in tag_parts):
        tag_parts.append(f"rating:{rating}")
    if order == "score" and not any(t.startswith("order:") for t in tag_parts):
        tag_parts.append("order:score")
    elif order == "favcount" and not any(t.startswith("order:") for t in tag_parts):
        tag_parts.append("order:favcount")
    elif order == "random" and not any(t.startswith("order:") for t in tag_parts):
        tag_parts.append("order:random")

    q_tags = " ".join(tag_parts)
    params = {"limit": lim, "page": pg}
    if q_tags:
        params["tags"] = q_tags

    resp = sess.get(f"{base_url}/posts.json", params=params, timeout=20)
    if resp.status_code == 422:
        fallback_tags = " ".join([t for t in str(tags or "").split() if t.strip()][:2])
        resp = sess.get(
            f"{base_url}/posts.json",
            params={"limit": lim, "page": pg, "tags": fallback_tags},
            timeout=20,
        )
    resp.raise_for_status()
    raw_posts = resp.json()
    if not isinstance(raw_posts, list):
        raise RuntimeError(f"Danbooru 返回异常: {str(raw_posts)[:200]}")

    posts = []
    for p in raw_posts:
        if not isinstance(p, dict) or not p.get("id"):
            continue
        ext = str(p.get("file_ext") or "").lower()
        if ext in ("mp4", "webm", "zip"):
            continue
        if rating in ("g", "s", "q", "e") and str(p.get("rating") or "") != rating:
            continue

        variants = (p.get("media_asset") or {}).get("variants") or []
        vmap = {str(v.get("type")): str(v.get("url")) for v in variants if isinstance(v, dict) and v.get("url")}
        thumb_url = vmap.get("360x360") or str(p.get("preview_file_url") or "") or vmap.get("180x180") or vmap.get("720x720") or ""
        sample_url = vmap.get("720x720") or vmap.get("sample") or str(p.get("large_file_url") or thumb_url)
        orig = str(p.get("file_url") or sample_url or thumb_url)
        fb_candidates = [
            str(p.get("preview_file_url") or ""),
            vmap.get("180x180") or "",
            vmap.get("720x720") or "",
            sample_url,
        ]
        fallback_url = next((c for c in fb_candidates if c and c != thumb_url), "")
        if not thumb_url:
            thumb_url = sample_url or orig
        if not thumb_url:
            continue

        posts.append(
            {
                "id": int(p["id"]),
                "site": site_key,
                "rating": str(p.get("rating") or "g"),
                "score": int(p.get("score") or 0),
                "fav_count": int(p.get("fav_count") or 0),
                "width": int(p.get("image_width") or 0),
                "height": int(p.get("image_height") or 0),
                "ext": ext,
                "preview_url": thumb_url,
                "fallback_url": fallback_url,
                "large_url": sample_url or thumb_url,
                "file_url": orig,
                "artist": str(p.get("tag_string_artist") or ""),
                "character": str(p.get("tag_string_character") or ""),
                "copyright": str(p.get("tag_string_copyright") or ""),
                "general": str(p.get("tag_string_general") or ""),
                "post_url": f"{base_url}/posts/{p['id']}",
            }
        )

    if order == "score":
        posts.sort(key=lambda x: x["score"], reverse=True)
    elif order == "favcount":
        posts.sort(key=lambda x: x["fav_count"], reverse=True)

    return {"posts": posts, "page": pg, "tags": q_tags, "site": site_key}


_DB_LOCK = threading.Lock()
_DB_IMG_SESS: Optional[requests.Session] = None
_DB_IMG_PROXY: str = ""
_PREFERRED_BOORU_STRATEGY: str = ""
_DB_IMG_ERRORS: List[Dict[str, Any]] = []
_DB_IMG_LAST_OK: Dict[str, Any] = {}


def _record_booru_err(url: str, err_msg: str) -> None:
    with _DB_LOCK:
        _DB_IMG_ERRORS.append(
            {
                "ts": time.strftime("%H:%M:%S"),
                "url": url[:140],
                "error": err_msg[:260],
            }
        )
        if len(_DB_IMG_ERRORS) > 15:
            del _DB_IMG_ERRORS[:-15]


def _get_pooled_booru_session(proxy: str) -> requests.Session:
    global _DB_IMG_SESS, _DB_IMG_PROXY
    with _DB_LOCK:
        if _DB_IMG_SESS is None or _DB_IMG_PROXY != proxy:
            s = requests.Session()
            adapter = HTTPAdapter(pool_connections=32, pool_maxsize=32, max_retries=1)
            s.mount("https://", adapter)
            s.mount("http://", adapter)
            if proxy:
                s.proxies = {"http": proxy, "https": proxy}
            _DB_IMG_SESS = s
            _DB_IMG_PROXY = proxy
        return _DB_IMG_SESS


def _try_fetch_booru_once(url: str, strategy: str, effective_proxy: str) -> Tuple[bytes, str]:
    host = (urlparse(url).hostname or "").lower()
    ref = _booru_referer_for_host(host)
    accept = "image/avif,image/webp,image/apng,image/*,*/*;q=0.8"

    if strategy == "requests_api_ua_ref":
        s = _get_pooled_booru_session(effective_proxy)
        r = s.get(
            url,
            headers={
                "User-Agent": "StoryboardStudio/1.0 (local-personal-tool)",
                "Referer": ref,
                "Accept": accept,
            },
            timeout=20,
        )
        r.raise_for_status()
        ctype = (r.headers.get("Content-Type") or "image/jpeg").split(";")[0].strip()
        if not ctype.startswith("image/") or len(r.content) < 120:
            raise RuntimeError(f"非图片响应 ({r.status_code}, {ctype}, {len(r.content)}B)")
        return r.content, ctype

    if strategy == "curl_schannel_h2":
        curl_bin = shutil.which("curl.exe") or shutil.which("curl")
        if not curl_bin:
            raise RuntimeError("系统未找到 curl.exe")
        cmd = [
            curl_bin,
            "-sSL",
            "--http2",
            "--max-time",
            "20",
            "-A",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
            "-H",
            f"Referer: {ref}",
            "-H",
            f"Accept: {accept}",
            "-w",
            "\n__CURL_META__%{http_code}|%{content_type}",
        ]
        if effective_proxy:
            cmd.extend(["-x", effective_proxy])
        cmd.append(url)
        proc = subprocess.run(cmd, capture_output=True, timeout=24)
        if proc.returncode != 0:
            err_txt = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"curl exit={proc.returncode}: {err_txt[:160]}")
        raw = proc.stdout or b""
        marker = b"\n__CURL_META__"
        idx = raw.rfind(marker)
        if idx < 0:
            raise RuntimeError("curl 输出缺少状态尾标")
        body = raw[:idx]
        meta = raw[idx + len(marker) :].decode("utf-8", errors="replace").strip()
        code_s, _, ctype_raw = meta.partition("|")
        code = int(code_s) if code_s.isdigit() else 0
        ctype = (ctype_raw or "image/jpeg").split(";")[0].strip()
        if code >= 400 or code == 0:
            raise RuntimeError(f"HTTP {code} ({ctype})")
        if not ctype.startswith("image/") or len(body) < 120:
            raise RuntimeError(f"非图片内容 ({code}, {ctype}, {len(body)}B)")
        return body, ctype

    if strategy == "requests_api_ua_noref":
        s = _get_pooled_booru_session(effective_proxy)
        r = s.get(
            url,
            headers={
                "User-Agent": "StoryboardStudio/1.0 (local-personal-tool)",
                "Accept": accept,
            },
            timeout=20,
        )
        r.raise_for_status()
        ctype = (r.headers.get("Content-Type") or "image/jpeg").split(";")[0].strip()
        if not ctype.startswith("image/") or len(r.content) < 120:
            raise RuntimeError(f"非图片响应 ({r.status_code}, {ctype}, {len(r.content)}B)")
        return r.content, ctype

    if strategy == "httpx_client":
        import httpx  # already installed in D:\conda

        kwargs: Dict[str, Any] = {"follow_redirects": True, "timeout": 20.0}
        if effective_proxy:
            kwargs["proxy"] = effective_proxy
        with httpx.Client(**kwargs) as cli:
            r = cli.get(
                url,
                headers={
                    "User-Agent": "StoryboardStudio/1.0 (local-personal-tool)",
                    "Referer": ref,
                    "Accept": accept,
                },
            )
            r.raise_for_status()
            ctype = (r.headers.get("content-type") or "image/jpeg").split(";")[0].strip()
            if not ctype.startswith("image/") or len(r.content) < 120:
                raise RuntimeError(f"非图片响应 ({r.status_code}, {ctype}, {len(r.content)}B)")
            return r.content, ctype

    raise ValueError(f"未知抓取策略: {strategy}")


def fetch_danbooru_image_bytes(
    url: str,
    cfg: Optional[Dict[str, Any]] = None,
    fallback_url: str = "",
) -> Tuple[bytes, str]:
    """多策略自愈 + 本地磁盘缓存 Booru 图片代理（参考 Aaalice BooruGalleryNode 后端代理设计）。"""
    global _PREFERRED_BOORU_STRATEGY, _DB_IMG_LAST_OK
    urls_to_try = [str(url or "").strip()]
    fb = str(fallback_url or "").strip()
    if fb and fb != urls_to_try[0]:
        urls_to_try.append(fb)

    valid_urls: List[str] = []
    for u in urls_to_try:
        if not u:
            continue
        parsed = urlparse(u)
        host = (parsed.hostname or "").lower()
        if parsed.scheme in ("http", "https") and _is_allowed_booru_host(host):
            valid_urls.append(u)
    if not valid_urls:
        raise ValueError(f"仅允许代理 Danbooru / Safebooru / Yande.re 域下图片: {url}")

    db_cache_dir = CACHE_DIR.parent / "danbooru"
    db_cache_dir.mkdir(parents=True, exist_ok=True)
    ctype_map = {".png": "image/png", ".webp": "image/webp", ".gif": "image/gif", ".avif": "image/avif"}

    # 1) 磁盘缓存命中直接秒返回
    for u in valid_urls:
        key = hashlib.sha1(u.encode("utf-8")).hexdigest()
        ext = Path(urlparse(u).path).suffix.lower()
        if ext not in (".jpg", ".jpeg", ".png", ".webp", ".gif", ".avif"):
            ext = ".jpg"
        cf = db_cache_dir / f"{key}{ext}"
        if cf.exists() and cf.stat().st_size > 200:
            return cf.read_bytes(), ctype_map.get(ext, "image/jpeg")

    _, _, eff_proxy = _resolve_proxy(cfg)
    base_strategies = [
        "requests_api_ua_ref",
        "curl_schannel_h2",
        "requests_api_ua_noref",
        "httpx_client",
    ]
    if _PREFERRED_BOORU_STRATEGY in base_strategies:
        strategies = [_PREFERRED_BOORU_STRATEGY] + [s for s in base_strategies if s != _PREFERRED_BOORU_STRATEGY]
    else:
        strategies = base_strategies

    errs: List[str] = []
    for u in valid_urls:
        key = hashlib.sha1(u.encode("utf-8")).hexdigest()
        ext = Path(urlparse(u).path).suffix.lower()
        if ext not in (".jpg", ".jpeg", ".png", ".webp", ".gif", ".avif"):
            ext = ".jpg"
        cache_file = db_cache_dir / f"{key}{ext}"

        for strat in strategies:
            t0 = time.time()
            try:
                data, ctype = _try_fetch_booru_once(u, strat, eff_proxy)
                ms = int((time.time() - t0) * 1000)
                _PREFERRED_BOORU_STRATEGY = strat
                with _DB_LOCK:
                    _DB_IMG_LAST_OK = {"strategy": strat, "bytes": len(data), "ms": ms, "ctype": ctype, "url": u[:140]}
                try:
                    cache_file.write_bytes(data)
                except Exception:
                    pass
                return data, ctype
            except Exception as exc:
                errs.append(f"{strat}: {exc}")

    summary = " | ".join(errs[:4])
    _record_booru_err(valid_urls[0], summary)
    raise RuntimeError(f"Booru 图片抓取失败: {summary}")


def save_booru_post_to_a_ref(post: Dict[str, Any], db: StudioDB, cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """将在线画廊中的任意 Booru 帖子（Danbooru / Safebooru / Yande.re）通过多策略代理下载原图并收入 A 素材杂图库。"""
    site = str(post.get("site") or "danbooru").lower()
    post_id = str(post.get("id") or "").strip()
    if not post_id:
        raise ValueError("缺少帖子 ID")
    img_url = str(post.get("file_url") or post.get("large_url") or post.get("preview_url") or "").strip()
    fb_url = str(post.get("large_url") or post.get("preview_url") or "").strip()
    if not img_url:
        raise RuntimeError(f"{site} #{post_id} 无可用图片链接")

    ext = Path(urlparse(img_url).path).suffix.lower()
    if ext not in IMAGE_EXTS:
        ext = f".{str(post.get('ext') or 'jpg').lower()}"
    if ext not in IMAGE_EXTS:
        ext = ".jpg"

    out_dir = MEDIA_DIR / ("yandere" if site == "yandere" else "danbooru")
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"{site}_{post_id}{ext}"
    if not dest.exists() or dest.stat().st_size == 0:
        data, _ = fetch_danbooru_image_bytes(img_url, cfg=cfg, fallback_url=fb_url)
        dest.write_bytes(data)

    chars = str(post.get("character") or "").strip()
    cpr = str(post.get("copyright") or "").strip()
    gen = str(post.get("general") or "").strip()
    artist = str(post.get("artist") or "").strip()
    tags_raw = " ".join([t for t in (chars, cpr, gen) if t])
    tags_clean = ", ".join([x.strip() for x in tags_raw.split() if x.strip()][:40])
    title = f"{site.title()} #{post_id}" + (f" · {chars}" if chars else "")

    return db.upsert_a_ref(
        source_type="danbooru" if site in ("danbooru", "safebooru") else site,
        file_path=str(dest),
        filename=dest.name,
        source_ref=f"{site}:{post_id}",
        title=title[:80],
        author=artist,
        tags=tags_clean,
    )


def diagnose_danbooru_gallery(test_url: str = "", cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """诊断 Danbooru/Booru 图床连通性与各策略结果，杜绝黑框无报错。"""
    cfg_proxy, sys_proxy, eff_proxy = _resolve_proxy(cfg)
    db_cache_dir = CACHE_DIR.parent / "danbooru"
    cache_files = len(list(db_cache_dir.glob("*"))) if db_cache_dir.exists() else 0

    probe_url = str(test_url or "").strip()
    probe_results: List[Dict[str, Any]] = []
    if not probe_url:
        try:
            g = search_danbooru_gallery(limit=10, page=1, cfg=cfg)
            if g.get("posts"):
                probe_url = g["posts"][0]["preview_url"]
        except Exception as exc:
            probe_results.append({"strategy": "search_posts_json", "ok": False, "detail": str(exc)[:220]})

    if probe_url:
        for strat in ("requests_api_ua_ref", "curl_schannel_h2", "requests_api_ua_noref", "httpx_client"):
            t0 = time.time()
            try:
                data, ctype = _try_fetch_booru_once(probe_url, strat, eff_proxy)
                probe_results.append(
                    {
                        "strategy": strat,
                        "ok": True,
                        "ms": int((time.time() - t0) * 1000),
                        "detail": f"{len(data)}B ({ctype})",
                    }
                )
            except Exception as exc:
                probe_results.append(
                    {
                        "strategy": strat,
                        "ok": False,
                        "ms": int((time.time() - t0) * 1000),
                        "detail": str(exc)[:220],
                    }
                )

    with _DB_LOCK:
        recent_errs = list(_DB_IMG_ERRORS)
        last_ok = dict(_DB_IMG_LAST_OK)

    return {
        "config_proxy": cfg_proxy,
        "system_proxy": sys_proxy,
        "effective_proxy": eff_proxy,
        "curl_exe": shutil.which("curl.exe") or shutil.which("curl") or "",
        "cache_files": cache_files,
        "preferred_strategy": _PREFERRED_BOORU_STRATEGY,
        "last_ok": last_ok,
        "recent_errors": recent_errs,
        "probe_url": probe_url,
        "probe_results": probe_results,
    }


def smart_import_a_ref(raw_input: str, db: StudioDB, cfg: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """自动识别 Danbooru 链接/ID、X 推文链接、Pixiv 链接、本地图片文件或本地文件夹，全部导入 A 素材杂图库。"""
    s = raw_input.strip().strip('"')
    if not s:
        raise ValueError("请输入 Danbooru 链接/ID、X 链接、Pixiv 链接或本地图片/目录路径")
    if DANBOORU_POST_RE.search(s):
        return import_danbooru_to_a_refs(s, db, cfg)
    if X_URL_RE.search(s):
        return import_x_to_a_refs(s, db, cfg)
    if PIXIV_ID_RE.search(s) or PXIMG_RE.match(s):
        src = import_pixiv(s, db, cfg)
        out = []
        for idx, p in enumerate(src.get("image_paths") or []):
            out.append(
                db.upsert_a_ref(
                    source_type="pixiv",
                    file_path=p,
                    source_ref=f"{src['source_ref']}:{idx}",
                    title=f"{src['title']} (P{idx+1})",
                    author=src.get("author") or "",
                    tags=", ".join(src.get("tags") or []),
                )
            )
        return out
    if os.path.isfile(s) and Path(s).suffix.lower() in IMAGE_EXTS:
        return [db.upsert_a_ref(source_type="local", file_path=s, title=Path(s).stem)]
    if os.path.isdir(s):
        p = Path(s)
        files = sorted([f for f in p.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS], key=lambda x: natural_sort_key(str(x)))
        if not files:
            raise RuntimeError(f"目录内未发现图片: {s}")
        return [db.upsert_a_ref(source_type="local", file_path=str(f), title=f"{p.name}/{f.stem}") for f in files[:120]]
    if s.isdigit() and 4 <= len(s) <= 10:
        return import_danbooru_to_a_refs(s, db, cfg)
    raise ValueError(f"无法识别为 Danbooru / X / Pixiv 链接或本地图片/目录: {s}")


def smart_import(raw_input: str, db: StudioDB, recursive: bool = False, custom_title: str = "") -> Dict[str, Any]:
    """自动识别输入是 Pixiv 链接/ID、X 链接还是本地目录，一键路由导入。"""
    s = raw_input.strip().strip('"')
    if not s:
        raise ValueError("请输入 Pixiv 链接、X 推文链接或本地文件夹路径")
    if X_URL_RE.search(s):
        return import_x_tweet(s, db)
    if PIXIV_ID_RE.search(s) or PXIMG_RE.match(s) or (s.isdigit() and 5 <= len(s) <= 12):
        return import_pixiv(s, db)
    if os.path.isdir(s):
        return import_local_folder(s, db, recursive=recursive, custom_title=custom_title)
    raise ValueError(f"无法识别为 Pixiv / X 链接或存在的本地目录: {s}")

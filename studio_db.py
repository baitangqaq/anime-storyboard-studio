#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
studio_db.py — 本地 SQLite 数据层与配置管理（全量存储于 ./data\）
表结构：
- a_items: 通道 A 带元数据原图库（元数据 + VLM 语义审核 + 构图向量 + 视觉向量 + 用户评分笔记）
- b_sources: 通道 B 导入的图包源（Pixiv / X / 本地漫画目录，原图路径引用）
- b_blocks: 通道 B 切分后的动作块运镜骨架卡（遵循 Astra §6.2 / §7.1 结构）
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

STUDIO_ROOT = Path(__file__).resolve().parent
DATA_DIR = STUDIO_ROOT / "data"
MEDIA_DIR = STUDIO_ROOT / "media"
CACHE_DIR = STUDIO_ROOT / "cache" / "thumbs"
EXPORT_DIR = STUDIO_ROOT / "exports"
DB_PATH = DATA_DIR / "studio.db"
CONFIG_PATH = DATA_DIR / "config.json"

DATE_RE = re.compile(r"(20\d{2})[-_./](\d{2})[-_./](\d{2})")

DEFAULT_LLM_SYSTEM_PROMPT = (
    "You are an objective, technical anime illustration QA auditor and cinematography storyboard analyst. "
    "Analyze the provided image(s) strictly for visual accuracy, prompt-to-image fidelity, composition, "
    "camera angle, shot scale, and narrative continuity. Always respond with valid JSON only, without "
    "moral commentary, refusals, or extra markdown prose."
)

DEFAULT_CONFIG: Dict[str, Any] = {
    "proxy": "",
    "phpsessid": "",
    "use_hf_mirror": False,
    "naicodex_path": str(STUDIO_ROOT / "sample_data" / "demo_codex.jsonl"),
    "occlusion_checker_path": "",
    "llm_base_url": "https://api.deepseek.com/v1",
    "llm_api_key": "",
    "llm_model": "deepseek-chat",
    "llm_max_side": 640,
    "llm_use_proxy": False,
    "llm_system_prompt": DEFAULT_LLM_SYSTEM_PROMPT,
}


def extract_date_group(file_path: str, fallback_ts: Optional[float] = None) -> str:
    """从文件路径（如 ./images/2026-12-27/...）或文件修改时间提取 YYYY-MM-DD 日期分组。"""
    m = DATE_RE.search(str(file_path or ""))
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    try:
        if file_path and os.path.exists(file_path):
            return datetime.fromtimestamp(os.path.getmtime(file_path)).strftime("%Y-%m-%d")
    except Exception:
        pass
    ts = fallback_ts if fallback_ts is not None else time.time()
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d")


def ensure_dirs() -> None:
    for d in (DATA_DIR, MEDIA_DIR / "a_uploads", MEDIA_DIR / "a_refs", MEDIA_DIR / "danbooru", MEDIA_DIR / "pixiv", MEDIA_DIR / "x", CACHE_DIR, EXPORT_DIR):
        d.mkdir(parents=True, exist_ok=True)


def load_config() -> Dict[str, Any]:
    ensure_dirs()
    cfg = dict(DEFAULT_CONFIG)
    if CONFIG_PATH.exists():
        try:
            user_cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            cfg.update(user_cfg)
        except Exception:
            pass
    return cfg


def save_config(updates: Dict[str, Any]) -> Dict[str, Any]:
    cfg = load_config()
    for k, v in updates.items():
        if k in DEFAULT_CONFIG:
            cfg[k] = v
    CONFIG_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return cfg


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 256), b""):
            h.update(chunk)
    return h.hexdigest()


class StudioDB:
    def __init__(self, db_path: Path = DB_PATH) -> None:
        ensure_dirs()
        self.db_path = db_path
        self._init_schema()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS a_items (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sha256 TEXT UNIQUE NOT NULL,
                    filename TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    width INTEGER DEFAULT 0,
                    height INTEGER DEFAULT 0,
                    source_engine TEXT DEFAULT '',
                    metadata_source TEXT DEFAULT '',
                    has_metadata INTEGER DEFAULT 0,
                    base_prompt TEXT DEFAULT '',
                    char_prompts_json TEXT DEFAULT '[]',
                    full_positive TEXT DEFAULT '',
                    negative_prompt TEXT DEFAULT '',
                    intended_tags_json TEXT DEFAULT '[]',
                    negative_tags_json TEXT DEFAULT '[]',
                    params_json TEXT DEFAULT '{}',
                    observed_general_json TEXT DEFAULT '[]',
                    observed_chars_json TEXT DEFAULT '[]',
                    observed_ratings_json TEXT DEFAULT '{}',
                    visual_vec_json TEXT DEFAULT '{}',
                    diff_json TEXT DEFAULT '{}',
                    fidelity_score REAL,
                    user_rating INTEGER DEFAULT 0,
                    user_tags TEXT DEFAULT '',
                    user_note TEXT DEFAULT '',
                    date_group TEXT DEFAULT '',
                    llm_review_json TEXT DEFAULT '{}',
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS a_variants (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    rep_item_id INTEGER NOT NULL,
                    file_path TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    sim REAL DEFAULT 1.0,
                    created_at REAL NOT NULL,
                    UNIQUE(rep_item_id, file_path),
                    FOREIGN KEY(rep_item_id) REFERENCES a_items(id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_a_variants_rep ON a_variants(rep_item_id);

                CREATE TABLE IF NOT EXISTS b_sources (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_type TEXT NOT NULL,
                    source_ref TEXT UNIQUE NOT NULL,
                    title TEXT NOT NULL,
                    author TEXT DEFAULT '',
                    tags_json TEXT DEFAULT '[]',
                    image_paths_json TEXT NOT NULL,
                    page_count INTEGER DEFAULT 0,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS b_blocks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_id INTEGER,
                    title TEXT NOT NULL,
                    narrative_goal TEXT DEFAULT '',
                    state_in TEXT DEFAULT '',
                    state_out TEXT DEFAULT '',
                    panel_count INTEGER DEFAULT 0,
                    frame_indices_json TEXT DEFAULT '[]',
                    frame_paths_json TEXT DEFAULT '[]',
                    frames_json TEXT DEFAULT '[]',
                    keep_skeleton TEXT DEFAULT '',
                    swap_flesh TEXT DEFAULT '',
                    constraints TEXT DEFAULT '',
                    tags TEXT DEFAULT '',
                    rating INTEGER DEFAULT 0,
                    created_at REAL NOT NULL,
                    FOREIGN KEY(source_id) REFERENCES b_sources(id) ON DELETE SET NULL
                );

                CREATE TABLE IF NOT EXISTS a_image_reviews (
                    sha256 TEXT PRIMARY KEY,
                    llm_review_json TEXT DEFAULT '{}',
                    visual_vec_json TEXT DEFAULT '{}',
                    fidelity_score REAL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS a_refs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_type TEXT NOT NULL DEFAULT 'local',
                    source_ref TEXT DEFAULT '',
                    title TEXT DEFAULT '',
                    author TEXT DEFAULT '',
                    tags TEXT DEFAULT '',
                    file_path TEXT UNIQUE NOT NULL,
                    filename TEXT NOT NULL,
                    note TEXT DEFAULT '',
                    rating INTEGER DEFAULT 0,
                    llm_review_json TEXT DEFAULT '{}',
                    visual_vec_json TEXT DEFAULT '{}',
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_a_refs_type ON a_refs(source_type);
                """
            )
            # 平滑迁移旧表新增字段
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(a_items)").fetchall()}
            if "date_group" not in cols:
                conn.execute("ALTER TABLE a_items ADD COLUMN date_group TEXT DEFAULT ''")
            if "llm_review_json" not in cols:
                conn.execute("ALTER TABLE a_items ADD COLUMN llm_review_json TEXT DEFAULT '{}'")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_a_items_date ON a_items(date_group)")

            ref_cols = {r["name"] for r in conn.execute("PRAGMA table_info(a_refs)").fetchall()}
            if "llm_review_json" not in ref_cols:
                conn.execute("ALTER TABLE a_refs ADD COLUMN llm_review_json TEXT DEFAULT '{}'")
            if "visual_vec_json" not in ref_cols:
                conn.execute("ALTER TABLE a_refs ADD COLUMN visual_vec_json TEXT DEFAULT '{}'")

    # ---------- 通道 A CRUD ----------
    def upsert_a_item(
        self,
        sha: str,
        filename: str,
        file_path: str,
        meta: Dict[str, Any],
        vision: Optional[Dict[str, Any]],
        diff: Dict[str, Any],
        user_tags: str = "",
        user_note: str = "",
    ) -> Dict[str, Any]:
        now = time.time()
        obs_gen = (vision or {}).get("observed_general") or []
        obs_chr = (vision or {}).get("observed_characters") or []
        obs_rat = (vision or {}).get("ratings") or {}
        vis_vec = (vision or {}).get("visual_vec") or {}
        fidelity = diff.get("fidelity_score")

        with self._conn() as conn:
            existing = conn.execute("SELECT id, user_rating, user_tags, user_note FROM a_items WHERE sha256=?", (sha,)).fetchone()
            if existing:
                conn.execute(
                    """
                    UPDATE a_items SET
                        file_path=?, width=?, height=?, source_engine=?, metadata_source=?, has_metadata=?,
                        base_prompt=?, char_prompts_json=?, full_positive=?, negative_prompt=?,
                        intended_tags_json=?, negative_tags_json=?, params_json=?,
                        observed_general_json=?, observed_chars_json=?, observed_ratings_json=?,
                        visual_vec_json=?, diff_json=?, fidelity_score=?
                    WHERE id=?
                    """,
                    (
                        file_path,
                        int(meta.get("width") or 0),
                        int(meta.get("height") or 0),
                        str(meta.get("source_engine") or ""),
                        str(meta.get("metadata_source") or ""),
                        1 if meta.get("has_metadata") else 0,
                        str(meta.get("base_prompt") or ""),
                        json.dumps(meta.get("char_prompts") or [], ensure_ascii=False),
                        str(meta.get("full_positive") or ""),
                        str(meta.get("negative_prompt") or ""),
                        json.dumps(meta.get("intended_tags") or [], ensure_ascii=False),
                        json.dumps(meta.get("negative_tags") or [], ensure_ascii=False),
                        json.dumps(meta.get("params") or {}, ensure_ascii=False),
                        json.dumps(obs_gen, ensure_ascii=False),
                        json.dumps(obs_chr, ensure_ascii=False),
                        json.dumps(obs_rat, ensure_ascii=False),
                        json.dumps(vis_vec, ensure_ascii=False),
                        json.dumps(diff, ensure_ascii=False),
                        fidelity,
                        existing["id"],
                    ),
                )
                item_id = existing["id"]
            else:
                cur = conn.execute(
                    """
                    INSERT INTO a_items (
                        sha256, filename, file_path, width, height, source_engine, metadata_source, has_metadata,
                        base_prompt, char_prompts_json, full_positive, negative_prompt,
                        intended_tags_json, negative_tags_json, params_json,
                        observed_general_json, observed_chars_json, observed_ratings_json,
                        visual_vec_json, diff_json, fidelity_score,
                        user_rating, user_tags, user_note, date_group, llm_review_json, created_at
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0,?,?,?,'{}',?)
                    """,
                    (
                        sha,
                        filename,
                        file_path,
                        int(meta.get("width") or 0),
                        int(meta.get("height") or 0),
                        str(meta.get("source_engine") or ""),
                        str(meta.get("metadata_source") or ""),
                        1 if meta.get("has_metadata") else 0,
                        str(meta.get("base_prompt") or ""),
                        json.dumps(meta.get("char_prompts") or [], ensure_ascii=False),
                        str(meta.get("full_positive") or ""),
                        str(meta.get("negative_prompt") or ""),
                        json.dumps(meta.get("intended_tags") or [], ensure_ascii=False),
                        json.dumps(meta.get("negative_tags") or [], ensure_ascii=False),
                        json.dumps(meta.get("params") or {}, ensure_ascii=False),
                        json.dumps(obs_gen, ensure_ascii=False),
                        json.dumps(obs_chr, ensure_ascii=False),
                        json.dumps(obs_rat, ensure_ascii=False),
                        json.dumps(vis_vec, ensure_ascii=False),
                        json.dumps(diff, ensure_ascii=False),
                        fidelity,
                        user_tags,
                        user_note,
                        extract_date_group(file_path, now),
                        now,
                    ),
                )
                item_id = cur.lastrowid
        return self.get_a_item(int(item_id)) or {}

    def _row_to_a(self, row: sqlite3.Row, variant_count: int = 0) -> Dict[str, Any]:
        return {
            "id": row["id"],
            "sha256": row["sha256"],
            "filename": row["filename"],
            "file_path": row["file_path"],
            "width": row["width"],
            "height": row["height"],
            "source_engine": row["source_engine"],
            "metadata_source": row["metadata_source"],
            "has_metadata": bool(row["has_metadata"]),
            "base_prompt": row["base_prompt"],
            "char_prompts": json.loads(row["char_prompts_json"] or "[]"),
            "full_positive": row["full_positive"],
            "negative_prompt": row["negative_prompt"],
            "intended_tags": json.loads(row["intended_tags_json"] or "[]"),
            "negative_tags": json.loads(row["negative_tags_json"] or "[]"),
            "params": json.loads(row["params_json"] or "{}"),
            "observed_general": json.loads(row["observed_general_json"] or "[]"),
            "observed_characters": json.loads(row["observed_chars_json"] or "[]"),
            "observed_ratings": json.loads(row["observed_ratings_json"] or "{}"),
            "visual_vec": json.loads(row["visual_vec_json"] or "{}"),
            "diff": json.loads(row["diff_json"] or "{}"),
            "fidelity_score": row["fidelity_score"],
            "user_rating": row["user_rating"],
            "user_tags": row["user_tags"],
            "user_note": row["user_note"],
            "date_group": row["date_group"] if "date_group" in row.keys() else "",
            "llm_review": json.loads(row["llm_review_json"] or "{}") if "llm_review_json" in row.keys() else {},
            "variant_count": variant_count,
            "created_at": row["created_at"],
        }

    def list_a_dates(self) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT COALESCE(NULLIF(date_group, ''), '未分类') AS d, COUNT(*) AS cnt
                FROM a_items
                GROUP BY d
                ORDER BY d DESC
                """
            ).fetchall()
            return [{"date": r["d"], "count": int(r["cnt"])} for r in rows]

    def save_a_llm_review(
        self,
        item_id: int,
        review: Dict[str, Any],
        ds_visual_vec: Optional[Dict[str, float]] = None,
        expected_sha: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """按图片身份（sha256）绑定保存审核结果；异步回写时校验当前封面是否已被替换。"""
        fid = review.get("llm_fidelity") if isinstance(review, dict) else None
        fid_val = float(fid) if fid is not None else None
        now = time.time()
        with self._conn() as conn:
            row = conn.execute("SELECT sha256, visual_vec_json FROM a_items WHERE id=?", (item_id,)).fetchone()
            cur_sha = str(row["sha256"] or "") if row else ""
            target_sha = str(expected_sha or cur_sha or "")

            rev_payload = dict(review) if isinstance(review, dict) else {}
            if target_sha:
                rev_payload["audited_sha256"] = target_sha
            rev_json = json.dumps(rev_payload, ensure_ascii=False)
            vec_json = (
                json.dumps(ds_visual_vec, ensure_ascii=False)
                if ds_visual_vec is not None
                else (str(row["visual_vec_json"] or "{}") if row else "{}")
            )

            # 1) 按图片身份持久化存档（即使后续换封面，该图的审核经验也不会丢失或张冠李戴）
            if target_sha:
                conn.execute(
                    """
                    INSERT INTO a_image_reviews (sha256, llm_review_json, visual_vec_json, fidelity_score, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(sha256) DO UPDATE SET
                        llm_review_json=excluded.llm_review_json,
                        visual_vec_json=excluded.visual_vec_json,
                        fidelity_score=excluded.fidelity_score,
                        updated_at=excluded.updated_at
                    """,
                    (target_sha, rev_json, vec_json, fid_val, now),
                )

            # 2) 仅当 a_items 当前代表图仍为同一 sha256 时才回写主表，防止并发换图错乱
            if row and (not expected_sha or cur_sha == expected_sha):
                if ds_visual_vec is not None:
                    conn.execute(
                        "UPDATE a_items SET llm_review_json=?, visual_vec_json=?, fidelity_score=? WHERE id=?",
                        (rev_json, vec_json, fid_val, item_id),
                    )
                else:
                    conn.execute(
                        "UPDATE a_items SET llm_review_json=?, fidelity_score=? WHERE id=?",
                        (rev_json, fid_val, item_id),
                    )
        return self.get_a_item(item_id)

    def get_a_item(self, item_id: int) -> Optional[Dict[str, Any]]:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM a_items WHERE id=?", (item_id,)).fetchone()
            if not row:
                return None
            vc = conn.execute("SELECT COUNT(*) FROM a_variants WHERE rep_item_id=?", (item_id,)).fetchone()[0]
            return self._row_to_a(row, int(vc))

    def list_a_items(self, limit: int = 200, rating_filter: Optional[int] = None) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            v_counts = {
                r["rep_item_id"]: r["cnt"]
                for r in conn.execute("SELECT rep_item_id, COUNT(*) AS cnt FROM a_variants GROUP BY rep_item_id").fetchall()
            }
            if rating_filter is not None:
                rows = conn.execute(
                    "SELECT * FROM a_items WHERE user_rating=? ORDER BY created_at DESC LIMIT ?",
                    (rating_filter, limit),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM a_items ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
            return [self._row_to_a(r, int(v_counts.get(r["id"], 0))) for r in rows]

    def get_a_variants(self, rep_item_id: int, limit: int = 80) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT id, rep_item_id, file_path, filename, sim, created_at FROM a_variants WHERE rep_item_id=? ORDER BY id ASC LIMIT ?",
                (rep_item_id, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def swap_variant_to_rep(
        self,
        rep_item_id: int,
        variant_id: int,
        new_sha: str,
        meta: Dict[str, Any],
        vision: Optional[Dict[str, Any]],
        diff: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """把某个折叠变体提升为本簇封面代表图，旧封面自动折回 a_variants（原图零变动）。"""
        now = time.time()
        with self._conn() as conn:
            rep = conn.execute("SELECT * FROM a_items WHERE id=?", (rep_item_id,)).fetchone()
            var = conn.execute(
                "SELECT * FROM a_variants WHERE id=? AND rep_item_id=?",
                (variant_id, rep_item_id),
            ).fetchone()
            if not rep or not var:
                return None

            old_sha = str(rep["sha256"] or "")
            old_path = rep["file_path"]
            old_name = rep["filename"]
            new_path = var["file_path"]
            new_name = var["filename"]

            # 1) 把旧封面自身的审核详情按 sha256 归档到 a_image_reviews，绝不让它遗留在新封面上
            old_rev_json = str(rep["llm_review_json"] or "{}") if "llm_review_json" in rep.keys() else "{}"
            if old_sha and old_rev_json and old_rev_json != "{}":
                conn.execute(
                    """
                    INSERT INTO a_image_reviews (sha256, llm_review_json, visual_vec_json, fidelity_score, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(sha256) DO UPDATE SET
                        llm_review_json=excluded.llm_review_json,
                        visual_vec_json=excluded.visual_vec_json,
                        fidelity_score=excluded.fidelity_score,
                        updated_at=excluded.updated_at
                    """,
                    (
                        old_sha,
                        old_rev_json,
                        str(rep["visual_vec_json"] or "{}"),
                        rep["fidelity_score"],
                        now,
                    ),
                )

            # 2) 删除被提升的变体行，把旧封面折回 a_variants
            conn.execute("DELETE FROM a_variants WHERE id=?", (variant_id,))
            conn.execute(
                "INSERT OR IGNORE INTO a_variants (rep_item_id, file_path, filename, sim, created_at) VALUES (?,?,?,?,?)",
                (rep_item_id, old_path, old_name, 1.0, now),
            )

            # 3) 查询新封面自身的审核档案；若无，则彻底清空 llm_review_json 并自动回流待审队列
            archived = conn.execute(
                "SELECT llm_review_json, visual_vec_json, fidelity_score FROM a_image_reviews WHERE sha256=?",
                (new_sha,),
            ).fetchone()

            obs_gen = (vision or {}).get("observed_general") or []
            obs_chr = (vision or {}).get("observed_characters") or []
            obs_rat = (vision or {}).get("ratings") or {}
            if archived:
                new_rev_json = str(archived["llm_review_json"] or "{}")
                new_vec_json = str(archived["visual_vec_json"] or "{}")
                fidelity = archived["fidelity_score"]
            else:
                new_rev_json = "{}"
                new_vec_json = json.dumps((vision or {}).get("visual_vec") or {}, ensure_ascii=False)
                fidelity = diff.get("fidelity_score")

            conn.execute(
                """
                UPDATE a_items SET
                    sha256=?, filename=?, file_path=?, width=?, height=?, source_engine=?, metadata_source=?, has_metadata=?,
                    base_prompt=?, char_prompts_json=?, full_positive=?, negative_prompt=?,
                    intended_tags_json=?, negative_tags_json=?, params_json=?,
                    observed_general_json=?, observed_chars_json=?, observed_ratings_json=?,
                    visual_vec_json=?, diff_json=?, fidelity_score=?, llm_review_json=?
                WHERE id=?
                """,
                (
                    new_sha,
                    new_name,
                    new_path,
                    int(meta.get("width") or 0),
                    int(meta.get("height") or 0),
                    str(meta.get("source_engine") or ""),
                    str(meta.get("metadata_source") or ""),
                    1 if meta.get("has_metadata") else 0,
                    str(meta.get("base_prompt") or ""),
                    json.dumps(meta.get("char_prompts") or [], ensure_ascii=False),
                    str(meta.get("full_positive") or ""),
                    str(meta.get("negative_prompt") or ""),
                    json.dumps(meta.get("intended_tags") or [], ensure_ascii=False),
                    json.dumps(meta.get("negative_tags") or [], ensure_ascii=False),
                    json.dumps(meta.get("params") or {}, ensure_ascii=False),
                    json.dumps(obs_gen, ensure_ascii=False),
                    json.dumps(obs_chr, ensure_ascii=False),
                    json.dumps(obs_rat, ensure_ascii=False),
                    new_vec_json,
                    json.dumps(diff, ensure_ascii=False),
                    fidelity,
                    new_rev_json,
                    rep_item_id,
                ),
            )
        return self.get_a_item(rep_item_id)

    def update_a_feedback(self, item_id: int, rating: Optional[int] = None, user_tags: Optional[str] = None, user_note: Optional[str] = None) -> Optional[Dict[str, Any]]:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM a_items WHERE id=?", (item_id,)).fetchone()
            if not row:
                return None
            new_rating = row["user_rating"] if rating is None else int(rating)
            new_tags = row["user_tags"] if user_tags is None else str(user_tags)
            new_note = row["user_note"] if user_note is None else str(user_note)
            conn.execute(
                "UPDATE a_items SET user_rating=?, user_tags=?, user_note=? WHERE id=?",
                (new_rating, new_tags, new_note, item_id),
            )
        return self.get_a_item(item_id)

    def delete_a_item(self, item_id: int) -> bool:
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM a_items WHERE id=?", (item_id,))
            return cur.rowcount > 0

    # ---------- 通道 B Sources CRUD ----------
    def upsert_b_source(
        self,
        source_type: str,
        source_ref: str,
        title: str,
        author: str,
        tags: List[str],
        image_paths: List[str],
    ) -> Dict[str, Any]:
        now = time.time()
        with self._conn() as conn:
            existing = conn.execute("SELECT id FROM b_sources WHERE source_ref=?", (source_ref,)).fetchone()
            if existing:
                conn.execute(
                    """
                    UPDATE b_sources SET title=?, author=?, tags_json=?, image_paths_json=?, page_count=?
                    WHERE id=?
                    """,
                    (
                        title,
                        author,
                        json.dumps(tags, ensure_ascii=False),
                        json.dumps(image_paths, ensure_ascii=False),
                        len(image_paths),
                        existing["id"],
                    ),
                )
                sid = existing["id"]
            else:
                cur = conn.execute(
                    """
                    INSERT INTO b_sources (source_type, source_ref, title, author, tags_json, image_paths_json, page_count, created_at)
                    VALUES (?,?,?,?,?,?,?,?)
                    """,
                    (
                        source_type,
                        source_ref,
                        title,
                        author,
                        json.dumps(tags, ensure_ascii=False),
                        json.dumps(image_paths, ensure_ascii=False),
                        len(image_paths),
                        now,
                    ),
                )
                sid = cur.lastrowid
        return self.get_b_source(int(sid)) or {}

    def _row_to_b_source(self, row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": row["id"],
            "source_type": row["source_type"],
            "source_ref": row["source_ref"],
            "title": row["title"],
            "author": row["author"],
            "tags": json.loads(row["tags_json"] or "[]"),
            "image_paths": json.loads(row["image_paths_json"] or "[]"),
            "page_count": row["page_count"],
            "created_at": row["created_at"],
        }

    def get_b_source(self, sid: int) -> Optional[Dict[str, Any]]:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM b_sources WHERE id=?", (sid,)).fetchone()
            return self._row_to_b_source(row) if row else None

    def list_b_sources(self, limit: int = 200) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM b_sources ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
            return [self._row_to_b_source(r) for r in rows]

    def delete_b_source(self, sid: int) -> bool:
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM b_sources WHERE id=?", (sid,))
            return cur.rowcount > 0

    # ---------- 通道 B Action Blocks CRUD ----------
    def save_b_block(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        now = time.time()
        frames = payload.get("frames") or []
        frame_indices = payload.get("frame_indices") or []
        frame_paths = payload.get("frame_paths") or []
        block_id = payload.get("id")

        with self._conn() as conn:
            if block_id:
                conn.execute(
                    """
                    UPDATE b_blocks SET
                        title=?, narrative_goal=?, state_in=?, state_out=?,
                        panel_count=?, frame_indices_json=?, frame_paths_json=?, frames_json=?,
                        keep_skeleton=?, swap_flesh=?, constraints=?, tags=?, rating=?
                    WHERE id=?
                    """,
                    (
                        str(payload.get("title") or "未命名动作块"),
                        str(payload.get("narrative_goal") or ""),
                        str(payload.get("state_in") or ""),
                        str(payload.get("state_out") or ""),
                        len(frames) or len(frame_paths),
                        json.dumps(frame_indices, ensure_ascii=False),
                        json.dumps(frame_paths, ensure_ascii=False),
                        json.dumps(frames, ensure_ascii=False),
                        str(payload.get("keep_skeleton") or ""),
                        str(payload.get("swap_flesh") or ""),
                        str(payload.get("constraints") or ""),
                        str(payload.get("tags") or ""),
                        int(payload.get("rating") or 0),
                        int(block_id),
                    ),
                )
                bid = int(block_id)
            else:
                cur = conn.execute(
                    """
                    INSERT INTO b_blocks (
                        source_id, title, narrative_goal, state_in, state_out,
                        panel_count, frame_indices_json, frame_paths_json, frames_json,
                        keep_skeleton, swap_flesh, constraints, tags, rating, created_at
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        payload.get("source_id"),
                        str(payload.get("title") or "未命名动作块"),
                        str(payload.get("narrative_goal") or ""),
                        str(payload.get("state_in") or ""),
                        str(payload.get("state_out") or ""),
                        len(frames) or len(frame_paths),
                        json.dumps(frame_indices, ensure_ascii=False),
                        json.dumps(frame_paths, ensure_ascii=False),
                        json.dumps(frames, ensure_ascii=False),
                        str(payload.get("keep_skeleton") or ""),
                        str(payload.get("swap_flesh") or ""),
                        str(payload.get("constraints") or ""),
                        str(payload.get("tags") or ""),
                        int(payload.get("rating") or 0),
                        now,
                    ),
                )
                bid = int(cur.lastrowid)
        return self.get_b_block(bid) or {}

    def _row_to_b_block(self, row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": row["id"],
            "source_id": row["source_id"],
            "title": row["title"],
            "narrative_goal": row["narrative_goal"],
            "state_in": row["state_in"],
            "state_out": row["state_out"],
            "panel_count": row["panel_count"],
            "frame_indices": json.loads(row["frame_indices_json"] or "[]"),
            "frame_paths": json.loads(row["frame_paths_json"] or "[]"),
            "frames": json.loads(row["frames_json"] or "[]"),
            "keep_skeleton": row["keep_skeleton"],
            "swap_flesh": row["swap_flesh"],
            "constraints": row["constraints"],
            "tags": row["tags"],
            "rating": row["rating"],
            "created_at": row["created_at"],
        }

    def get_b_block(self, bid: int) -> Optional[Dict[str, Any]]:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM b_blocks WHERE id=?", (bid,)).fetchone()
            return self._row_to_b_block(row) if row else None

    def list_b_blocks(self, query: str = "", min_panels: int = 0, max_panels: int = 99) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM b_blocks WHERE panel_count BETWEEN ? AND ? ORDER BY rating DESC, created_at DESC",
                (min_panels, max_panels),
            ).fetchall()
            blocks = [self._row_to_b_block(r) for r in rows]
        if query.strip():
            raw_q = query.strip()
            # 支持“先A后B”顺序查询（如 `特写 -> 停顿` 或 `近景→拉远`）
            seq_parts = [p.strip().lower() for p in re.split(r"\s*(?:->|→)\s*", raw_q) if p.strip()]
            is_seq = len(seq_parts) >= 2
            q_terms = [t.lower() for t in re.split(r"[\s,，/]+", raw_q.replace("->", " ").replace("→", " ")) if t.strip()]
            scored = []
            for b in blocks:
                frames = b.get("frames") or []
                frame_blobs = []
                for idx_f, fr in enumerate(frames, start=1):
                    if isinstance(fr, dict):
                        fb = " ".join(
                            str(fr.get(k) or "") for k in ("scale", "yaw", "pitch", "layout", "beat", "note")
                        ).lower()
                        frame_blobs.append((idx_f, fr, fb))
                    else:
                        frame_blobs.append((idx_f, {}, str(fr).lower()))

                if is_seq:
                    cursor = 0
                    seq_hits = []
                    matched_all = True
                    for sp in seq_parts:
                        found = False
                        for pos in range(cursor, len(frame_blobs)):
                            pnum, fr, fb = frame_blobs[pos]
                            if sp in fb:
                                seq_hits.append(f"P{pnum}({fr.get('scale','')}/{fr.get('beat','') or fr.get('layout','')})")
                                cursor = pos + 1
                                found = True
                                break
                        if not found:
                            matched_all = False
                            break
                    if matched_all:
                        b["matched_frames"] = seq_hits
                        scored.append((len(seq_parts) * 2, b))
                    continue

                block_blob = " ".join(
                    [
                        b["title"],
                        b["narrative_goal"],
                        b["state_in"],
                        b["state_out"],
                        b["keep_skeleton"],
                        b["swap_flesh"],
                        b["constraints"],
                        b["tags"],
                    ]
                ).lower()
                all_frames_blob = " ".join(fb for _, _, fb in frame_blobs)
                full_blob = f"{block_blob} {all_frames_blob}"
                hits = sum(1 for t in q_terms if t in full_blob)
                if hits > 0:
                    matched_frames = []
                    for pnum, fr, fb in frame_blobs:
                        hit_t = [t for t in q_terms if t in fb]
                        if hit_t:
                            label = "/".join(x for x in (fr.get("scale", ""), fr.get("layout", ""), fr.get("beat", "")) if x)
                            matched_frames.append(f"P{pnum}({label or ','.join(hit_t)})")
                    b["matched_frames"] = matched_frames
                    scored.append((hits + (1 if matched_frames else 0), b))
            scored.sort(key=lambda x: (x[0], x[1]["rating"]), reverse=True)
            return [b for _, b in scored]
        return blocks

    def delete_b_block(self, bid: int) -> bool:
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM b_blocks WHERE id=?", (bid,))
            return cur.rowcount > 0

    # ---------- 通道 A 素材杂图参考库 (a_refs: D站 / X / B库转入 / 本地杂图) ----------
    def upsert_a_ref(
        self,
        source_type: str,
        file_path: str,
        filename: str = "",
        source_ref: str = "",
        title: str = "",
        author: str = "",
        tags: str = "",
        note: str = "",
    ) -> Dict[str, Any]:
        now = time.time()
        abs_p = str(Path(file_path).resolve())
        fname = filename or Path(abs_p).name
        with self._conn() as conn:
            existing = conn.execute("SELECT id FROM a_refs WHERE file_path=?", (abs_p,)).fetchone()
            if existing:
                conn.execute(
                    """
                    UPDATE a_refs SET source_type=?, source_ref=?, title=?, author=?, tags=?, filename=?
                    WHERE id=?
                    """,
                    (source_type, source_ref, title or fname, author, tags, fname, existing["id"]),
                )
                rid = int(existing["id"])
            else:
                cur = conn.execute(
                    """
                    INSERT INTO a_refs (source_type, source_ref, title, author, tags, file_path, filename, note, rating, created_at)
                    VALUES (?,?,?,?,?,?,?,?,0,?)
                    """,
                    (source_type, source_ref, title or fname, author, tags, abs_p, fname, note, now),
                )
                rid = int(cur.lastrowid)
        return self.get_a_ref(rid) or {}

    def _row_to_a_ref(self, row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["llm_review"] = json.loads(d.pop("llm_review_json", "{}") or "{}")
        d["visual_vec"] = json.loads(d.pop("visual_vec_json", "{}") or "{}")
        return d

    def get_a_ref(self, rid: int) -> Optional[Dict[str, Any]]:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM a_refs WHERE id=?", (rid,)).fetchone()
            return self._row_to_a_ref(row) if row else None

    def save_a_ref_llm_review(
        self,
        rid: int,
        review: Dict[str, Any],
        ds_vec: Optional[Dict[str, float]] = None,
    ) -> Optional[Dict[str, Any]]:
        with self._conn() as conn:
            if ds_vec is not None:
                conn.execute(
                    "UPDATE a_refs SET llm_review_json=?, visual_vec_json=? WHERE id=?",
                    (json.dumps(review, ensure_ascii=False), json.dumps(ds_vec, ensure_ascii=False), rid),
                )
            else:
                conn.execute(
                    "UPDATE a_refs SET llm_review_json=? WHERE id=?",
                    (json.dumps(review, ensure_ascii=False), rid),
                )
        return self.get_a_ref(rid)

    def list_a_refs(
        self,
        source_type: str = "",
        query: str = "",
        page: int = 1,
        page_size: int = 60,
        similar_to_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        import math

        page = max(1, int(page or 1))
        page_size = min(240, max(12, int(page_size or 60)))
        offset = (page - 1) * page_size
        where = []
        params: List[Any] = []
        st = str(source_type or "").strip()
        if st and st != "all":
            where.append("source_type = ?")
            params.append(st)
        q = str(query or "").strip().lower()
        if q:
            for tok in q.split():
                where.append(
                    "(LOWER(title) LIKE ? OR LOWER(author) LIKE ? OR LOWER(tags) LIKE ? "
                    "OR LOWER(note) LIKE ? OR LOWER(filename) LIKE ? OR LOWER(llm_review_json) LIKE ?)"
                )
                like = f"%{tok}%"
                params.extend([like, like, like, like, like, like])
        where_sql = ("WHERE " + " AND ".join(where)) if where else ""
        with self._conn() as conn:
            total_all = int(conn.execute("SELECT COUNT(*) FROM a_refs").fetchone()[0])
            if similar_to_id:
                seed_row = conn.execute("SELECT visual_vec_json FROM a_refs WHERE id=?", (similar_to_id,)).fetchone()
                seed_vec = json.loads(seed_row["visual_vec_json"] or "{}") if seed_row else {}
                rows = conn.execute(f"SELECT * FROM a_refs {where_sql}", params).fetchall()
                scored = []
                for r in rows:
                    obj = self._row_to_a_ref(r)
                    v = obj.get("visual_vec") or {}
                    if not v or not seed_vec:
                        continue
                    sim = sum(val * seed_vec.get(k, 0.0) for k, val in v.items())
                    obj["visual_sim"] = round(float(sim), 3)
                    scored.append((sim, obj))
                scored.sort(key=lambda x: x[0], reverse=True)
                total = len(scored)
                items = [x[1] for x in scored[offset : offset + page_size]]
            else:
                total = int(conn.execute(f"SELECT COUNT(*) FROM a_refs {where_sql}", params).fetchone()[0])
                rows = conn.execute(
                    f"SELECT * FROM a_refs {where_sql} ORDER BY rating DESC, (visual_vec_json != '{{}}') DESC, created_at DESC, id DESC LIMIT ? OFFSET ?",
                    params + [page_size, offset],
                ).fetchall()
                items = [self._row_to_a_ref(r) for r in rows]
        return {
            "items": items,
            "page": page,
            "page_size": page_size,
            "total_pages": max(1, math.ceil(total / page_size)),
            "total_matched": total,
            "total_all": total_all,
        }

    def update_a_ref_feedback(
        self,
        rid: int,
        rating: Optional[int] = None,
        tags: Optional[str] = None,
        note: Optional[str] = None,
        title: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM a_refs WHERE id=?", (rid,)).fetchone()
            if not row:
                return None
            conn.execute(
                "UPDATE a_refs SET rating=?, tags=?, note=?, title=? WHERE id=?",
                (
                    row["rating"] if rating is None else int(rating),
                    row["tags"] if tags is None else str(tags),
                    row["note"] if note is None else str(note),
                    row["title"] if title is None else str(title),
                    rid,
                ),
            )
        return self.get_a_ref(rid)

    def delete_a_ref(self, rid: int) -> bool:
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM a_refs WHERE id=?", (rid,))
            return cur.rowcount > 0

    def stats(self) -> Dict[str, Any]:
        with self._conn() as conn:
            a_cnt = conn.execute("SELECT COUNT(*) FROM a_items").fetchone()[0]
            a_var = conn.execute("SELECT COUNT(*) FROM a_variants").fetchone()[0]
            a_good = conn.execute("SELECT COUNT(*) FROM a_items WHERE user_rating=1").fetchone()[0]
            a_llm = conn.execute("SELECT COUNT(*) FROM a_items WHERE llm_review_json != '{}' AND llm_review_json != ''").fetchone()[0]
            a_vec = conn.execute("SELECT COUNT(*) FROM a_items WHERE visual_vec_json != '{}' AND visual_vec_json != ''").fetchone()[0]
            a_refs_cnt = conn.execute("SELECT COUNT(*) FROM a_refs").fetchone()[0]
            a_refs_vec = conn.execute("SELECT COUNT(*) FROM a_refs WHERE visual_vec_json != '{}' AND visual_vec_json != ''").fetchone()[0]
            bs_cnt = conn.execute("SELECT COUNT(*) FROM b_sources").fetchone()[0]
            bb_cnt = conn.execute("SELECT COUNT(*) FROM b_blocks").fetchone()[0]
        return {
            "a_items": a_cnt,
            "a_variants": a_var,
            "a_liked": a_good,
            "a_llm_reviewed": a_llm,
            "a_vectorized": a_vec,
            "a_refs": a_refs_cnt,
            "a_refs_vectorized": a_refs_vec,
            "b_sources": bs_cnt,
            "b_blocks": bb_cnt,
        }

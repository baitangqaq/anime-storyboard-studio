#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
retriever_a.py — 通道 A 多路 RRF 融合检索引擎 + 同组相对分位（主流 / 少见拍法）+ 实图视觉向量检索
严格采纳 Astra 评审意见：
1. 精确标签倒排路（支持 +必含 / -排除 + IDF 稀有词加权）与语义向量路独立排名，再用 RRF（k=60）融合
2. 离群挖掘采用同组相对分位（Percentile）+ MMR 多样性重排，避免固定余弦阈值受各向异性影响
3. 同时融合 灵感词典 (Codex)（只读引用，不拷贝）与 A 库真实出图样本（含提示词 vs 实图体检数据）
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from meta_parser import extract_tags_from_prompt, normalize_tag
from studio_db import StudioDB, load_config
from taxonomy import classify_codex_entry

TOKEN_RE = re.compile(r"[a-z0-9_+#-]{2,}|[\u4e00-\u9fff]|[\u3040-\u30ff]{2,}", re.IGNORECASE)


def _tokenize_mixed(text: str) -> List[str]:
    """中英日混合分词：英文/tag 按词，中文按字 + 相邻双字 bigram（无需外部 jieba 依赖）。"""
    if not text:
        return []
    low = text.lower()
    raw = TOKEN_RE.findall(low)
    out: List[str] = []
    han_buf: List[str] = []

    def _flush_han() -> None:
        if not han_buf:
            return
        out.extend(han_buf)
        for i in range(len(han_buf) - 1):
            out.append(han_buf[i] + han_buf[i + 1])
        han_buf.clear()

    for tok in raw:
        if len(tok) == 1 and "\u4e00" <= tok <= "\u9fff":
            han_buf.append(tok)
        else:
            _flush_han()
            out.append(tok)
            if "_" in tok:
                for sub in tok.split("_"):
                    if len(sub) >= 2:
                        out.append(sub)
    _flush_han()
    return out


def _sparse_cosine(v1: Dict[str, float], v2: Dict[str, float]) -> float:
    if not v1 or not v2:
        return 0.0
    if len(v1) > len(v2):
        v1, v2 = v2, v1
    dot = sum(val * v2.get(k, 0.0) for k, val in v1.items())
    return float(dot)


class ChannelARetriever:
    """统一检索 灵感词典 (Codex) + SQLite 实图库的轻量多路 RRF 引擎。"""

    def __init__(self, db: StudioDB) -> None:
        self.db = db
        self.codex_entries: List[Dict[str, Any]] = []
        self.codex_tags: List[Set[str]] = []
        self.codex_vecs: List[Dict[str, float]] = []
        self.tag_inv: Dict[str, List[int]] = defaultdict(list)
        self.tok_inv: Dict[str, List[int]] = defaultdict(list)
        self.tag_idf: Dict[str, float] = {}
        self.tok_idf: Dict[str, float] = {}
        self.loaded_path: str = ""
        self.codex_nonempty_prompts: int = 0
        self.codex_unique_tags: int = 0
        self.load_codex()

    def load_codex(self, force_path: Optional[str] = None) -> int:
        cfg = load_config()
        p = Path(force_path or cfg.get("naicodex_path") or (Path(__file__).resolve().parent / "sample_data" / "demo_codex.jsonl"))
        self.codex_entries.clear()
        self.codex_tags.clear()
        self.codex_vecs.clear()
        self.tag_inv.clear()
        self.tok_inv.clear()
        self.tag_idf.clear()
        self.tok_idf.clear()
        self.codex_nonempty_prompts = 0
        self.codex_unique_tags = 0

        if not p.exists():
            self.loaded_path = f"(未找到: {p})"
            return 0

        self.loaded_path = str(p)
        tag_df: Counter[str] = Counter()
        tok_df: Counter[str] = Counter()
        raw_tfs: List[Counter[str]] = []

        with open(p, "r", encoding="utf-8") as fp:
            for line in fp:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                raw_prompts = obj.get("prompts")
                if raw_prompts is None or raw_prompts == [] or raw_prompts == "":
                    raw_prompts = obj.get("prompt")
                prompts = raw_prompts or []
                if isinstance(prompts, str):
                    prompts = [prompts]
                prompt_text = "\n".join(str(x) for x in prompts if x).strip()
                if prompt_text:
                    self.codex_nonempty_prompts += 1
                pos_tags, _, _ = extract_tags_from_prompt(prompt_text)
                tag_set = set(pos_tags)

                cats = " / ".join(
                    str(obj.get(k) or "") for k in ("cat_l1", "cat_l2", "cat_l3", "cat_l4") if obj.get(k)
                )
                title = str(obj.get("title") or "")
                notes = str(obj.get("notes") or "")
                full_blob = f"{title} {cats} {notes} {prompt_text}"

                idx = len(self.codex_entries)
                facets = classify_codex_entry(obj, tag_set, prompt_text)
                self.codex_entries.append(
                    {
                        "id": obj.get("id", idx),
                        "title": title,
                        "category": cats,
                        "prompt": prompt_text,
                        "notes": notes,
                        "tags": pos_tags,
                        "facets": facets,
                        "source": "codex",
                    }
                )
                self.codex_tags.append(tag_set)
                for t in tag_set:
                    self.tag_inv[t].append(idx)
                    tag_df[t] += 1

                tf = Counter(_tokenize_mixed(full_blob))
                raw_tfs.append(tf)
                for tok in tf.keys():
                    self.tok_inv[tok].append(idx)
                    tok_df[tok] += 1

        n_docs = max(1, len(self.codex_entries))
        self.codex_unique_tags = len(tag_df)
        for t, df in tag_df.items():
            self.tag_idf[t] = math.log((n_docs + 1.0) / (df + 1.0)) + 1.0
        for tok, df in tok_df.items():
            self.tok_idf[tok] = math.log((n_docs + 1.0) / (df + 1.0)) + 1.0

        # 构造 L2 归一化稀疏 TF-IDF 向量（仅保留 Top 64 权重大词元，省内存且快）
        for tf in raw_tfs:
            scored = [(tok, (1.0 + math.log(cnt)) * self.tok_idf.get(tok, 1.0)) for tok, cnt in tf.items()]
            scored.sort(key=lambda x: x[1], reverse=True)
            top = scored[:64]
            norm = math.sqrt(sum(v * v for _, v in top)) or 1.0
            self.codex_vecs.append({k: v / norm for k, v in top})

        return len(self.codex_entries)

    def _build_query_vec(self, query: str) -> Dict[str, float]:
        tf = Counter(_tokenize_mixed(query))
        if not tf:
            return {}
        scored = {tok: (1.0 + math.log(cnt)) * self.tok_idf.get(tok, 2.0) for tok, cnt in tf.items()}
        norm = math.sqrt(sum(v * v for v in scored.values())) or 1.0
        return {k: v / norm for k, v in scored.items()}

    def _parse_tag_list(self, raw: str) -> List[str]:
        if not raw or not raw.strip():
            return []
        out = []
        for part in re.split(r"[,，\s]+", raw.strip()):
            t = normalize_tag(part)
            if t:
                out.append(t)
        return out

    def search_codex(
        self,
        query: str = "",
        include_tags: str = "",
        exclude_tags: str = "",
        f_subject: str = "",
        f_action: str = "",
        f_outfit: str = "",
        f_setting: str = "",
        f_layout: str = "",
        mode: str = "balanced",  # balanced | core | rare
        top_k: int = 24,
        rrf_k: int = 60,
    ) -> Dict[str, Any]:
        """
        在 灵感词典 (Codex)上执行：
        - 路1：精确标签倒排打分（IDF 稀有标签加权）
        - 路2：中英日 TF-IDF 稀疏语义余弦打分
        - RRF 独立排名融合 + 同组相对分位（主流基本盘 vs 少见可借用拍法）+ MMR 去重
        """
        inc = self._parse_tag_list(include_tags)
        exc = set(self._parse_tag_list(exclude_tags))
        q_tags = self._parse_tag_list(query)
        q_vec = self._build_query_vec(query + " " + " ".join(inc))

        n = len(self.codex_entries)
        if n == 0:
            return {"total_candidates": 0, "core": [], "rare": [], "items": []}

        # 候选集预筛（区分“空查询浏览”与“显式查询零命中”，绝不把无关结果冒充命中）
        has_explicit_query = bool((query or "").strip() or inc)
        cand_set: Set[int] = set()
        for t in inc + q_tags:
            cand_set.update(self.tag_inv.get(t, []))
        for tok in q_vec.keys():
            postings = self.tok_inv.get(tok, [])
            if len(postings) <= 3500:
                cand_set.update(postings)
        if not cand_set:
            if has_explicit_query:
                return {"total_candidates": 0, "core": [], "rare": [], "items": [], "no_match": True}
            cand_set = set(range(n))

        # 硬过滤：必须包含 inc，不能包含 exc，并满足选定的六维正交分面过滤
        filtered: List[int] = []
        inc_set = set(inc)
        facet_filters = {
            k: v.strip()
            for k, v in (
                ("subject", f_subject),
                ("action", f_action),
                ("outfit", f_outfit),
                ("setting", f_setting),
                ("layout", f_layout),
            )
            if v and v.strip() and v.strip() != "all"
        }
        for idx in cand_set:
            tset = self.codex_tags[idx]
            if inc_set and not inc_set.issubset(tset):
                continue
            if exc and (tset & exc):
                continue
            if facet_filters:
                ef = self.codex_entries[idx].get("facets") or {}
                if any(fv not in (ef.get(fk) or []) for fk, fv in facet_filters.items()):
                    continue
            filtered.append(idx)

        if not filtered:
            return {"total_candidates": 0, "core": [], "rare": [], "items": []}

        # 路 1：精确标签倒排打分
        all_target_tags = set(inc + q_tags)
        tag_scores: List[Tuple[int, float]] = []
        if all_target_tags:
            for idx in filtered:
                overlap = self.codex_tags[idx] & all_target_tags
                if overlap:
                    sc = sum(self.tag_idf.get(t, 1.0) for t in overlap)
                    tag_scores.append((idx, sc))
            tag_scores.sort(key=lambda x: x[1], reverse=True)

        # 路 2：语义 TF-IDF 余弦打分
        sem_scores: List[Tuple[int, float]] = []
        if q_vec:
            for idx in filtered:
                sc = _sparse_cosine(q_vec, self.codex_vecs[idx])
                if sc > 0.01:
                    sem_scores.append((idx, sc))
            sem_scores.sort(key=lambda x: x[1], reverse=True)

        # RRF 倒数排名融合
        rrf: Dict[int, float] = defaultdict(float)
        if tag_scores:
            for rank, (idx, _) in enumerate(tag_scores[:400], start=1):
                rrf[idx] += 1.2 / (rrf_k + rank)
        if sem_scores:
            for rank, (idx, _) in enumerate(sem_scores[:400], start=1):
                rrf[idx] += 1.0 / (rrf_k + rank)

        if not rrf:
            if has_explicit_query:
                return {"total_candidates": 0, "core": [], "rare": [], "items": [], "no_match": True}
            # 仅做了过滤而无查询词时，按原始顺序给前 150
            ranked_ids = filtered[:150]
            rrf = {idx: 1.0 / (i + 1) for i, idx in enumerate(ranked_ids)}
        else:
            ranked_ids = [idx for idx, _ in sorted(rrf.items(), key=lambda x: x[1], reverse=True)[:150]]

        # 同组中心向量计算（在 Top 120 高相关组内算质心 + 相对分位，严格执行 Astra §8.3）
        pool = ranked_ids[:120]
        centroid: Dict[str, float] = defaultdict(float)
        for idx in pool:
            for k, v in self.codex_vecs[idx].items():
                centroid[k] += v
        c_norm = math.sqrt(sum(v * v for v in centroid.values())) or 1.0
        centroid = {k: v / c_norm for k, v in centroid.items()}

        sim_center = {idx: _sparse_cosine(self.codex_vecs[idx], centroid) for idx in pool}
        sorted_by_center = sorted(pool, key=lambda i: sim_center[i], reverse=True)
        n_pool = len(sorted_by_center)
        center_pct: Dict[int, float] = {
            idx: (pos / max(1, n_pool - 1)) for pos, idx in enumerate(sorted_by_center)
        }

        # 将“有资格展示”与“标记为少见”解耦：小候选池全部保留，大候选池完整覆盖 [0, 1] 无盲区
        if n_pool <= 6:
            core_pool = [i for i in pool if center_pct[i] <= 0.5]
            rare_candidates = [i for i in pool if center_pct[i] > 0.5]
        else:
            core_pool = [i for i in pool if center_pct[i] <= 0.35]
            rare_candidates = [i for i in pool if center_pct[i] > 0.35]
        rare_mmr = self._mmr_select(rare_candidates, rrf, top_n=min(top_k, 16), lam=0.62)
        core_mmr = self._mmr_select(core_pool, rrf, top_n=min(top_k, 16), lam=0.75)

        def _pack(idx: int, bucket: str) -> Dict[str, Any]:
            e = self.codex_entries[idx]
            return {
                "id": e["id"],
                "title": e["title"],
                "category": e["category"],
                "prompt": e["prompt"],
                "notes": e["notes"],
                "tags": e["tags"][:20],
                "facets": e.get("facets") or {},
                "rrf_score": round(rrf.get(idx, 0.0), 5),
                "center_sim": round(sim_center.get(idx, 0.0), 3),
                "center_pct": round(center_pct.get(idx, 0.0) * 100, 1),
                "bucket": bucket,
                "source": "codex",
            }

        core_out = [_pack(i, "主流基本盘") for i in core_mmr]
        rare_out = [_pack(i, "少见可借用拍法") for i in rare_mmr]

        if mode == "core":
            items = core_out[:top_k]
        elif mode == "rare":
            items = rare_out[:top_k]
        else:
            # balanced: 交替混排主流 + 少见拍法
            items = []
            for a, b in zip(core_out, rare_out):
                items.append(a)
                items.append(b)
            # 补齐剩余
            seen_ids = {x["id"] for x in items}
            for x in core_out + rare_out:
                if x["id"] not in seen_ids:
                    items.append(x)
                    seen_ids.add(x["id"])
            items = items[:top_k]

        return {
            "total_candidates": len(filtered),
            "pool_size": len(pool),
            "core": core_out[:12],
            "rare": rare_out[:12],
            "items": items,
        }

    def _mmr_select(
        self,
        candidates: List[int],
        rel_scores: Dict[int, float],
        top_n: int = 12,
        lam: float = 0.65,
    ) -> List[int]:
        if not candidates:
            return []
        max_rel = max((rel_scores.get(i, 0.0) for i in candidates), default=1.0) or 1.0
        selected: List[int] = []
        remaining = list(candidates)
        while remaining and len(selected) < top_n:
            best_idx = remaining[0]
            best_val = -1e9
            for idx in remaining:
                rel = rel_scores.get(idx, 0.0) / max_rel
                if not selected:
                    mmr = rel
                else:
                    max_sim = max(_sparse_cosine(self.codex_vecs[idx], self.codex_vecs[s]) for s in selected)
                    mmr = lam * rel - (1.0 - lam) * max_sim
                if mmr > best_val:
                    best_val = mmr
                    best_idx = idx
            selected.append(best_idx)
            remaining.remove(best_idx)
        return selected

    def search_real_a_items(
        self,
        query: str = "",
        include_tags: str = "",
        exclude_tags: str = "",
        date_group: str = "",
        sort: str = "newest",  # newest | variants | fidelity | rating | llm
        page: int = 1,
        page_size: int = 60,
        similar_to_id: Optional[int] = None,
        use_taste_direction: bool = False,
    ) -> Dict[str, Any]:
        """检索与分页浏览全量 A 库实图（支持按日期分组、全量翻页、多排序、中文 LLM 摘要搜索与品味方向）。"""
        inc = set(self._parse_tag_list(include_tags))
        exc = set(self._parse_tag_list(exclude_tags))
        q_terms = _tokenize_mixed(query)
        date_f = str(date_group or "").strip()
        if date_f in ("", "ALL", "全部"):
            date_f = ""
        page = max(1, int(page or 1))
        page_size = min(240, max(12, int(page_size or 60)))
        offset = (page - 1) * page_size

        with self.db._conn() as conn:
            total_in_db = int(conn.execute("SELECT COUNT(*) FROM a_items").fetchone()[0])
            if total_in_db == 0:
                return {
                    "items": [],
                    "page": page,
                    "page_size": page_size,
                    "total_pages": 1,
                    "total_matched": 0,
                    "total_in_db": 0,
                    "taste_summary": None,
                }

            # 计算 👍/👎 品味方向（仅查已评且带视觉向量的极少数行）
            taste_dir: Dict[str, float] = {}
            taste_summary = None
            rated_rows = conn.execute(
                "SELECT user_rating, visual_vec_json FROM a_items WHERE user_rating IN (1, -1) AND visual_vec_json != '{}'"
            ).fetchall()
            pos_vecs = [json.loads(r["visual_vec_json"]) for r in rated_rows if r["user_rating"] == 1]
            neg_vecs = [json.loads(r["visual_vec_json"]) for r in rated_rows if r["user_rating"] == -1]
            if pos_vecs and neg_vecs:
                keys: Set[str] = set()
                for v in pos_vecs + neg_vecs:
                    keys.update(v.keys())
                raw_d = {}
                for k in keys:
                    mp = sum(v.get(k, 0.0) for v in pos_vecs) / len(pos_vecs)
                    mn = sum(v.get(k, 0.0) for v in neg_vecs) / len(neg_vecs)
                    diff = mp - mn
                    if abs(diff) > 0.01:
                        raw_d[k] = diff
                dn = math.sqrt(sum(v * v for v in raw_d.values())) or 1.0
                taste_dir = {k: v / dn for k, v in raw_d.items()}
                top_pos = sorted(taste_dir.items(), key=lambda x: x[1], reverse=True)[:8]
                top_neg = sorted(taste_dir.items(), key=lambda x: x[1])[:8]
                taste_summary = {
                    "pos_count": len(pos_vecs),
                    "neg_count": len(neg_vecs),
                    "liked_traits": [{"tag": k, "weight": round(v, 3)} for k, v in top_pos if v > 0],
                    "disliked_traits": [{"tag": k, "weight": round(v, 3)} for k, v in top_neg if v < 0],
                }

            # 快速路径：无关键词/标签/向量筛选时，直接走 SQLite 索引分页（<5ms！）
            if not q_terms and not inc and not exc and similar_to_id is None and not (use_taste_direction and taste_dir):
                where_sql = ""
                w_params: List[Any] = []
                if date_f:
                    if date_f == "未分类":
                        where_sql = "WHERE (a.date_group = '' OR a.date_group IS NULL)"
                    else:
                        where_sql = "WHERE a.date_group = ?"
                        w_params.append(date_f)

                total_matched = int(
                    conn.execute(f"SELECT COUNT(*) FROM a_items a {where_sql}", w_params).fetchone()[0]
                )
                total_pages = max(1, math.ceil(total_matched / page_size))

                if sort == "variants":
                    sql = f"""
                        SELECT a.*, COALESCE(v.cnt, 0) AS vcnt
                        FROM a_items a
                        LEFT JOIN (SELECT rep_item_id, COUNT(*) AS cnt FROM a_variants GROUP BY rep_item_id) v
                          ON a.id = v.rep_item_id
                        {where_sql}
                        ORDER BY vcnt DESC, a.date_group DESC, a.id DESC
                        LIMIT ? OFFSET ?
                    """
                    rows = conn.execute(sql, w_params + [page_size, offset]).fetchall()
                    out_items = [self.db._row_to_a(r, int(r["vcnt"])) for r in rows]
                else:
                    order_map = {
                        "newest": "a.date_group DESC, a.id DESC",
                        "fidelity": "(a.fidelity_score IS NOT NULL) DESC, a.fidelity_score DESC, a.id DESC",
                        "rating": "a.user_rating DESC, a.date_group DESC, a.id DESC",
                        "llm": "(a.llm_review_json != '{}' AND a.llm_review_json != '') DESC, a.date_group DESC, a.id DESC",
                    }
                    order_sql = order_map.get(sort, order_map["newest"])
                    rows = conn.execute(
                        f"SELECT a.* FROM a_items a {where_sql} ORDER BY {order_sql} LIMIT ? OFFSET ?",
                        w_params + [page_size, offset],
                    ).fetchall()
                    ids = [r["id"] for r in rows]
                    v_counts: Dict[int, int] = {}
                    if ids:
                        ph = ",".join("?" * len(ids))
                        for vr in conn.execute(
                            f"SELECT rep_item_id, COUNT(*) AS cnt FROM a_variants WHERE rep_item_id IN ({ph}) GROUP BY rep_item_id",
                            ids,
                        ).fetchall():
                            v_counts[vr["rep_item_id"]] = int(vr["cnt"])
                    out_items = [self.db._row_to_a(r, v_counts.get(r["id"], 0)) for r in rows]

                return {
                    "items": out_items,
                    "page": page,
                    "page_size": page_size,
                    "total_pages": total_pages,
                    "total_matched": total_matched,
                    "total_in_db": total_in_db,
                    "taste_summary": taste_summary,
                }

            # 条件搜索路径：全量扫描（可选先按 date_group 缩小范围）
            seed_vec: Dict[str, float] = {}
            if similar_to_id is not None:
                sr = conn.execute("SELECT visual_vec_json FROM a_items WHERE id=?", (similar_to_id,)).fetchone()
                if sr and sr["visual_vec_json"] and sr["visual_vec_json"] != "{}":
                    seed_vec = json.loads(sr["visual_vec_json"])

            where_sql = ""
            w_params = []
            if date_f:
                if date_f == "未分类":
                    where_sql = "WHERE (date_group = '' OR date_group IS NULL)"
                else:
                    where_sql = "WHERE date_group = ?"
                    w_params.append(date_f)

            light_rows = conn.execute(
                f"""
                SELECT id, filename, full_positive, intended_tags_json, observed_general_json,
                       visual_vec_json, llm_review_json, fidelity_score, user_rating, user_tags,
                       user_note, date_group, created_at
                FROM a_items {where_sql}
                """,
                w_params,
            ).fetchall()

            scored: List[Tuple[float, str, int, Optional[float], Optional[float]]] = []
            for r in light_rows:
                low_tags_str = (r["intended_tags_json"] or "").lower()
                low_obs_str = (r["observed_general_json"] or "").lower()
                low_llm_str = (r["llm_review_json"] or "").lower()
                if inc:
                    if any(t not in low_tags_str and t not in low_obs_str for t in inc):
                        continue
                if exc:
                    if any(f'"{t}"' in low_tags_str or f'"{t}"' in low_obs_str for t in exc):
                        continue

                score = 0.0
                if q_terms:
                    blob = " ".join(
                        [
                            r["filename"] or "",
                            r["full_positive"] or "",
                            r["user_tags"] or "",
                            r["user_note"] or "",
                            low_obs_str,
                            low_llm_str,
                        ]
                    ).lower()
                    hits = sum(1 for tok in q_terms if tok in blob)
                    if hits == 0 and not seed_vec and not (use_taste_direction and taste_dir):
                        continue
                    score += hits * 1.0

                vis_sim_val = None
                taste_val = None
                vjson = r["visual_vec_json"] or "{}"
                if (seed_vec or (use_taste_direction and taste_dir)) and vjson != "{}":
                    vvec = json.loads(vjson)
                    if seed_vec:
                        vis_sim_val = round(_sparse_cosine(seed_vec, vvec), 3)
                        score += vis_sim_val * 5.0
                    if use_taste_direction and taste_dir:
                        taste_val = round(_sparse_cosine(taste_dir, vvec), 3)
                        score += taste_val * 4.0

                score += (r["user_rating"] or 0) * 0.25
                if seed_vec and vis_sim_val is None:
                    continue
                scored.append((score, str(r["date_group"] or ""), int(r["id"]), vis_sim_val, taste_val))

            scored.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
            total_matched = len(scored)
            total_pages = max(1, math.ceil(total_matched / page_size))
            page_slice = scored[offset : offset + page_size]
            if not page_slice:
                return {
                    "items": [],
                    "page": page,
                    "page_size": page_size,
                    "total_pages": total_pages,
                    "total_matched": total_matched,
                    "total_in_db": total_in_db,
                    "taste_summary": taste_summary,
                }

            top_ids = [x[2] for x in page_slice]
            ph = ",".join("?" * len(top_ids))
            full_map = {
                r["id"]: r
                for r in conn.execute(f"SELECT * FROM a_items WHERE id IN ({ph})", top_ids).fetchall()
            }
            v_counts = {
                vr["rep_item_id"]: int(vr["cnt"])
                for vr in conn.execute(
                    f"SELECT rep_item_id, COUNT(*) AS cnt FROM a_variants WHERE rep_item_id IN ({ph}) GROUP BY rep_item_id",
                    top_ids,
                ).fetchall()
            }

            out_items = []
            for _, _, iid, vs, ts_val in page_slice:
                row = full_map.get(iid)
                if not row:
                    continue
                obj = self.db._row_to_a(row, v_counts.get(iid, 0))
                if vs is not None:
                    obj["visual_sim"] = vs
                if ts_val is not None:
                    obj["taste_score"] = ts_val
                out_items.append(obj)

            return {
                "items": out_items,
                "page": page,
                "page_size": page_size,
                "total_pages": total_pages,
                "total_matched": total_matched,
                "total_in_db": total_in_db,
                "taste_summary": taste_summary,
            }

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
capsule_builder.py — 生成给 LLM 投喂的「动作块运镜骨架 × A库实证/少见拍法 × 硬一致性锁」胶囊
导出路径：./exports/latest_capsule.md
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from studio_db import EXPORT_DIR, StudioDB


def build_capsule_markdown(
    db: StudioDB,
    goal: str,
    character_locks: str,
    invariants: str,
    forbid: str,
    b_block_ids: List[int],
    a_item_ids: List[int],
    codex_picks: List[Dict[str, Any]],
    a_ref_ids: Optional[List[int]] = None,
) -> Dict[str, Any]:
    lines: List[str] = []
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines.append(f"# 动作块创作投喂胶囊（{ts}）")
    lines.append("")
    lines.append("## 1. 动作块任务单与硬一致性锁（不可违反）")
    lines.append(f"- **本块叙事/表现目标**：{goal.strip() or '（待补充）'}")
    lines.append(f"- **角色外貌与服装硬锁**：{character_locks.strip() or '（延续上块设定）'}")
    lines.append(f"- **全程不变量 (`invariants`)**：{invariants.strip() or '（场景、服装层数、左右轴线保持稳定）'}")
    lines.append(f"- **本块禁用项 (`forbid`)**：{forbid.strip() or '（无额外禁用）'}")
    lines.append("")

    # 通道 B 运镜骨架
    lines.append("## 2. 通道 B · 运镜编排骨架（仅借顺序与视角流转，不照搬原作人物/物品）")
    if not b_block_ids:
        lines.append("- （未指定 B 库骨架，自由按动作块单步递进原则编排）")
    else:
        for bid in b_block_ids:
            blk = db.get_b_block(int(bid))
            if not blk:
                continue
            lines.append(f"### 骨架 `B#{blk['id']}` · {blk['title']}（{blk['panel_count']} 格）")
            if blk.get("narrative_goal"):
                lines.append(f"- **叙事任务**：{blk['narrative_goal']}")
            if blk.get("state_in") or blk.get("state_out"):
                lines.append(f"- **起止状态**：`{blk.get('state_in','')}` → `{blk.get('state_out','')}`")
            if blk.get("keep_skeleton"):
                lines.append(f"- **保留骨架**：{blk['keep_skeleton']}")
            if blk.get("swap_flesh"):
                lines.append(f"- **可改血肉**：{blk['swap_flesh']}")
            if blk.get("constraints"):
                lines.append(f"- **适用前提/禁忌**：{blk['constraints']}")
            frames = blk.get("frames") or []
            if frames:
                lines.append("")
                lines.append("| 格序 | 景别 | 水平角度 | 俯仰 | 版式 | 节奏作用 | 镜头要点 |")
                lines.append("|---:|---|---|---|---|---|---|")
                for i, fr in enumerate(frames, start=1):
                    lines.append(
                        f"| P{i:02d} | {fr.get('scale','')} | {fr.get('yaw','')} | {fr.get('pitch','')} | "
                        f"{fr.get('layout','单格')} | {fr.get('beat','')} | {fr.get('note','')} |"
                    )
            lines.append("")

    # 通道 A 实证原图（含 DeepSeek 语义审核、五维向量标签与复盘教训）
    lines.append("## 3. 通道 A · 实证原图参考（DeepSeek 语义审核与复盘经验）")
    if not a_item_ids:
        lines.append("- （未勾选实图样本）")
    else:
        for aid in a_item_ids:
            it = db.get_a_item(int(aid))
            if not it:
                continue
            rating_str = {1: "👍满意", -1: "👎雷区"}.get(it.get("user_rating", 0), "未评")
            llm_rev = it.get("llm_review") or {}
            fid = llm_rev.get("llm_fidelity") if llm_rev.get("llm_fidelity") is not None else it.get("fidelity_score")
            fid_str = f"真还原度 {fid}%" if fid is not None else "待DS审核"
            lines.append(f"### 实图 `A#{it['id']}` · {it['filename']}（{rating_str} / {fid_str}）")
            if it.get("user_note"):
                lines.append(f"- **用户点评**：{it['user_note']}")
            if llm_rev.get("sent_prompt_preview"):
                lines.append(f"- **去画师串净体提示词**：`{str(llm_rev['sent_prompt_preview'])[:500]}`")
            elif it.get("base_prompt"):
                lines.append(f"- **原始提示词**：`{it['base_prompt'][:450]}`")
            if llm_rev.get("llm_fidelity") is not None or llm_rev.get("cn_summary"):
                cin = llm_rev.get("cinema") or {}
                lines.append(
                    f"- **🤖 DS 语义复核**：真还原度 **{llm_rev.get('llm_fidelity','-')}%** · "
                    f"构图 `{cin.get('scale','')}/{cin.get('yaw','')}/{cin.get('pitch','')}/{cin.get('layout','')}` (张力 {cin.get('tension','-')}/5)"
                )
                if llm_rev.get("cn_summary"):
                    lines.append(f"  - 画面摘要：{llm_rev['cn_summary']}")
                if llm_rev.get("lesson"):
                    lines.append(f"  - 复盘教训：{llm_rev['lesson']}")
                vtags = llm_rev.get("vector_tags") or {}
                if vtags:
                    flat = []
                    for k, arr in vtags.items():
                        if arr:
                            flat.append(f"{k}=[{', '.join(str(x) for x in arr)}]")
                    if flat:
                        lines.append(f"  - 向量维度：{' | '.join(flat)}")
                if llm_rev.get("real_missed"):
                    lines.append(f"  - ⚠️ 真漏画：`{', '.join(str(x) for x in llm_rev['real_missed'])}`")
                if llm_rev.get("real_drifted"):
                    lines.append(f"  - 🌀 真漂移：`{', '.join(str(x) for x in llm_rev['real_drifted'])}`")
            lines.append("")

    if a_ref_ids:
        lines.append("## 3.5 A 库 · 素材杂图参考（D站 / X / Pixiv / B库转入）")
        for rid in a_ref_ids:
            rf = db.get_a_ref(int(rid))
            if not rf:
                continue
            lines.append(f"- **[A杂图#{rf['id']} · {rf['source_type']}] {rf.get('title') or rf['filename']}**")
            rev = rf.get("llm_review") or {}
            if rev.get("archetype") or rev.get("cinema"):
                cin = rev.get("cinema") or {}
                lines.append(
                    f"  - 原型与构图：`{' / '.join(rev.get('archetype') or [])}` · "
                    f"`{cin.get('scale','')}/{cin.get('yaw','')}/{cin.get('pitch','')}/{cin.get('layout','')}` (张力 {cin.get('tension','-')}/5)"
                )
            if rev.get("stealable_trick"):
                lines.append(f"  - 💡 可偷师卖点：{rev['stealable_trick']}")
            if rev.get("repro_prompt"):
                lines.append(f"  - 复刻骨架词：`{rev['repro_prompt'][:320]}`")
            if rev.get("danbooru_tags"):
                lines.append(f"  - 标准标签：`{', '.join(rev['danbooru_tags'])}`")
            elif rf.get("tags"):
                lines.append(f"  - 来源标签：`{rf['tags'][:320]}`")
            if rf.get("note"):
                lines.append(f"  - 用户笔记：{rf['note']}")
            lines.append(f"  - 原图路径：`{rf['file_path']}`")
        lines.append("")

    # 通道 A 法典灵感（主流 + 少见可借用拍法）
    lines.append("## 4. 通道 A · 灵感词典候选（主流基本盘 + 少见可借用拍法）")
    if not codex_picks:
        lines.append("- （未勾选灵感词典条目）")
    else:
        for cp in codex_picks:
            bucket = cp.get("bucket") or "参考"
            lines.append(f"- **[{bucket}] #{cp.get('id','')} {cp.get('title','')}**（{cp.get('category','')}）")
            if cp.get("notes"):
                lines.append(f"  - 说明：{str(cp['notes'])[:200]}")
            if cp.get("prompt"):
                lines.append(f"  - 词元：`{str(cp['prompt'])[:320]}`")
    lines.append("")

    md_text = "\n".join(lines).strip() + "\n"
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    latest_path = EXPORT_DIR / "latest_capsule.md"
    stamp_path = EXPORT_DIR / f"capsule_{int(time.time())}.md"
    latest_path.write_text(md_text, encoding="utf-8")
    stamp_path.write_text(md_text, encoding="utf-8")

    return {
        "markdown": md_text,
        "latest_path": str(latest_path),
        "archive_path": str(stamp_path),
        "approx_tokens": max(1, int(len(md_text) * 0.65)),
    }

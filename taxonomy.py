#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
taxonomy.py — 六维正交分面分类学（Faceted Taxonomy · MECE）
统一对齐：
1. A 库生成原图（a_items · VLM 审核语义向量）
2. A 库参考杂图（a_refs · 多站参考图 · VLM 反推构图向量）
3. 灵感词典（sample_data/demo_codex.jsonl 或自定义 JSONL）

六大正交分面（互不交叉、完全穷尽）：
- F1 subject: 主体关系与人数
- F2 action: 动作、互动与叙事节奏
- F3 outfit: 服饰与视觉层次
- F4 setting: 场景、时间与环境氛围
- F5 cinema: 镜头景别/角度/俯仰/漫画版式/张力
- F6 danbooru_tags: 细粒度标准小写下划线视觉词
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Set

FACET_SUBJECT = [
    "单人独角",
    "双人对手戏",
    "双人搭档",
    "三人小队",
    "多人同框",
    "群像大场面",
    "角色与载具/召唤物",
    "静物与道具特写",
]

FACET_ACTION = [
    "静态展示与立绘",
    "日常起居与互动",
    "对话情绪与微表情",
    "奔跑追逐与动作张力",
    "战斗对峙与施法",
    "潜行窥视与悬疑反转",
    "变身亮相与仪式高光",
    "拥抱牵手与亲密氛围",
    "喜剧搞怪与反差吃瘪",
    "时空转场与空镜留白",
]

FACET_OUTFIT = [
    "日常常服",
    "校园制服",
    "和服汉服节日装",
    "职业工装与制服",
    "幻想战甲与魔法礼服",
    "运动休闲与舞台演出服",
    "伪装兜帽与斗篷",
    "环境变化与战损态",
]

FACET_SETTING = [
    "日常室内",
    "和室庭院与水景",
    "城市街景与夜色",
    "节日烟花与季节景",
    "奇幻秘境与暗调空间",
    "纯色海报与光效背景",
]

FACET_LAYOUT = [
    "单格",
    "2koma",
    "3koma",
    "4koma",
    "小窗特写",
    "无框重叠",
    "切头推近",
    "镜像对称",
]

FACET_SCHEMA_SUMMARY = {
    "subject": FACET_SUBJECT,
    "action": FACET_ACTION,
    "outfit": FACET_OUTFIT,
    "setting": FACET_SETTING,
    "layout": FACET_LAYOUT,
}


def classify_codex_entry(obj: Dict[str, Any], tags: Set[str], prompt_text: str) -> Dict[str, List[str]]:
    """
    将灵感词典 JSONL 词条确定性映射到统一的六维正交分面（零 LLM 开销）。
    """
    cat_blob = " ".join(
        str(obj.get(k) or "") for k in ("bucket", "cat_l1", "cat_l2", "cat_l3", "cat_l4", "title", "notes")
    ).lower()
    full_low = cat_blob + " " + (prompt_text or "").lower()

    subjects: List[str] = []
    actions: List[str] = []
    outfits: List[str] = []
    settings: List[str] = []
    layouts: List[str] = []

    def _add(lst: List[str], val: str) -> None:
        if val not in lst:
            lst.append(val)

    # ---------- F1: subject ----------
    if re.search(r"still_life|no_humans|scenery|pillow_shot|空镜|静物|道具特写|letter|phone_screen", full_low):
        _add(subjects, "静物与道具特写")
    if re.search(r"vehicle|car_interior|train|mecha|dragon|familiar|载具|机甲|召唤物|车厢", full_low):
        _add(subjects, "角色与载具/召唤物")
    if re.search(r"crowd|multiple_others|group|群像|大场面|人群", full_low):
        _add(subjects, "群像大场面")
    if re.search(r"3girls|3boys|trio|三人|小队", full_low):
        _add(subjects, "三人小队")
    if re.search(r"2girls|2boys|partner|duo|双女主|搭档|姐妹", full_low):
        _add(subjects, "双人搭档")
    if re.search(r"1girl.*1boy|1boy.*1girl|duel|confrontation|对手戏|双人", full_low):
        _add(subjects, "双人对手戏")
    if re.search(r"multiple_girls|multiple_boys|4girls|多人", full_low) and not subjects:
        _add(subjects, "多人同框")
    if not subjects:
        _add(subjects, "单人独角")

    # ---------- F2: action ----------
    if re.search(r"pillow_shot|establishing|transition|empty_hallway|空镜|转场|留白|时间流逝", full_low):
        _add(actions, "时空转场与空镜留白")
    if re.search(r"transformation|magical_girl|spotlight|变身|亮相|高光", full_low):
        _add(actions, "变身亮相与仪式高光")
    if re.search(r"battle|sword|magic|casting|fight|combat|战斗|对峙|施法", full_low):
        _add(actions, "战斗对峙与施法")
    if re.search(r"running|chasing|jumping|action_lines|speed_lines|奔跑|追逐|跃动", full_low):
        _add(actions, "奔跑追逐与动作张力")
    if re.search(r"peeking|stealth|shadow|ambush|dramatic_irony|reflection_in_eye|潜行|窥视|反转|悬疑", full_low):
        _add(actions, "潜行窥视与悬疑反转")
    if re.search(r"hug|holding_hands|leaning|embrace|牵手|拥抱|温情|亲密", full_low):
        _add(actions, "拥抱牵手与亲密氛围")
    if re.search(r"comedy|chibi|flustered|gag|ideal_vs_reality|搞笑|反差|吃瘪|吐槽", full_low):
        _add(actions, "喜剧搞怪与反差吃瘪")
    if re.search(r"talking|dialogue|eye_contact|micro_expression|blush|smile|对话|微表情|眼神", full_low):
        _add(actions, "对话情绪与微表情")
    if re.search(r"cooking|reading|coffee|daily|slice_of_life|日常|家务|咖啡|学习", full_low):
        _add(actions, "日常起居与互动")
    if not actions:
        _add(actions, "静态展示与立绘")

    # ---------- F3: outfit ----------
    if re.search(r"kimono|yukata|furisode|hanfu|china_dress|miko|和服|浴衣|汉服|节日装", full_low):
        _add(outfits, "和服汉服节日装")
    if re.search(r"school_uniform|serafuku|sailor_collar|blazer|pleated_skirt|校服|制服", full_low):
        _add(outfits, "校园制服")
    if re.search(r"maid|nurse|office_lady|waitress|detective|apron|女仆|工装|围裙|职装", full_low):
        _add(outfits, "职业工装与制服")
    if re.search(r"armor|magical_girl|wedding_dress|evening_gown|knight|战甲|礼服|魔法少女", full_low):
        _add(outfits, "幻想战甲与魔法礼服")
    if re.search(r"idol|stage|sportswear|jersey|track_jacket|舞台|演出服|运动", full_low):
        _add(outfits, "运动休闲与舞台演出服")
    if re.search(r"hood|cloak|cape|mask|disguise|兜帽|斗篷|伪装|口罩", full_low):
        _add(outfits, "伪装兜帽与斗篷")
    if re.search(r"battle_damage|wet_clothes|rain|torn_cape|战损|淋湿", full_low):
        _add(outfits, "环境变化与战损态")
    if not outfits:
        _add(outfits, "日常常服")

    # ---------- F4: setting ----------
    if re.search(r"fireworks|new_year|cherry_blossoms|snow|autumn|festival|烟花|樱花|雪|节日|祭典", full_low):
        _add(settings, "节日烟花与季节景")
    if re.search(r"tatami|japanese_room|shoji|garden|onsen|waterside|rainy_window|和室|庭院|水景|温泉", full_low):
        _add(settings, "和室庭院与水景")
    if re.search(r"alley|street|cityscape|night|neon|train|rooftop|sunset|街景|小巷|夜色|天台|黄昏", full_low):
        _add(settings, "城市街景与夜色")
    if re.search(r"dungeon|ruins|dark_room|magic_circle|starry_sky|forest|奇幻|秘境|遗迹|暗调", full_low):
        _add(settings, "奇幻秘境与暗调空间")
    if re.search(r"simple_background|white_background|gradient_background|spotlight|poster|纯色|海报|光效背景", full_low):
        _add(settings, "纯色海报与光效背景")
    if not settings:
        _add(settings, "日常室内")

    # ---------- F5: layout ----------
    if re.search(r"2koma|2_panel|two_panel|side-by-side|split_screen|对半|双格", full_low):
        _add(layouts, "2koma")
    if re.search(r"3koma|3_panel|three_panel|三格", full_low):
        _add(layouts, "3koma")
    if re.search(r"4koma|4_panel|four_panel|四格", full_low):
        _add(layouts, "4koma")
    if re.search(r"inset_panel|inset|cutaway|mini_panel|小窗|插格", full_low):
        _add(layouts, "小窗特写")
    if re.search(r"borderless|pop_out|overlap|无框|破框", full_low):
        _add(layouts, "无框重叠")
    if re.search(r"head_out_of_frame|cropped_head|切头", full_low):
        _add(layouts, "切头推近")
    if re.search(r"symmetrical|symmetry|mirror|对称|镜像", full_low):
        _add(layouts, "镜像对称")
    if not layouts:
        _add(layouts, "单格")

    return {
        "subject": subjects[:2],
        "action": actions[:3],
        "outfit": outfits[:2],
        "setting": settings[:2],
        "layout": layouts[:2],
    }

import ast
import json
import re
from typing import Any, List, Tuple
import pandas as pd
import toutiao_weekly_planner as base
import toutiao_research_config as cfg

import os
import difflib

print("### LOADED WEEKLY PLANNER V4 PATCH ###")
print("### FILE:", __file__)
print("### CWD:", os.getcwd())

# 在 v4 基础上修复两个问题：
# 1) 飞书富文本字段被字符串化后，theme_main/theme_sub 变成 "[{'text': ...}]" 这类脏值
# 2) 研究卡校验过严，导致核心判断 / research_question 连续失败直接终止流程

RESEARCH_LENSES = cfg.RESEARCH_LENSES_V4

THEME_OBJECT_BANK = {
    "AI芯片/算力/数据中心": [
        "国产芯片适配链", "推理服务器上量", "电力与机房承载", "定制芯片与通用GPU", "数据中心回本周期",
        "液冷与机柜密度", "EDA与开发工具链", "芯片封装与互连", "推理成本结构", "芯片交付与验收",
    ],
    "Agent/自动化/企业入口": [
        "企业权限体系", "工作流接入成本", "Agent责任归属", "企业知识库治理", "半自动审批",
        "组织放权边界", "内部审计与留痕", "流程例外处理", "垂直场景交付", "多Agent协作",
    ],
    "岗位/就业/组织变化": [
        "初级白领任务包", "供应链管理岗位", "客服与支持岗", "法务与审阅工作", "运营与分析岗",
        "基层管理岗位", "招聘标准变化", "培训与再配置", "项目经理工作包", "销售支持岗位",
    ],
    "美国AI情报体系": [
        "政府采购链条", "开源情报自动化", "军民技术边界", "国防预算流向", "情报系统云化",
        "安全供应商绑定", "推理部署到前线", "AI进入决策支持", "出口管制与情报协同", "承包商生态",
    ],
    "开源/商业化/平台竞争": [
        "开源底座与应用估值倒挂", "平台分发权", "开发者默认路径", "闭源高端产品线", "低价模型冲击",
        "接口控制权", "API计费结构", "生态二次开发", "利润留存", "模型蒸馏链",
    ],
    "其他": [
        "基础设施回报率", "技术扩散路径", "产业协同成本", "资源组织能力", "行业分工重排",
        "标准制定权", "项目制交付",
    ],
}

TITLE_STYLES = [
    {"name": x["name"], "hint": x["rule"] + "；示例：" + " / ".join(x["examples"][:2])}
    for x in cfg.TITLE_WHITELIST_PATTERNS
]

ARTICLE_STRUCTURES = [
    {"name": "现实场景→机制拆解→影响分层→边界条件", "hint": "适合大多数研究型短文"},
    {"name": "表面现象→隐藏卡点→链条传导→结论收束", "hint": "适合产业链与工程化问题"},
    {"name": "对象切入→成本结构→赢家与输家→长期影响", "hint": "适合商业闭环与价值捕获"},
    {"name": "行业误解→真实约束→案例说明→判断落点", "hint": "适合反直觉判断类"},
    {"name": "岗位任务包→被替换部分→被抬高部分→能力重构", "hint": "适合岗位重构类"},
    {"name": "国家/公司动作→执行链条→资源组织→结果差异", "hint": "适合制度执行与组织能力类"},
    {"name": "供给扩张→需求门槛→交付难点→回本逻辑", "hint": "适合资本开支与供需错配类"},
]

EVIDENCE_STYLES = ["数据对比", "案例拆解", "链条分析", "成本测算", "岗位任务包", "政策执行链"]

BANNED_TITLE_PHRASES = cfg.TITLE_BLACKLIST_PREFIXES + cfg.TITLE_BLACKLIST_PHRASES
BANNED_ANGLE_PHRASES = cfg.ANGLE_BLACKLIST_PHRASES
GENERIC_MUST_INCLUDE = cfg.GENERIC_MUST_INCLUDE
VALID_THEMES = [
    "AI芯片/算力/数据中心",
    "Agent/自动化/企业入口",
    "岗位/就业/组织变化",
    "美国AI情报体系",
    "开源/商业化/平台竞争",
    "其他",
]

_ORIG_CLEAN_DF = base.clean_dataframe
_ORIG_ANALYZE = base.analyze_topic_system


def _feishu_textify(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        parts = []
        for item in value:
            txt = _feishu_textify(item)
            if txt:
                parts.append(txt)
        return " ".join(parts).strip()
    if isinstance(value, dict):
        if isinstance(value.get("text"), str):
            return value.get("text", "").strip()
        if isinstance(value.get("name"), str):
            return value.get("name", "").strip()
        if isinstance(value.get("value"), str):
            return value.get("value", "").strip()
        parts = []
        for k in ["title", "content", "label"]:
            if isinstance(value.get(k), str) and value.get(k).strip():
                parts.append(value[k].strip())
        if parts:
            return " ".join(parts).strip()
        return ""
    s = str(value).strip()
    if not s:
        return ""
    if s.startswith("[") or s.startswith("{"):
        for parser in (json.loads, ast.literal_eval):
            try:
                obj = parser(s)
                txt = _feishu_textify(obj)
                if txt:
                    return txt
            except Exception:
                pass
    return s


def _normalize_theme_value(value: Any, title: str = "", content: str = "") -> str:
    s = _feishu_textify(value)
    s = s.strip()
    if s in VALID_THEMES:
        return s
    for theme in VALID_THEMES:
        if theme != "其他" and theme in s:
            return theme
    inferred = base.infer_theme(title, content)
    return inferred or "其他"


def _normalize_text_field(value: Any) -> str:
    return _feishu_textify(value).replace("\r", " ").strip()


def clean_dataframe(df):
    df = _ORIG_CLEAN_DF(df)
    text_cols = [
        base.FIELDS["title"], base.FIELDS["content"], base.FIELDS["draft_title"],
        base.FIELDS["core_angle"], base.FIELDS["review_feedback"],
        base.FIELDS["good_points"], base.FIELDS["revision_advice"], base.FIELDS["theme_sub"],
    ]
    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].apply(_normalize_text_field)

    if base.FIELDS["theme_main"] in df.columns:
        df[base.FIELDS["theme_main"]] = df.apply(
            lambda r: _normalize_theme_value(
                r.get(base.FIELDS["theme_main"], ""),
                r.get(base.FIELDS["title"], ""),
                r.get(base.FIELDS["content"], ""),
            ),
            axis=1,
        )
    return df


def analyze_topic_system(df):
    df = df.copy()
    df = clean_dataframe(df)
    analysis = _ORIG_ANALYZE(df)
    top_themes = []
    for x in analysis.get("top_themes", []):
        nx = _normalize_theme_value(x)
        if nx and nx not in top_themes:
            top_themes.append(nx)
    for fallback in VALID_THEMES:
        if fallback != "其他" and fallback not in top_themes:
            top_themes.append(fallback)
    analysis["top_themes"] = top_themes[:5]
    return analysis


base.clean_dataframe = clean_dataframe
base.analyze_topic_system = analyze_topic_system


def _similar(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, base.normalize_text_for_compare(a), base.normalize_text_for_compare(b)).ratio()


def _pick_theme_order(analysis: dict) -> List[str]:
    themes = [_normalize_theme_value(x) for x in analysis.get("top_themes", [])]
    themes = [x for x in themes if x and x != "其他"]
    seed = [
        "AI芯片/算力/数据中心",
        "开源/商业化/平台竞争",
        "Agent/自动化/企业入口",
        "岗位/就业/组织变化",
        "美国AI情报体系",
    ]
    order = []
    for x in themes + seed:
        if x not in order:
            order.append(x)
    while len(order) < 5:
        order.append("其他")
    return order


def _pick_question_slot(idx: int) -> str:
    return cfg.QUESTION_SLOT_BANK[idx % len(cfg.QUESTION_SLOT_BANK)]


def _build_question(primary_object: str, idx: int) -> str:
    template = cfg.RESEARCH_QUESTION_PATTERNS[idx % len(cfg.RESEARCH_QUESTION_PATTERNS)]
    return template.format(obj=primary_object, slot=_pick_question_slot(idx))


def _pick_opening_hook(idx: int, primary_object: str) -> str:
    base_hint = cfg.OPENING_HOOK_WHITELIST[idx % len(cfg.OPENING_HOOK_WHITELIST)]
    return f"围绕{primary_object}，{base_hint}"


def make_weekly_topic_plan(analysis: dict) -> list[dict]:
    themes = _pick_theme_order(analysis)
    lens_order = [x["name"] for x in RESEARCH_LENSES[:7]]
    cards = []
    for idx in range(7):
        theme = themes[idx % min(len(themes), 5)]
        lens = next(x for x in RESEARCH_LENSES if x["name"] == lens_order[idx])
        style = TITLE_STYLES[idx % len(TITLE_STYLES)]
        structure = ARTICLE_STRUCTURES[idx % len(ARTICLE_STRUCTURES)]
        evidence_style = EVIDENCE_STYLES[idx % len(EVIDENCE_STYLES)]
        object_bank = THEME_OBJECT_BANK.get(theme, THEME_OBJECT_BANK["其他"])
        primary_object = object_bank[(idx * 2) % len(object_bank)]
        cards.append({
            "day": ["周一", "周二", "周三", "周四", "周五", "周六", "周日"][idx],
            "theme_main": theme,
            "theme_sub": lens["name"],
            "angle_hint": lens["hint"],
            "research_focus": lens["focus"],
            "primary_object": primary_object,
            "research_question_seed": _build_question(primary_object, idx),
            "opening_hook_seed": _pick_opening_hook(idx, primary_object),
            "title_style": style["name"],
            "title_style_hint": style["hint"],
            "article_structure": structure["name"],
            "structure_hint": structure["hint"],
            "evidence_style": evidence_style,
        })
    return cards


def build_plan_prompt(topic_item: dict, analysis: dict, used_titles: list[str], used_angles: list[str], used_objects: list[str], used_questions: list[str]) -> str:
    refs = analysis.get("reference_samples", [])[:3]
    history_titles = analysis.get("top_titles", [])[:18] + used_titles
    return f"""
你是“AI产业研究型头条号”的选题主编。你的任务不是追热点，而是规划一篇有独立研究内容的文章。

硬性要求：
1. 只生成选题卡，不写正文。
2. 本篇必须有清晰的主研究内容：一个具体对象 + 一个具体研究问题 + 一个明确机制。
3. 不要再重复那种“不是简单的/不是单纯的/真正挑战在哪里/一场深刻变革”式旧模板。
4. 本轮 7 篇要尽量覆盖不同研究维度、不同对象、不同标题风格、不同文章结构。
5. 标题必须具体，最好出现研究对象、环节、岗位层、链条或成本项。
6. 核心判断必须是完整句，要指出因果或机制，不能只是抽象口号。
7. must_include 要是可展开的子点，不能写“技术挑战/生态构建/产业升级”这种空词。
8. opening_hook 必须是现实场景、行业现象或典型误解，不能写空话。
9. 避开这些历史和本轮标题：{json.dumps(history_titles, ensure_ascii=False)}
10. 避开这些本轮已有核心判断：{json.dumps(used_angles, ensure_ascii=False)}
11. 避开这些本轮已用研究对象：{json.dumps(used_objects, ensure_ascii=False)}
12. 避开这些本轮已用研究问题：{json.dumps(used_questions, ensure_ascii=False)}
13. 参考这些高分样本的“具体对象+机制推进”写法，但不要复述：{json.dumps(refs, ensure_ascii=False)}
14. 优先使用这些研究型标题家族：{json.dumps(cfg.TITLE_WHITELIST_PATTERNS[:4], ensure_ascii=False)}
15. 禁止靠这些旧模板起标题或下判断：{json.dumps(cfg.TITLE_BLACKLIST_PREFIXES + cfg.TITLE_BLACKLIST_PHRASES[:8], ensure_ascii=False)}
16. 开头钩子优先参考：{json.dumps(cfg.OPENING_HOOK_WHITELIST, ensure_ascii=False)}
17. research_question 必须像问题句，可以写“为什么…”“哪一环…”“谁能…”“最后会…”“取决于什么…”。
18. 输出严格 JSON。

本次主题卡：
{json.dumps(topic_item, ensure_ascii=False)}

请输出：
{{
  "draft_title": "",
  "core_angle": "",
  "theme_main": "{topic_item['theme_main']}",
  "theme_sub": "{topic_item['theme_sub']}",
  "research_object": "",
  "research_question": "",
  "must_include": ["", "", ""],
  "opening_hook": "",
  "title_style": "{topic_item['title_style']}",
  "article_structure": "{topic_item['article_structure']}",
  "evidence_style": "{topic_item['evidence_style']}"
}}
""".strip()


def _validate_text_not_generic(s: str, min_len: int, field_name: str) -> Tuple[bool, str]:
    s = str(s or "").strip()
    if len(s) < min_len:
        return False, f"{field_name} 过空"
    return True, ""


def _looks_like_question(s: str) -> bool:
    s = str(s or "").strip()
    markers = ["为什么", "哪一环", "谁能", "最后会", "取决于", "如何", "是什么", "在哪"]
    return len(s) >= 10 and any(m in s for m in markers)


def _looks_like_angle(s: str) -> bool:
    s = str(s or "").strip()
    if len(s) < 12:
        return False
    markers = ["关键", "本质", "不是", "而是", "正在", "会", "将", "意味着", "决定", "取决于", "落在", "体现在"]
    return any(m in s for m in markers)


def _repair_card(card: dict, topic_item: dict) -> dict:
    repaired = dict(card)
    research_object = str(repaired.get("research_object") or topic_item.get("primary_object", "")).strip()
    if len(research_object) < 2:
        research_object = topic_item.get("primary_object", "")
    repaired["research_object"] = research_object

    research_question = str(repaired.get("research_question", "")).strip()
    if not _looks_like_question(research_question):
        research_question = topic_item.get("research_question_seed", "")
    repaired["research_question"] = research_question

    opening_hook = str(repaired.get("opening_hook", "")).strip()
    if len(opening_hook) < 10 or any(x in opening_hook for x in ["深刻变革", "时代浪潮", "重要意义"]):
        opening_hook = topic_item.get("opening_hook_seed", "")
    repaired["opening_hook"] = opening_hook

    must_include = [str(x).strip() for x in (repaired.get("must_include") or []) if str(x).strip()]
    fallback_points = [
        f"{research_object}在规模化阶段最容易卡住的执行环节",
        f"围绕{research_object}形成稳定交付所依赖的默认接口或标准",
        f"{research_object}在成本、验收或回本上的真实约束",
    ]
    cleaned = []
    for x in must_include + fallback_points:
        if len(cleaned) >= 3:
            break
        if len(x) >= 4 and not any(g in x for g in GENERIC_MUST_INCLUDE):
            cleaned.append(x)
    repaired["must_include"] = cleaned[:3]

    title = str(repaired.get("draft_title", "")).strip()
    if not title or any(p in title for p in BANNED_TITLE_PHRASES) or not any(k in title for k in cfg.CONCRETE_ANCHOR_WORDS):
        slot = _pick_question_slot(0)
        repaired["draft_title"] = f"{research_object}要真正跑起来，最后卡的往往不是技术，而是{slot}"

    angle = str(repaired.get("core_angle", "")).strip()
    if not _looks_like_angle(angle) or any(x in angle for x in BANNED_ANGLE_PHRASES):
        slot = _pick_question_slot(0)
        repaired["core_angle"] = f"{research_object}要形成可复制的竞争力，关键不只在性能，而在{slot}能否被组织成稳定的交付能力。"

    repaired["theme_main"] = _normalize_theme_value(repaired.get("theme_main") or topic_item.get("theme_main", ""))
    repaired["theme_sub"] = str(repaired.get("theme_sub") or topic_item.get("theme_sub", "")).strip()
    repaired["title_style"] = str(repaired.get("title_style") or topic_item.get("title_style", "")).strip()
    repaired["article_structure"] = str(repaired.get("article_structure") or topic_item.get("article_structure", "")).strip()
    repaired["evidence_style"] = str(repaired.get("evidence_style") or topic_item.get("evidence_style", "")).strip()
    return repaired


def _validate_research_card(card: dict, used_titles: list[str], used_angles: list[str], used_objects: list[str], used_questions: list[str], existing_cards: list[dict], history_titles: list[str]) -> Tuple[bool, str]:
    title = str(card.get("draft_title", "")).strip()
    angle = str(card.get("core_angle", "")).strip()
    research_object = str(card.get("research_object", "")).strip()
    research_question = str(card.get("research_question", "")).strip()
    opening_hook = str(card.get("opening_hook", "")).strip()
    must_include = [str(x).strip() for x in (card.get("must_include") or []) if str(x).strip()]
    title_style = str(card.get("title_style", "")).strip()
    article_structure = str(card.get("article_structure", "")).strip()

    ok, reason = base.is_valid_title(title)
    if not ok:
        return False, reason
    if any(x in title for x in BANNED_TITLE_PHRASES):
        return False, "标题模板过旧"
    if title.count("：") >= 2 or title.count(":") >= 2:
        return False, "标题层次过多"
    if not any(k in title for k in [research_object[:2], *cfg.CONCRETE_ANCHOR_WORDS, "为什么", "从", "谁"]):
        return False, "标题不够具体"

    ok, reason = _validate_text_not_generic(research_object, 4, "research_object")
    if not ok:
        return False, reason
    ok, reason = _validate_text_not_generic(research_question, 10, "research_question")
    if not ok:
        return False, reason
    if not _looks_like_question(research_question):
        return False, "research_question 不像研究问题"
    ok, reason = _validate_text_not_generic(opening_hook, 10, "opening_hook")
    if not ok:
        return False, reason
    if any(x in opening_hook for x in ["深刻变革", "时代浪潮", "重要意义", "不容忽视"]):
        return False, "opening_hook 过泛"

    if not _looks_like_angle(angle):
        return False, "core_angle 不像明确判断句"
    generic, reason = base.is_generic_angle(angle)
    if generic:
        return False, reason
    if any(x in angle for x in BANNED_ANGLE_PHRASES):
        return False, "核心判断过旧"

    if len(must_include) < 3:
        return False, "must_include 不足 3 个"
    for item in must_include:
        if len(item) < 4:
            return False, "must_include 过短"
        if any(g in item for g in GENERIC_MUST_INCLUDE):
            return False, f"must_include 过泛：{item}"

    for old in used_titles + history_titles:
        if _similar(title, old) >= 0.80:
            return False, f"标题过近：{old}"
    for old in used_angles:
        if _similar(angle, old) >= 0.74:
            return False, f"核心判断过近：{old}"
    for old in used_objects:
        if _similar(research_object, old) >= 0.82:
            return False, f"研究对象过近：{old}"
    for old in used_questions:
        if _similar(research_question, old) >= 0.76:
            return False, f"研究问题过近：{old}"

    same_style = [x for x in existing_cards if x.get("title_style") == title_style]
    if len(same_style) >= 2:
        return False, f"标题风格重复过多：{title_style}"
    same_structure = [x for x in existing_cards if x.get("article_structure") == article_structure]
    if len(same_structure) >= 2:
        return False, f"文章结构重复过多：{article_structure}"

    return True, ""


def generate_weekly_plan_cards(analysis: dict) -> list[dict]:
    topic_plan = make_weekly_topic_plan(analysis)
    planned_dates = base.next_week_dates()
    cards = []
    used_titles = []
    used_angles = []
    used_objects = []
    used_questions = []
    history_titles = analysis.get("top_titles", [])[:30]

    for i, item in enumerate(topic_plan):
        system_prompt = "你是AI产业研究型头条号的选题编辑，擅长做不追当天热点但研究内容有区分度的选题。"
        last_reason = ""
        success = False
        best_card = None

        for attempt in range(6):
            user_prompt = build_plan_prompt(item, analysis, used_titles, used_angles, used_objects, used_questions)
            if last_reason:
                user_prompt += f"\n\n上一版不合格，原因：{last_reason}。请明确换一个主研究内容。"
            plan = base.llm_json(system_prompt, user_prompt, max_tokens=1400)
            if not isinstance(plan, dict):
                last_reason = f"返回异常类型: {type(plan)}"
                continue
            raw_card = {
                "planned_publish_date": planned_dates[i],
                "theme_main": str(plan.get("theme_main") or item["theme_main"]).strip(),
                "theme_sub": str(plan.get("theme_sub") or item["theme_sub"]).strip(),
                "draft_title": str(plan.get("draft_title", "")).strip(),
                "core_angle": str(plan.get("core_angle", "")).strip(),
                "research_object": str(plan.get("research_object") or item.get("primary_object", "")).strip(),
                "research_question": str(plan.get("research_question") or item.get("research_question_seed", "")).strip(),
                "must_include": [str(x).strip() for x in (plan.get("must_include") or []) if str(x).strip()],
                "opening_hook": str(plan.get("opening_hook") or item.get("opening_hook_seed", "")).strip(),
                "title_style": str(plan.get("title_style") or item.get("title_style", "")).strip(),
                "article_structure": str(plan.get("article_structure") or item.get("article_structure", "")).strip(),
                "evidence_style": str(plan.get("evidence_style") or item.get("evidence_style", "")).strip(),
            }
            card = _repair_card(raw_card, item)
            best_card = card
            ok, reason = _validate_research_card(card, used_titles, used_angles, used_objects, used_questions, cards, history_titles)
            if not ok:
                last_reason = reason
                base.log(f"第{i+1}条选题第{attempt+1}次重试：{reason}")
                continue
            cards.append(card)
            used_titles.append(card["draft_title"])
            used_angles.append(card["core_angle"])
            used_objects.append(card["research_object"])
            used_questions.append(card["research_question"])
            success = True
            break

        if not success:
            if best_card is None:
                best_card = _repair_card({
                    "planned_publish_date": planned_dates[i],
                    "theme_main": item["theme_main"],
                    "theme_sub": item["theme_sub"],
                    "research_object": item.get("primary_object", ""),
                    "research_question": item.get("research_question_seed", ""),
                    "opening_hook": item.get("opening_hook_seed", ""),
                    "must_include": [],
                    "title_style": item.get("title_style", ""),
                    "article_structure": item.get("article_structure", ""),
                    "evidence_style": item.get("evidence_style", ""),
                }, item)
            # 最后兜底：只要和本轮已有内容不冲突，就收下，避免整个 workflow 失败
            fallback = best_card
            suffix = 1
            while any(_similar(fallback["draft_title"], x) >= 0.80 for x in used_titles + history_titles):
                suffix += 1
                fallback["draft_title"] = f"{fallback['research_object']}真正卡住上量的，往往是第{suffix}个被忽略的环节"
            while any(_similar(fallback["research_question"], x) >= 0.76 for x in used_questions):
                suffix += 1
                fallback["research_question"] = f"为什么{fallback['research_object']}走到规模化阶段，最后会被第{suffix}层执行链拖慢"
            cards.append(fallback)
            used_titles.append(fallback["draft_title"])
            used_angles.append(fallback["core_angle"])
            used_objects.append(fallback["research_object"])
            used_questions.append(fallback["research_question"])
            base.log(f"第{i+1}条选题启用兜底卡片：{fallback['draft_title']}")

    return cards


def write_plan_cards_to_bitable(cards: list[dict]):
    if not cards:
        base.log("没有新的周计划需要写入")
        return
    batch_week = base.get_week_label()
    records = []
    for card in cards:
        research_meta = {
            "research_object": card.get("research_object", ""),
            "research_question": card.get("research_question", ""),
            "must_include": card.get("must_include", []),
            "opening_hook": card.get("opening_hook", ""),
            "title_style": card.get("title_style", ""),
            "article_structure": card.get("article_structure", ""),
            "evidence_style": card.get("evidence_style", ""),
        }
        fields = {
            base.FIELDS["title"]: "",
            base.FIELDS["content"]: "",
            base.FIELDS["theme_main"]: card["theme_main"],
            base.FIELDS["theme_sub"]: card["theme_sub"],
            base.FIELDS["draft_title"]: card["draft_title"],
            base.FIELDS["core_angle"]: card["core_angle"],
            base.FIELDS["review_feedback"]: json.dumps(research_meta, ensure_ascii=False),
            base.FIELDS["good_points"]: "；".join(card.get("must_include", [])[:3]),
            base.FIELDS["revision_advice"]: card.get("opening_hook", ""),
            base.FIELDS["is_generated"]: False,
            base.FIELDS["batch_week"]: batch_week,
            base.FIELDS["plan_batch_week"]: batch_week,
            base.FIELDS["planned_publish_date"]: card["planned_publish_date"],
            base.FIELDS["plan_status"]: "待生成",
            base.FIELDS["validation_status"]: "待生成",
            base.FIELDS["duplicate_with"]: "",
            base.FIELDS["review_status"]: "待生成",
            base.FIELDS["publish_time"]: "",
            base.FIELDS["is_published"]: False,
            base.FIELDS["generate_fail_reason"]: "",
        }
        records.append(fields)
    base.batch_create_records(records)
    base.log(f"已写入周计划 {len(records)} 条")


def push_plan_summary_to_feishu(cards: list[dict]):
    if not cards:
        return
    lines = ["【下周头条选题计划 v4.1】", ""]
    for i, card in enumerate(cards, 1):
        lines.append(f"{i}. {card['planned_publish_date']}｜{card['draft_title']}")
        lines.append(f"   主题：{card['theme_main']} / {card['theme_sub']}")
        lines.append(f"   对象：{card['research_object']}")
        lines.append(f"   问题：{card['research_question']}")
        lines.append(f"   结构：{card['article_structure']}")
        lines.append(f"   核心：{card['core_angle']}")
    base.push_to_feishu("\n".join(lines))

def filter_existing_plans(cards: list[dict], history_df: pd.DataFrame) -> list[dict]:
    history_df = history_df.copy()

    # 只保留“已发布”的日期，避免重复占位
    published_dates = set(
        history_df.loc[
            history_df[base.FIELDS["is_published"]] == True,
            base.FIELDS["planned_publish_date"]
        ].astype(str).str.strip().tolist()
    )

    # 未发布的旧计划，允许重做
    new_cards = []
    for card in cards:
        date_str = str(card["planned_publish_date"]).strip()
        if date_str in published_dates:
            base.log(f"跳过已发布日期：{date_str}")
            continue
        new_cards.append(card)

    return new_cards

def run_weekly_planner() -> list[dict]:
    df = base.load_bitable_records()
    df = clean_dataframe(df)
    df = base.build_score(df)
    analysis = analyze_topic_system(df)
    base.log(f"高表现主题：{analysis['top_themes']}")
    cards = generate_weekly_plan_cards(analysis)
    cards = base.filter_existing_plans(cards, df)
    write_plan_cards_to_bitable(cards)
    push_plan_summary_to_feishu(cards)
    return cards


if __name__ == "__main__":
    result = run_weekly_planner()
    print(json.dumps(result, ensure_ascii=False, indent=2))

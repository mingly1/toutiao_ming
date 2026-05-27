import ast
import json
import difflib
import re
from typing import Any

import toutiao_daily_writer as base
import toutiao_research_config as cfg

print("### LOADED DAILY WRITER V4 PATCH ###")
print("### FILE:", __file__)

VALID_THEMES = [
    "AI芯片/算力/数据中心",
    "Agent/自动化/企业入口",
    "岗位/就业/组织变化",
    "美国AI情报体系",
    "开源/商业化/平台竞争",
    "其他",
]

OVERUSED_TITLE_PREFIXES = cfg.TITLE_BLACKLIST_PREFIXES
OVERUSED_BODY_PHRASES = cfg.BODY_BLACKLIST_PHRASES
ABSTRACT_BODY_WORDS = cfg.ABSTRACT_BODY_WORDS

_ORIG_CLEAN_DF = base.clean_dataframe
_ORIG_ANALYZE = base.analyze_topic_system


def _feishu_textify(value: Any) -> str:
    if value is None:
        return ""

    if isinstance(value, list):
        parts = []
        for x in value:
            txt = _feishu_textify(x)
            if txt:
                parts.append(txt)
        return " ".join(parts).strip()

    if isinstance(value, dict):
        for k in ["text", "name", "value", "title", "content", "label"]:
            if isinstance(value.get(k), str) and value.get(k).strip():
                return value[k].strip()
        return ""

    s = str(value).strip()
    if not s:
        return ""

    if s.startswith("[") or s.startswith("{"):
        for parser in (json.loads, ast.literal_eval):
            try:
                return _feishu_textify(parser(s))
            except Exception:
                pass

    return s


def _normalize_theme_value(value: Any, title: str = "", content: str = "") -> str:
    s = _feishu_textify(value).strip()
    if s in VALID_THEMES:
        return s
    for theme in VALID_THEMES:
        if theme != "其他" and theme in s:
            return theme
    return base.infer_theme(title, content) or "其他"


def clean_dataframe(df):
    df = _ORIG_CLEAN_DF(df)

    for col in [
        base.FIELDS["title"],
        base.FIELDS["content"],
        base.FIELDS["draft_title"],
        base.FIELDS["core_angle"],
        base.FIELDS["review_feedback"],
        base.FIELDS["revision_advice"],
        base.FIELDS["theme_sub"],
    ]:
        if col in df.columns:
            df[col] = df[col].apply(_feishu_textify)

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
    df = clean_dataframe(df.copy())
    analysis = _ORIG_ANALYZE(df)

    cleaned = []
    for x in analysis.get("top_themes", []):
        nx = _normalize_theme_value(x)
        if nx and nx not in cleaned:
            cleaned.append(nx)

    analysis["top_themes"] = cleaned[:5]
    return analysis


def _parse_research_meta(text: str) -> dict:
    s = str(text or "").strip()
    if not s:
        return {}
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    return {"raw": s}


def build_note_prompt(topic_item: dict, analysis: dict) -> str:
    research_meta = _parse_research_meta(topic_item.get("research_meta", ""))

    must_include = research_meta.get("must_include", []) or []
    opening_hook = research_meta.get("opening_hook", "") or topic_item.get("opening_hook", "")
    research_object = research_meta.get("research_object", "")
    research_question = research_meta.get("research_question", "")
    title_style = research_meta.get("title_style", "")
    article_structure = research_meta.get("article_structure", "")
    evidence_style = research_meta.get("evidence_style", "")
    top_titles = analysis.get("top_titles", [])[:20]

    return f"""
你是“AI产业研究型头条号”的作者。请围绕给定选题，写一篇适合今日头条发布的研究型短文。

写作目标：
- 不追当天热点，但要让读者觉得有对象、有机制、有新信息。
- 每篇都像在回答一个具体研究问题，而不是重复输出同一种模板。

硬性要求：
1. 700-1050 字。
2. 开头 2 句内必须点明现实场景、行业现象或常见误解，再给出核心判断。
3. 正文要严格围绕这个研究对象：{research_object}
4. 正文要回答这个研究问题：{research_question}
5. 必须围绕这个核心判断展开：{topic_item['core_angle']}
6. 必须尽量展开这些子点中的 3 个：{json.dumps(must_include, ensure_ascii=False)}
7. 文章结构采用：{article_structure}
8. 标题风格参考：{title_style}
9. 证据组织方式优先用：{evidence_style}
10. 可以参考这个开头方向：{opening_hook}
11. 可参考这个标题，但允许优化：{topic_item['draft_title']}
12. 避免与这些历史标题撞型：{json.dumps(top_titles, ensure_ascii=False)}
13. 禁止出现这些陈词滥调：{json.dumps(OVERUSED_BODY_PHRASES, ensure_ascii=False)}
14. 标题不要以这些旧起手开头：{json.dumps(OVERUSED_TITLE_PREFIXES, ensure_ascii=False)}
15. 优先靠近这些研究标题家族：{json.dumps(cfg.TITLE_WHITELIST_PATTERNS[:4], ensure_ascii=False)}
16. 开头钩子最好像这样：{json.dumps(cfg.OPENING_HOOK_WHITELIST, ensure_ascii=False)}
17. 不要大量使用“首先/其次/再者/总之”这种教科书连接词。
18. 每段都要推进一个新信息点，不能反复同义改写。
19. 只输出严格 JSON。

本次选题：
{json.dumps(topic_item, ensure_ascii=False)}

请输出：
{{
  "title": "",
  "content": "",
  "theme_main": "{topic_item['theme_main']}",
  "theme_sub": "{topic_item['theme_sub']}",
  "core_angle": "{topic_item['core_angle']}"
}}
""".strip()


def build_note_prompt_compact(topic_item: dict, analysis: dict) -> str:
    research_meta = _parse_research_meta(topic_item.get("research_meta", ""))

    return f"""
你是AI产业研究型头条号作者。
请写一篇 700-950 字的研究型短文。

要求：
1. 先写现实场景或误解，再给判断。
2. 不要复述新闻。
3. 研究对象：{research_meta.get('research_object', '')}
4. 研究问题：{research_meta.get('research_question', '')}
5. 结构：{research_meta.get('article_structure', '')}
6. 尽量展开 3 个具体子点：{json.dumps(research_meta.get('must_include', [])[:3], ensure_ascii=False)}
7. 避免撞这些历史标题：{json.dumps(analysis.get('top_titles', [])[:12], ensure_ascii=False)}
8. 优先参考研究标题白名单，不要落回旧模板。
9. 禁止使用教科书套话和过旧标题模板。
10. 只输出合法 JSON。

输出：
{{
  "title": "",
  "content": "",
  "theme_main": "{topic_item['theme_main']}",
  "theme_sub": "{topic_item['theme_sub']}",
  "core_angle": "{topic_item['core_angle']}"
}}
""".strip()


def _text_similarity(a: str, b: str) -> float:
    a = base.normalize_text(a)
    b = base.normalize_text(b)
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a[:500], b[:500]).ratio()


def _split_paragraphs(content: str):
    return [p.strip() for p in re.split(r"\n+", str(content or "")) if p.strip()]


def validate_one_note(note: dict, history_df, record_id: str) -> dict:
    note = dict(note)

    title = str(note.get("title", "")).strip()
    content = str(note.get("content", "")).strip()

    if not title or len(title) < 8:
        note["validation_status"] = "标题过短"
        note["duplicate_with"] = ""
        return note

    if not content or len(content) < 420:
        note["validation_status"] = "正文过短"
        note["duplicate_with"] = ""
        return note

    note["validation_status"] = "通过"
    note["duplicate_with"] = ""

    paragraphs = _split_paragraphs(content)

    if any(title.startswith(x) for x in OVERUSED_TITLE_PREFIXES):
        note["validation_status"] = "标题模板过旧"
        return note

    if len(title) < 10 or not any(k in title for k in cfg.CONCRETE_ANCHOR_WORDS):
        note["validation_status"] = "标题不够具体"
        return note

    if any(p in title for p in cfg.TITLE_BLACKLIST_PHRASES):
        note["validation_status"] = "标题模板过旧"
        return note

    body_hit = sum(1 for x in OVERUSED_BODY_PHRASES if x in content)
    if body_hit >= 3:
        note["validation_status"] = "正文套话过多"
        return note

    abstract_hit = sum(content.count(x) for x in ABSTRACT_BODY_WORDS)
    if abstract_hit >= 4:
        note["validation_status"] = "抽象词过多"
        return note

    if content.count("不是") >= 4 and content.count("而是") >= 3:
        note["validation_status"] = "反转句式过密"
        return note

    history_without_self = history_df[history_df["_record_id"] != record_id].copy()
    for _, row in history_without_self.iterrows():
        old = str(row.get(base.FIELDS["content"], ""))
        if old and _text_similarity(content[:180], old[:180]) >= 0.82:
            note["validation_status"] = "开头重复"
            note["duplicate_with"] = str(row.get(base.FIELDS["title"], ""))
            return note

    if content.count("首先") >= 1 and content.count("其次") >= 1 and (content.count("再者") >= 1 or content.count("最后") >= 1):
        note["validation_status"] = "结构过于模板化"
        return note

    starts = []
    for p in paragraphs:
        starts.append(re.sub(r"\s+", "", p[:14]))

    if len(starts) >= 4 and len(set(starts)) <= len(starts) - 2:
        note["validation_status"] = "段落推进重复"
        return note

    for i in range(len(paragraphs)):
        for j in range(i + 1, len(paragraphs)):
            if _text_similarity(paragraphs[i], paragraphs[j]) >= 0.74:
                note["validation_status"] = "段落内容重复"
                return note

    mechanism_words = ["成本", "交付", "接口", "部署", "工具链", "权限", "回本", "定价", "产能", "验收", "流程", "岗位", "任务"]
    if sum(1 for w in mechanism_words if w in content) < 3:
        note["validation_status"] = "机制展开不足"
        return note

    return note


def generate_one_note(topic_item: dict, analysis: dict) -> dict:
    system_prompt = "你是AI产业研究型头条号作者，擅长把一个具体对象写成一篇有机制、有分层、有边界的研究型短文。"

    prompts = [
        build_note_prompt(topic_item, analysis),
        build_note_prompt_compact(topic_item, analysis),
        build_note_prompt_compact(topic_item, analysis)
        + "\n\n补充要求：正文必须写满 700-1000 字，至少 5 段，每段都要推进新信息，不能只写概念判断，不能少于 420 个汉字字符。"
    ]

    last_err = None
    note = None

    for idx, prompt in enumerate(prompts, 1):
        try:
            max_tokens = 2600 if idx == 1 else 2200
            note = base.llm_json(system_prompt, prompt, max_tokens=max_tokens)

            if not isinstance(note, dict):
                last_err = ValueError(f"模型返回类型异常: {type(note)}")
                base.log(f"第{idx}次生成失败：返回类型异常 {type(note)}")
                continue

            note["planned_publish_date"] = topic_item["planned_publish_date"]
            note["theme_main"] = note.get("theme_main") or topic_item["theme_main"]
            note["theme_sub"] = note.get("theme_sub") or topic_item["theme_sub"]
            note["core_angle"] = note.get("core_angle") or topic_item["core_angle"]

            content = str(note.get("content", "")).strip()
            title = str(note.get("title", "")).strip()

            base.log(f"第{idx}次生成完成：标题长度={len(title)}，正文长度={len(content)}")

            if len(content) >= 500 and len(title) >= 8:
                return note

            last_err = RuntimeError(f"生成内容过短：title={len(title)}, content={len(content)}")
            base.log(f"第{idx}次生成过短，继续重试")
        except Exception as e:
            last_err = e
            base.log(f"第{idx}次生成失败：{e}")

    if note is not None:
        return note

    raise last_err or RuntimeError("生成失败")


def run_daily_generation():
    df = base.load_bitable_records()
    df = clean_dataframe(df)
    scored_df = base.build_score(df.copy())
    analysis = analyze_topic_system(scored_df)

    target = base.find_today_plan(df)
    if target is None:
        base.log("今天没有待生成选题")
        return None

    topic_item = {
        "record_id": target["_record_id"],
        "planned_publish_date": str(target[base.FIELDS["planned_publish_date"]]).strip(),
        "theme_main": str(target[base.FIELDS["theme_main"]]).strip(),
        "theme_sub": str(target[base.FIELDS["theme_sub"]]).strip(),
        "draft_title": str(target[base.FIELDS["draft_title"]]).strip(),
        "core_angle": str(target[base.FIELDS["core_angle"]]).strip(),
        "research_meta": str(target.get(base.FIELDS["review_feedback"], "")).strip(),
        "opening_hook": str(target.get(base.FIELDS["revision_advice"], "")).strip(),
    }

    base.log(f"开始生成：{topic_item['planned_publish_date']}｜{topic_item['draft_title']}")

    try:
        note = generate_one_note(topic_item, analysis)
        note = validate_one_note(note, df, topic_item["record_id"])

        if note["validation_status"] != "通过":
            reason = f"{note['validation_status']} | {note.get('duplicate_with', '')}"
            base.mark_generation_failed(topic_item["record_id"], reason)
            raise RuntimeError(f"校验未通过：{reason}")

        base.write_generated_note(topic_item["record_id"], note)
        base.push_note_summary_to_feishu(note)
        return note

    except Exception as e:
        base.mark_generation_failed(topic_item["record_id"], str(e))
        raise


# 覆盖 base 的相关函数
base.clean_dataframe = clean_dataframe
base.analyze_topic_system = analyze_topic_system
base.build_note_prompt = build_note_prompt
base.build_note_prompt_compact = build_note_prompt_compact
base.validate_one_note = validate_one_note
base.generate_one_note = generate_one_note
base.run_daily_generation = run_daily_generation


if __name__ == "__main__":
    result = base.run_daily_generation()
    print(json.dumps(result, ensure_ascii=False, indent=2) if result else "null")

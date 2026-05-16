import json
import difflib
import re

import toutiao_daily_writer as base
import toutiao_research_config as cfg

OVERUSED_TITLE_PREFIXES = cfg.TITLE_BLACKLIST_PREFIXES
OVERUSED_BODY_PHRASES = cfg.BODY_BLACKLIST_PHRASES
ABSTRACT_BODY_WORDS = cfg.ABSTRACT_BODY_WORDS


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
6. 文中至少展开这些子点中的 3 个：{json.dumps(must_include, ensure_ascii=False)}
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
3. 研究对象：{research_meta.get('research_object','')}
4. 研究问题：{research_meta.get('research_question','')}
5. 结构：{research_meta.get('article_structure','')}
6. 至少展开 3 个具体子点：{json.dumps(research_meta.get('must_include', [])[:3], ensure_ascii=False)}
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
    note = base.validate_one_note(note, history_df, record_id)
    if note.get("validation_status") != "通过":
        return note

    title = str(note.get("title", "")).strip()
    content = str(note.get("content", "")).strip()
    paragraphs = _split_paragraphs(content)

    if any(title.startswith(x) for x in OVERUSED_TITLE_PREFIXES):
        note["validation_status"] = "标题模板过旧"
        return note

    # 标题过泛：没有常见具体名词或研究对象特征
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

    # 历史开头重复
    history_without_self = history_df[history_df["_record_id"] != record_id].copy()
    for _, row in history_without_self.iterrows():
        old = str(row.get(base.FIELDS["content"], ""))
        if old and _text_similarity(content[:180], old[:180]) >= 0.82:
            note["validation_status"] = "开头重复"
            note["duplicate_with"] = str(row.get(base.FIELDS["title"], ""))
            return note

    # 结构太像教科书
    if content.count("首先") >= 1 and content.count("其次") >= 1 and (content.count("再者") >= 1 or content.count("最后") >= 1):
        note["validation_status"] = "结构过于模板化"
        return note

    # 段首重复，说明推进感差
    starts = []
    for p in paragraphs:
        starts.append(re.sub(r"\s+", "", p[:14]))
    if len(starts) >= 4 and len(set(starts)) <= len(starts) - 2:
        note["validation_status"] = "段落推进重复"
        return note

    # 多段高度相似，说明在同义复述
    for i in range(len(paragraphs)):
        for j in range(i + 1, len(paragraphs)):
            if _text_similarity(paragraphs[i], paragraphs[j]) >= 0.74:
                note["validation_status"] = "段落内容重复"
                return note

    # 必须有具体机制词 / 现实对象词
    mechanism_words = ["成本", "交付", "接口", "部署", "工具链", "权限", "回本", "定价", "产能", "验收", "流程", "岗位", "任务"]
    if sum(1 for w in mechanism_words if w in content) < 3:
        note["validation_status"] = "机制展开不足"
        return note

    return note


def run_daily_generation():
    df = base.load_bitable_records()
    df = base.clean_dataframe(df)
    scored_df = base.build_score(df.copy())
    analysis = base.analyze_topic_system(scored_df)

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
        "must_include": str(target.get(base.FIELDS["good_points"], "")).strip(),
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


def generate_one_note(topic_item: dict, analysis: dict) -> dict:
    system_prompt = "你是AI产业研究型头条号作者，擅长把一个具体对象写成一篇有机制、有分层、有边界的研究型短文。"
    try:
        note = base.llm_json(system_prompt, build_note_prompt(topic_item, analysis), max_tokens=2600)
    except Exception as e:
        base.log(f"首次生成失败，改用精简 prompt 重试：{e}")
        note = base.llm_json(system_prompt, build_note_prompt_compact(topic_item, analysis), max_tokens=2200)
    if not isinstance(note, dict):
        raise ValueError(f"模型返回类型异常: {type(note)}")
    note["planned_publish_date"] = topic_item["planned_publish_date"]
    note["theme_main"] = note.get("theme_main") or topic_item["theme_main"]
    note["theme_sub"] = note.get("theme_sub") or topic_item["theme_sub"]
    note["core_angle"] = note.get("core_angle") or topic_item["core_angle"]
    return note


base.build_note_prompt = build_note_prompt
base.build_note_prompt_compact = build_note_prompt_compact
base.validate_one_note = validate_one_note
base.generate_one_note = generate_one_note
base.run_daily_generation = run_daily_generation

if __name__ == "__main__":
    result = base.run_daily_generation()
    print(json.dumps(result, ensure_ascii=False, indent=2) if result else "null")

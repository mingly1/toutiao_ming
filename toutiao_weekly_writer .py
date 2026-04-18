import os
import re
import json
import time
import hashlib
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# =========================
# 环境变量
# =========================
ZAI_API_KEY = os.getenv("ZAI_API_KEY", os.getenv("OPENAI_API_KEY", ""))
ZAI_MODEL = os.getenv("ZAI_MODEL", os.getenv("OPENAI_MODEL", "glm-4.5-flash"))
ZAI_BASE_URL = os.getenv("ZAI_BASE_URL", "https://open.bigmodel.cn/api/paas/v4/")
FEISHU_WEBHOOK = os.getenv("FEISHU_WEBHOOK", "")

FEISHU_APP_ID = os.getenv("FEISHU_APP_ID", "")
FEISHU_APP_SECRET = os.getenv("FEISHU_APP_SECRET", "")
FEISHU_BITABLE_APP_TOKEN = os.getenv("FEISHU_BITABLE_APP_TOKEN", "")
FEISHU_BITABLE_TABLE_ID = os.getenv("FEISHU_BITABLE_TABLE_ID", "")

# =========================
# 可配参数
# =========================
WEEKLY_COUNT = 7
MAX_NOTE_LEN = 1200
MIN_NOTE_LEN = 550
SIMILARITY_THRESHOLD = 0.78
RECENT_DAYS_PENALTY = 3
DEFAULT_TIMEZONE_LABEL = "Asia/Singapore"

# 表字段名：尽量与你的多维表格保持一致
FIELDS = {
    # 你当前真实存在的列名
    "title": "title",
    "publish_time": "publish_time",
    "impressions": "impressions",
    "reads": "reads",
    "ctr": "ctr",
    "avg_read_time_sec": "avg_read_time",   # 真实列名是 avg_read_time
    "likes": "likes",
    "comments": "comments",
    "shares": "分享量",
    "forwards": "转发量",
    "collects": "收藏量",
    "content": "正文",
    "fan_impressions": "粉丝展现量",
    "fan_reads": "粉丝阅读量",
    "avg_read_completion": "平均阅读完成率",
    "is_published": "是否已发布",

    # 下面这些是建议你在原表里新增的列；没建也不会报错
    "is_expandable": "是否扩写",
    "theme_main": "theme_main",
    "theme_sub": "theme_sub",
    "manual_score": "manual_score",
    "review_status": "review_status",
    "review_feedback": "review_feedback",
    "good_points": "good_points",
    "bad_points": "bad_points",
    "revision_advice": "revision_advice",
    "is_generated": "is_generated",
    "batch_week": "batch_week",
    "planned_publish_date": "planned_publish_date",
    "validation_status": "validation_status",
    "duplicate_with": "duplicate_with",
}

client = OpenAI(api_key=ZAI_API_KEY, base_url=ZAI_BASE_URL) if ZAI_API_KEY else None


# =========================
# 通用工具
# =========================
def log(msg: str):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")


def normalize_text(text: str) -> str:
    if text is None:
        return ""
    text = str(text).strip()
    text = re.sub(r"\s+", "", text)
    return text.lower()


def safe_float(v, default=0.0) -> float:
    if v is None:
        return default
    s = str(v).strip().replace(",", "")
    if s in {"", "#N/A", "nan", "None", "--"}:
        return default
    try:
        return float(s)
    except Exception:
        return default


def safe_int(v, default=0) -> int:
    return int(round(safe_float(v, default)))


def safe_bool(v) -> bool:
    if v is None:
        return False
    s = str(v).strip().lower()
    return s in {"是", "yes", "true", "1", "y"}


def jaccard_similarity(a: str, b: str) -> float:
    a_set = set(normalize_text(a))
    b_set = set(normalize_text(b))
    if not a_set or not b_set:
        return 0.0
    return len(a_set & b_set) / len(a_set | b_set)


def batch_week_label(target_date: Optional[datetime] = None) -> str:
    target_date = target_date or datetime.now()
    y, w, _ = target_date.isocalendar()
    return f"{y}-W{w:02d}"


def next_week_dates(start_date: Optional[datetime] = None, count: int = 7) -> List[str]:
    # 以“下周一到下周日”为计划发布日期
    start_date = start_date or datetime.now()
    weekday = start_date.weekday()  # Monday=0
    days_until_next_monday = 7 - weekday
    next_monday = start_date + timedelta(days=days_until_next_monday)
    return [(next_monday + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(count)]


# =========================
# 飞书多维表格客户端
# =========================
def get_tenant_access_token() -> str:
    if not FEISHU_APP_ID or not FEISHU_APP_SECRET:
        raise ValueError("缺少 FEISHU_APP_ID / FEISHU_APP_SECRET")
    url = "https://open.feishu.cn/open-apis/auth/v3/tenant_access_token/internal"
    payload = {"app_id": FEISHU_APP_ID, "app_secret": FEISHU_APP_SECRET}
    resp = requests.post(url, json=payload, timeout=20)
    resp.raise_for_status()
    data = resp.json()
    if data.get("code") != 0:
        raise RuntimeError(f"获取 tenant_access_token 失败: {data}")
    return data["tenant_access_token"]


def feishu_headers() -> Dict[str, str]:
    token = get_tenant_access_token()
    return {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json; charset=utf-8",
    }


def search_records(field_names: Optional[List[str]] = None) -> List[dict]:
    if not FEISHU_BITABLE_APP_TOKEN or not FEISHU_BITABLE_TABLE_ID:
        raise ValueError("缺少 FEISHU_BITABLE_APP_TOKEN / FEISHU_BITABLE_TABLE_ID")

    url = (
        f"https://open.feishu.cn/open-apis/bitable/v1/apps/"
        f"{FEISHU_BITABLE_APP_TOKEN}/tables/{FEISHU_BITABLE_TABLE_ID}/records/search"
    )

    items = []
    page_token = None
    while True:
        payload = {"page_size": 500}
        if page_token:
            payload["page_token"] = page_token
        if field_names:
            payload["field_names"] = field_names

        resp = requests.post(url, headers=feishu_headers(), json=payload, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        if data.get("code") != 0:
            raise RuntimeError(f"查询记录失败: {data}")

        block = data.get("data", {})
        items.extend(block.get("items", []))
        if not block.get("has_more"):
            break
        page_token = block.get("page_token")
    return items


def batch_create_records(records: List[dict]) -> None:
    if not records:
        return
    url = (
        f"https://open.feishu.cn/open-apis/bitable/v1/apps/"
        f"{FEISHU_BITABLE_APP_TOKEN}/tables/{FEISHU_BITABLE_TABLE_ID}/records/batch_create"
    )
    for i in range(0, len(records), 1000):
        batch = records[i:i + 1000]
        payload = {"records": [{"fields": x} for x in batch]}
        resp = requests.post(url, headers=feishu_headers(), json=payload, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        if data.get("code") != 0:
            raise RuntimeError(f"批量新增失败: {data}")


def push_to_feishu(text: str):
    if not FEISHU_WEBHOOK:
        log("未配置 FEISHU_WEBHOOK，跳过飞书消息推送")
        return
    payload = {"msg_type": "text", "content": {"text": text}}
    resp = requests.post(FEISHU_WEBHOOK, json=payload, timeout=20)
    resp.raise_for_status()


# =========================
# 数据清洗与分析
# =========================
def load_bitable_records() -> pd.DataFrame:
    items = search_records(field_names=None)
    rows = []
    for item in items:
        fields = item.get("fields", {})
        row = {"record_id": item.get("record_id")}
        for k, v in FIELDS.items():
            row[k] = fields.get(v, "")
        rows.append(row)
    df = pd.DataFrame(rows)
    return df


def clean_records(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    numeric_cols = [
        "impressions", "reads", "ctr", "avg_read_time_sec",
        "likes", "comments", "shares", "forwards", "collects",
        "fan_impressions", "fan_reads", "avg_read_completion",
        "revenue", "manual_score"
    ]
    for c in numeric_cols:
        if c not in df.columns:
            df[c] = 0
        df[c] = df[c].apply(safe_float)

    if "is_expandable" not in df.columns:
        df["is_expandable"] = False
    df["is_expandable"] = df["is_expandable"].apply(safe_bool)

    if "is_published" not in df.columns:
        df["is_published"] = False
    df["is_published"] = df["is_published"].apply(safe_bool)

    for c in [
        "title", "content", "theme_main", "theme_sub", "review_status",
        "review_feedback", "good_points", "bad_points", "revision_advice",
        "is_generated", "batch_week", "planned_publish_date", "validation_status",
        "duplicate_with", "avg_read_completion"
    ]:
        if c not in df.columns:
            df[c] = ""
        df[c] = df[c].fillna("").astype(str)

    if "publish_time" in df.columns:
        df["publish_time"] = pd.to_datetime(df["publish_time"], errors="coerce")
    else:
        df["publish_time"] = pd.NaT

    df["publish_hour"] = df["publish_time"].dt.hour
    df["title_norm"] = df["title"].apply(normalize_text)
    df["content_len"] = df["content"].fillna("").astype(str).str.len()

    df["score"] = (
        df["reads"] * 0.35
        + df["ctr"] * 1000 * 0.25
        + df["likes"] * 0.08
        + df["comments"] * 0.12
        + df["avg_read_time_sec"] * 0.06
        + df["manual_score"] * 0.10
        + df["is_expandable"].astype(int) * 10
        + (df["content_len"] > 300).astype(int) * 5
    )

    # 最近几天表现未沉淀，适度降权
    now = pd.Timestamp.now()
    age_days = (now - df["publish_time"]).dt.total_seconds() / 86400
    fresh_weight = age_days.apply(lambda x: 0.35 if pd.notna(x) and x < RECENT_DAYS_PENALTY else 1.0)
    df["score"] = df["score"] * fresh_weight

    return df


def extract_title_patterns(df: pd.DataFrame) -> Dict[str, int]:
    patterns = {
        "为什么-却": 0,
        "不是-而是": 0,
        "反转判断": 0,
        "真正判断": 0,
        "可能不是": 0,
        "变化已来": 0,
        "根本不是": 0,
    }
    top_titles = df.sort_values("score", ascending=False)["title"].head(25).tolist()
    for title in top_titles:
        if "为什么" in title and "却" in title:
            patterns["为什么-却"] += 1
        if "不是" in title and "而是" in title:
            patterns["不是-而是"] += 1
        elif "不是" in title:
            patterns["反转判断"] += 1
        if "真正" in title:
            patterns["真正判断"] += 1
        if "可能不是" in title:
            patterns["可能不是"] += 1
        if "已经来了" in title:
            patterns["变化已来"] += 1
        if "根本不是" in title:
            patterns["根本不是"] += 1
    return patterns


def infer_theme_from_title(title: str) -> Tuple[str, str]:
    title = str(title)
    theme_rules = {
        "AI芯片/算力/数据中心": {
            "趋势判断": ["数据中心", "机房", "底盘"],
            "产业链变化": ["芯片", "算力", "训练", "推理", "服务器"],
            "主权/基础设施": ["主权", "基础设施", "部署"]
        },
        "Agent/自动化/企业入口": {
            "企业入口": ["Agent", "智能体", "Manus", "入口"],
            "流程自动化": ["自动化", "任务", "调用系统", "工作流"],
            "平台竞争": ["平台", "分发", "控制权"]
        },
        "岗位/就业/组织变化": {
            "岗位影响": ["岗位", "白领", "就业", "工资"],
            "门槛变化": ["门槛", "能力", "组织"],
            "协作重构": ["协同", "团队", "执行"]
        },
        "美国AI情报体系": {
            "军政系统": ["五角大楼", "国防", "政府", "政系统"],
            "情报能力": ["情报", "OSINT", "开放源"],
            "国家能力": ["美国", "Anthropic", "OpenAI", "国家机器"]
        },
        "开源/商业化/平台竞争": {
            "平台控制权": ["开源", "商业化", "平台"],
            "企业策略": ["大厂", "企业", "产品"],
            "价值捕获": ["利润", "控制权", "生态"]
        },
    }
    for main, subs in theme_rules.items():
        for sub, kws in subs.items():
            if any(k in title for k in kws):
                return main, sub
    return "其他", "待归类"


def analyze_topic_system(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"theme_stats": [], "title_patterns": {}, "top_titles": [], "reference_samples": [], "feedback_pool": []}

    # 自动补主题
    theme_main_list, theme_sub_list = [], []
    for _, row in df.iterrows():
        main = row.get("theme_main", "")
        sub = row.get("theme_sub", "")
        if not main or main == "nan":
            main, sub2 = infer_theme_from_title(row.get("title", ""))
            if not sub:
                sub = sub2
        theme_main_list.append(main)
        theme_sub_list.append(sub)
    df["theme_main_filled"] = theme_main_list
    df["theme_sub_filled"] = theme_sub_list

    theme_stats = []
    for theme, subdf in df.groupby("theme_main_filled"):
        theme_stats.append({
            "theme": theme,
            "count": int(len(subdf)),
            "avg_score": round(float(subdf["score"].mean()), 2),
            "avg_reads": round(float(subdf["reads"].mean()), 2),
            "avg_ctr": round(float(subdf["ctr"].mean()), 4),
            "recent_count_14d": int((subdf["publish_time"] >= pd.Timestamp.now() - pd.Timedelta(days=14)).sum())
        })

    theme_stats = sorted(theme_stats, key=lambda x: x["avg_score"], reverse=True)
    title_patterns = extract_title_patterns(df)

    reference_samples_df = df[(df["content_len"] > 250)].sort_values("score", ascending=False).head(12)
    reference_samples = reference_samples_df[["title", "content", "theme_main_filled", "theme_sub_filled", "score"]].to_dict(orient="records")

    feedback_df = df[(df["review_feedback"].str.len() > 0) | (df["manual_score"] > 0)].copy()
    feedback_pool = feedback_df[["title", "manual_score", "review_feedback", "good_points", "bad_points", "revision_advice"]].tail(20).to_dict(orient="records")

    top_titles = df.sort_values("score", ascending=False)["title"].head(12).tolist()

    return {
        "theme_stats": theme_stats,
        "title_patterns": title_patterns,
        "top_titles": top_titles,
        "reference_samples": reference_samples,
        "feedback_pool": feedback_pool,
        "df": df,
    }


# =========================
# 周计划与生成
# =========================
def make_weekly_topic_plan(analysis: dict) -> List[dict]:
    stats = [x for x in analysis["theme_stats"] if x["theme"] != "其他"]
    themes = [x["theme"] for x in stats[:4]]
    if len(themes) < 4:
        themes = themes + ["AI芯片/算力/数据中心", "Agent/自动化/企业入口", "岗位/就业/组织变化", "美国AI情报体系"]
        themes = themes[:4]

    # 最近14天写得过多的主题适度降频
    recent_hot = {x["theme"]: x["recent_count_14d"] for x in stats}
    themes = sorted(themes, key=lambda x: recent_hot.get(x, 0))

    plan = [
        {"day": "周一", "theme_main": themes[0], "theme_sub": "趋势判断"},
        {"day": "周二", "theme_main": themes[1], "theme_sub": "关键矛盾"},
        {"day": "周三", "theme_main": themes[2], "theme_sub": "岗位/组织影响"},
        {"day": "周四", "theme_main": themes[0], "theme_sub": "产业链变化"},
        {"day": "周五", "theme_main": themes[3], "theme_sub": "制度/国家能力"},
        {"day": "周六", "theme_main": themes[1], "theme_sub": "企业入口/平台竞争"},
        {"day": "周日", "theme_main": themes[2], "theme_sub": "延展判断"},
    ]
    return plan[:WEEKLY_COUNT]


def build_note_prompt(topic_item: dict, reference_samples: list, feedback_pool: list, used_titles: list) -> str:
    return f"""
你是今日头条科技评论作者，请围绕给定主题写一篇笔记。

要求：
1. 字数控制在 {MIN_NOTE_LEN}-{MAX_NOTE_LEN} 字，绝不能超过 {MAX_NOTE_LEN} 字
2. 开头第一段直接给判断
3. 风格是判断型、分析型、克制表达，不要写成资讯复述
4. 必须围绕一个清晰的核心判断展开，不要来回重复同一个意思
5. 结尾给出一句明确判断，不要喊口号
6. 尽量靠近这些高表现标题结构：为什么……却…… / 不是……而是…… / 真正……可能不是…… / 真正变化已经来了
7. 不要与这些历史标题或本周已生成标题重复：{json.dumps(used_titles, ensure_ascii=False)}
8. 主题是体系化展开，不是把旧内容换个壳重写

本次主题：
{json.dumps(topic_item, ensure_ascii=False)}

参考高分样本：
{json.dumps(reference_samples[:5], ensure_ascii=False)}

人工反馈参考：
{json.dumps(feedback_pool[:8], ensure_ascii=False)}

请只输出 JSON：
{{
  "title": "",
  "content": "",
  "theme_main": "{topic_item['theme_main']}",
  "theme_sub": "{topic_item['theme_sub']}"
}}
""".strip()


def llm_json(system_prompt: str, user_prompt: str) -> dict:
    if client is None:
        raise ValueError("未配置 ZAI_API_KEY")
    resp = client.responses.create(
        model=ZAI_MODEL,
        input=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    text = resp.output_text.strip()
    # 兜底去代码块
    text = re.sub(r"^```json", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    return json.loads(text)


def generate_weekly_notes(analysis: dict) -> List[dict]:
    plan = make_weekly_topic_plan(analysis)
    reference_samples = analysis["reference_samples"]
    feedback_pool = analysis["feedback_pool"]
    used_titles = analysis["top_titles"][:]

    results = []
    for item in plan:
        prompt = build_note_prompt(item, reference_samples, feedback_pool, used_titles)
        note = llm_json(
            "你是擅长今日头条判断型科技笔记的中文作者。",
            prompt
        )
        used_titles.append(note.get("title", ""))
        results.append(note)
        time.sleep(0.5)
    return results


# =========================
# 校验
# =========================
def find_duplicate_title(title: str, history_titles: List[str]) -> Optional[str]:
    best_match = None
    best_score = 0.0
    for old in history_titles:
        s = jaccard_similarity(title, old)
        if s > best_score:
            best_score = s
            best_match = old
    if best_score >= SIMILARITY_THRESHOLD:
        return best_match
    return None


def validate_notes(new_notes: List[dict], history_df: pd.DataFrame) -> List[dict]:
    history_titles = history_df["title"].astype(str).tolist() if not history_df.empty else []
    passed = []
    weekly_theme_seen = set()

    for note in new_notes:
        title = str(note.get("title", "")).strip()
        content = str(note.get("content", "")).strip()
        theme_main = str(note.get("theme_main", "")).strip()
        theme_sub = str(note.get("theme_sub", "")).strip()

        note["valid"] = True
        note["validation_status"] = "通过"
        note["duplicate_with"] = ""

        if not title or not content:
            note["valid"] = False
            note["validation_status"] = "标题或正文为空"
            continue

        if len(content) > MAX_NOTE_LEN:
            note["valid"] = False
            note["validation_status"] = f"正文超过{MAX_NOTE_LEN}字"
            continue

        if len(content) < MIN_NOTE_LEN:
            note["valid"] = False
            note["validation_status"] = f"正文少于{MIN_NOTE_LEN}字"
            continue

        dup = find_duplicate_title(title, history_titles + [x["title"] for x in passed])
        if dup:
            note["valid"] = False
            note["validation_status"] = "标题相似重复"
            note["duplicate_with"] = dup
            continue

        theme_key = (theme_main, theme_sub)
        if theme_key in weekly_theme_seen:
            note["valid"] = False
            note["validation_status"] = "本周主题过度重复"
            continue

        # 内容重复粗检：与历史高分正文首段高度相似时拦截
        history_contents = history_df[history_df["content"].str.len() > 80]["content"].astype(str).head(50).tolist()
        first_120 = content[:120]
        content_dup = None
        for hc in history_contents:
            if jaccard_similarity(first_120, hc[:120]) >= 0.86:
                content_dup = hc[:80]
                break
        if content_dup:
            note["valid"] = False
            note["validation_status"] = "正文疑似重复"
            note["duplicate_with"] = content_dup
            continue

        weekly_theme_seen.add(theme_key)
        passed.append(note)

    return passed


# =========================
# 回写原多维表格
# =========================
def write_notes_back_to_bitable(valid_notes: List[dict]) -> None:
    if not valid_notes:
        log("没有可写回的笔记")
        return

    dates = next_week_dates(count=len(valid_notes))
    week_label = batch_week_label()
    records = []

    for idx, note in enumerate(valid_notes):
        record = {
            FIELDS["title"]: note["title"],
            FIELDS["content"]: note["content"],
            FIELDS["theme_main"]: note.get("theme_main", ""),
            FIELDS["theme_sub"]: note.get("theme_sub", ""),
            FIELDS["is_generated"]: "是",
            FIELDS["batch_week"]: week_label,
            FIELDS["planned_publish_date"]: dates[idx],
            FIELDS["review_status"]: "待审",
            FIELDS["review_feedback"]: "",
            FIELDS["manual_score"]: 0,
            FIELDS["validation_status"]: note.get("validation_status", "通过"),
            FIELDS["duplicate_with"]: note.get("duplicate_with", ""),
        }
        records.append(record)

    batch_create_records(records)
    log(f"已回写 {len(records)} 篇到原多维表格")


# =========================
# 摘要推送
# =========================
def push_summary_to_feishu(valid_notes: List[dict]) -> None:
    if not valid_notes:
        push_to_feishu("【头条周稿生成】本周未生成通过校验的稿件。")
        return
    dates = next_week_dates(count=len(valid_notes))
    lines = ["【头条下周周稿已生成】"]
    for i, note in enumerate(valid_notes, 1):
        lines.append(f"{i}. {dates[i-1]} | {note['title']}")
        lines.append(f"   主题：{note.get('theme_main','')} / {note.get('theme_sub','')}")
    lines.append("\n请到多维表格里查看正文，并填写 review_status / review_feedback / manual_score。")
    push_to_feishu("\n".join(lines))


# =========================
# 主流程
# =========================
def run_weekly_generation() -> List[dict]:
    df = load_bitable_records()
    df = clean_records(df)
    analysis = analyze_topic_system(df)

    log(f"已读取历史记录 {len(df)} 条")
    log(f"高表现主题：{[x['theme'] for x in analysis['theme_stats'][:5]]}")

    raw_notes = generate_weekly_notes(analysis)
    valid_notes = validate_notes(raw_notes, analysis["df"])

    if len(valid_notes) < WEEKLY_COUNT:
        log(f"首次通过校验 {len(valid_notes)} 篇，开始补写")
        need = WEEKLY_COUNT - len(valid_notes)
        # 从未使用过的主线补主题
        used_theme_pairs = {(x["theme_main"], x["theme_sub"]) for x in valid_notes}
        spare_plan = []
        for item in make_weekly_topic_plan(analysis):
            if (item["theme_main"], item["theme_sub"]) not in used_theme_pairs:
                spare_plan.append(item)
        while len(spare_plan) < need:
            spare_plan.extend(make_weekly_topic_plan(analysis))
        extra_notes = []
        used_titles = analysis["top_titles"] + [x["title"] for x in valid_notes]
        for item in spare_plan[:need * 2]:
            prompt = build_note_prompt(item, analysis["reference_samples"], analysis["feedback_pool"], used_titles)
            note = llm_json("你是擅长今日头条判断型科技笔记的中文作者。", prompt)
            used_titles.append(note.get("title", ""))
            extra_notes.append(note)
            if len(extra_notes) >= need * 2:
                break
        valid_notes = validate_notes(valid_notes + extra_notes, analysis["df"])[:WEEKLY_COUNT]

    write_notes_back_to_bitable(valid_notes)
    push_summary_to_feishu(valid_notes)
    return valid_notes


if __name__ == "__main__":
    # 建议每周日定时执行
    notes = run_weekly_generation()
    print(json.dumps(notes, ensure_ascii=False, indent=2))

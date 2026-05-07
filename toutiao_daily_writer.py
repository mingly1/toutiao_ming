import os
import re
import json
import time
import requests
import pandas as pd
from datetime import datetime
from zoneinfo import ZoneInfo

# =========================
# 环境变量
# =========================
APP_TIMEZONE = os.getenv("APP_TIMEZONE", "Asia/Shanghai")
TZ = ZoneInfo(APP_TIMEZONE)

ZHIPU_API_KEY = os.getenv("ZHIPU_API_KEY", "").strip()
ZHIPU_BASE_URL = os.getenv("ZHIPU_BASE_URL", "https://open.bigmodel.cn/api/paas/v4").rstrip("/")
ZHIPU_MODEL = os.getenv("ZHIPU_MODEL", "glm-4-flash").strip()

FEISHU_WEBHOOK = os.getenv("FEISHU_WEBHOOK", "")
FEISHU_APP_ID = os.getenv("FEISHU_APP_ID", "")
FEISHU_APP_SECRET = os.getenv("FEISHU_APP_SECRET", "")
FEISHU_BITABLE_APP_TOKEN = os.getenv("FEISHU_BITABLE_APP_TOKEN", "")
FEISHU_BITABLE_TABLE_ID = os.getenv("FEISHU_BITABLE_TABLE_ID", "")

FIELDS = {
    "title": "title",
    "publish_time": "publish_time",
    "impressions": "impressions",
    "reads": "reads",
    "ctr": "ctr",
    "avg_read_time": "avg_read_time",
    "likes": "likes",
    "comments": "comments",
    "forwards": "转发量",
    "shares": "分享量",
    "collects": "收藏量",
    "content": "正文",
    "fans_impressions": "粉丝展现量",
    "fans_reads": "粉丝阅读量",
    "completion_rate": "平均阅读完成率",
    "is_published": "是否已发布",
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
    "core_angle": "core_angle",
    "draft_title": "draft_title",
    "plan_status": "plan_status",
    "plan_batch_week": "plan_batch_week",
    "generate_fail_reason": "generate_fail_reason",
}


def now_dt() -> datetime:
    return datetime.now(TZ)


def log(msg: str):
    print(f"[{now_dt().strftime('%H:%M:%S')}] {msg}")


# =========================
# 飞书多维表格 API
# =========================
_tenant_token = None
_tenant_expire_at = 0


def get_tenant_access_token() -> str:
    global _tenant_token, _tenant_expire_at
    now_ts = time.time()
    if _tenant_token and now_ts < _tenant_expire_at - 60:
        return _tenant_token

    url = "https://open.feishu.cn/open-apis/auth/v3/tenant_access_token/internal"
    payload = {"app_id": FEISHU_APP_ID, "app_secret": FEISHU_APP_SECRET}
    resp = requests.post(url, json=payload, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    if data.get("code") != 0:
        raise RuntimeError(f"获取 tenant_access_token 失败: {data}")

    _tenant_token = data["tenant_access_token"]
    _tenant_expire_at = now_ts + int(data.get("expire", 7200))
    return _tenant_token


def feishu_headers() -> dict:
    return {
        "Authorization": f"Bearer {get_tenant_access_token()}",
        "Content-Type": "application/json; charset=utf-8",
    }


def search_records(page_size: int = 500, page_token: str | None = None, field_names=None) -> dict:
    url = (
        f"https://open.feishu.cn/open-apis/bitable/v1/apps/"
        f"{FEISHU_BITABLE_APP_TOKEN}/tables/{FEISHU_BITABLE_TABLE_ID}/records/search"
    )
    payload = {"page_size": page_size}
    if page_token:
        payload["page_token"] = page_token
    if field_names:
        payload["field_names"] = field_names

    resp = requests.post(url, headers=feishu_headers(), json=payload, timeout=60)
    resp.raise_for_status()
    data = resp.json()
    if data.get("code") != 0:
        raise RuntimeError(f"查询记录失败: {data}")
    return data


def load_bitable_records() -> pd.DataFrame:
    items = []
    page_token = None
    while True:
        data = search_records(page_size=500, page_token=page_token, field_names=None)
        page_items = data.get("data", {}).get("items", [])
        items.extend(page_items)
        if not data.get("data", {}).get("has_more"):
            break
        page_token = data.get("data", {}).get("page_token")

    def _normalize_fs_val(val):
        """飞书多维表格字段值扁平化：提取 [{'text': ...}] 中的 text"""
        if isinstance(val, list) and len(val) > 0 and isinstance(val[0], dict) and "text" in val[0]:
            return val[0]["text"]
        return val

    rows = []
    for item in items:
        raw_fields = item.get("fields", {})
        fields = {k: _normalize_fs_val(v) for k, v in raw_fields.items()}
        row = {"_record_id": item.get("record_id")}
        row.update(fields)
        rows.append(row)

    df = pd.DataFrame(rows)
    log(f"已读取历史记录 {len(df)} 条")
    return df


def update_record(record_id: str, fields: dict):
    url = (
        f"https://open.feishu.cn/open-apis/bitable/v1/apps/"
        f"{FEISHU_BITABLE_APP_TOKEN}/tables/{FEISHU_BITABLE_TABLE_ID}/records/{record_id}"
    )
    payload = {"fields": fields}
    resp = requests.put(url, headers=feishu_headers(), json=payload, timeout=60)
    resp.raise_for_status()
    data = resp.json()
    if data.get("code") != 0:
        raise RuntimeError(f"更新记录失败: {data}")


# =========================
# 数据清洗
# =========================
def ensure_col(df: pd.DataFrame, col: str, default=None):
    if col not in df.columns:
        df[col] = default


def to_number(x, default=0.0):
    if pd.isna(x):
        return default
    s = str(x).strip().replace(",", "")
    if s in ["", "--", "#N/A", "nan", "None", "null"]:
        return default
    try:
        return float(s)
    except Exception:
        return default


def to_bool_yes(x) -> bool:
    if pd.isna(x):
        return False
    return str(x).strip() in ["是", "yes", "YES", "true", "True", "1"]

def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    numeric_keys = [
        "impressions", "reads", "ctr", "avg_read_time", "likes", "comments",
        "forwards", "shares", "collects", "fans_impressions", "fans_reads",
        "completion_rate", "manual_score"
    ]

    for k, col in FIELDS.items():
        default = 0 if k in numeric_keys else ""
        ensure_col(df, col, default)

    for key in numeric_keys:
        df[FIELDS[key]] = df[FIELDS[key]].apply(to_number)

    text_keys = [
        "title", "content", "theme_main", "theme_sub", "review_status", "review_feedback",
        "good_points", "bad_points", "revision_advice", "batch_week", "planned_publish_date",
        "validation_status", "duplicate_with", "core_angle", "draft_title",
        "plan_status", "plan_batch_week", "generate_fail_reason"
    ]
    for key in text_keys:
        df[FIELDS[key]] = df[FIELDS[key]].fillna("").astype(str).str.strip()

    # ---------- 把 planned_publish_date 统一转成 "YYYY-MM-DD" ----------
    def _normalize_plan_date(x):
        if pd.isna(x) or x in [None, "", "None", "nan"]:
            return ""
        # 如果是纯数字，可能是毫秒时间戳
        if isinstance(x, (int, float)) or (isinstance(x, str) and x.isdigit()):
            try:
                ts = int(float(x))
                # 13位毫秒时间戳
                if ts > 10**11:
                    dt = pd.to_datetime(ts, unit="ms")
                    if not pd.isna(dt):
                        return dt.strftime("%Y-%m-%d")
            except Exception:
                pass
        # 否则当做日期字符串处理
        try:
            dt = pd.to_datetime(str(x), errors="coerce")
            if not pd.isna(dt):
                return dt.strftime("%Y-%m-%d")
        except Exception:
            pass
        return str(x).strip()

    df[FIELDS["planned_publish_date"]] = df[FIELDS["planned_publish_date"]].apply(_normalize_plan_date)

    df[FIELDS["is_expandable"]] = df[FIELDS["is_expandable"]].apply(to_bool_yes)
    df[FIELDS["is_generated"]] = df[FIELDS["is_generated"]].apply(to_bool_yes)
    df[FIELDS["is_published"]] = df[FIELDS["is_published"]].apply(to_bool_yes)

    df[FIELDS["publish_time"]] = pd.to_datetime(df[FIELDS["publish_time"]], errors="coerce")
    df["_publish_hour"] = df[FIELDS["publish_time"]].dt.hour
    return df

# =========================
# 评分与主题分析
# =========================
def apply_recency_penalty(df: pd.DataFrame, days: int = 3) -> pd.DataFrame:
    now = pd.Timestamp(now_dt().replace(tzinfo=None))
    age_days = (now - df[FIELDS["publish_time"]]).dt.total_seconds() / 86400
    age_days = age_days.fillna(999)
    df["_fresh_weight"] = age_days.apply(lambda x: 0.35 if x < days else 1.0)
    return df


def build_score(df: pd.DataFrame) -> pd.DataFrame:
    df = apply_recency_penalty(df)
    df["_score"] = (
        df[FIELDS["reads"]] * 0.32
        + df[FIELDS["ctr"]] * 1000 * 0.22
        + df[FIELDS["likes"]] * 0.08
        + df[FIELDS["comments"]] * 0.12
        + df[FIELDS["collects"]] * 0.10
        + df[FIELDS["forwards"]] * 0.04
        + df[FIELDS["shares"]] * 0.03
        + df[FIELDS["avg_read_time"]] * 0.05
        + df[FIELDS["completion_rate"]] * 100 * 0.02
        + df[FIELDS["manual_score"]] * 0.02
    ) * df["_fresh_weight"]
    return df


def detect_title_patterns(title: str) -> list[str]:
    title = str(title or "")
    patterns = []
    if "为什么" in title and "却" in title:
        patterns.append("为什么-却")
    if "不是" in title and "而是" in title:
        patterns.append("不是-而是")
    elif "不是" in title:
        patterns.append("反转判断")
    if "真正" in title:
        patterns.append("真正判断")
    if "可能不是" in title:
        patterns.append("可能不是")
    if "根本不是" in title:
        patterns.append("根本不是")
    if "突然" in title:
        patterns.append("突然变化")
    if "已经来了" in title:
        patterns.append("变化已来")
    return patterns


def infer_theme(title: str, content: str = "") -> str:
    text = f"{title} {content}"
    rules = {
        "AI芯片/算力/数据中心": ["芯片", "算力", "数据中心", "机房", "底盘", "华为AI芯片"],
        "Agent/自动化/企业入口": ["Agent", "智能体", "Manus", "企业入口", "自动化"],
        "岗位/就业/组织变化": ["岗位", "白领", "就业", "工资", "门槛", "组织"],
        "美国AI情报体系": ["情报", "五角大楼", "美国", "Anthropic", "OpenAI", "国防"],
        "开源/商业化/平台竞争": ["开源", "商业化", "平台", "产品", "大厂", "入口"],
    }
    for theme, kws in rules.items():
        if any(k in text for k in kws):
            return theme
    return "其他"


def analyze_topic_system(df: pd.DataFrame) -> dict:
    if (df[FIELDS["theme_main"]].astype(str).str.strip() == "").all():
        df[FIELDS["theme_main"]] = df.apply(
            lambda r: infer_theme(r[FIELDS["title"]], r[FIELDS["content"]]), axis=1
        )

    top_df = df.sort_values("_score", ascending=False).head(20).copy()

    pattern_counter = {}
    for title in top_df[FIELDS["title"]].tolist():
        for p in detect_title_patterns(title):
            pattern_counter[p] = pattern_counter.get(p, 0) + 1

    refs = df[(df[FIELDS["content"]].astype(str).str.len() > 40)] \
        .sort_values("_score", ascending=False).head(12)
    reference_samples = refs[
        [FIELDS["title"], FIELDS["content"], FIELDS["theme_main"]]
    ].rename(columns={
        FIELDS["title"]: "title",
        FIELDS["content"]: "content",
        FIELDS["theme_main"]: "theme_main",
    }).to_dict(orient="records")

    feedback_sub = df[
        (df[FIELDS["review_feedback"]].astype(str).str.strip() != "") |
        (df[FIELDS["manual_score"]] > 0)
    ].copy()
    feedback_pool = feedback_sub[
        [FIELDS["title"], FIELDS["manual_score"], FIELDS["review_feedback"],
         FIELDS["good_points"], FIELDS["bad_points"], FIELDS["revision_advice"]]
    ].rename(columns={
        FIELDS["title"]: "title",
        FIELDS["manual_score"]: "manual_score",
        FIELDS["review_feedback"]: "review_feedback",
        FIELDS["good_points"]: "good_points",
        FIELDS["bad_points"]: "bad_points",
        FIELDS["revision_advice"]: "revision_advice",
    }).sort_values("manual_score", ascending=False).head(15).to_dict(orient="records")

    return {
        "top_titles": top_df[FIELDS["title"]].head(20).tolist(),
        "title_patterns": pattern_counter,
        "reference_samples": reference_samples,
        "feedback_pool": feedback_pool,
    }


# =========================
# LLM 调用
# =========================
def _extract_message_text(message: dict) -> str:
    content = message.get("content")
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(item.get("text", ""))
                elif isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item.get("content"), str):
                    parts.append(item["content"])
        return "".join(parts).strip()
    if isinstance(content, dict) and isinstance(content.get("text"), str):
        return content["text"].strip()
    return str(content).strip()


def _normalize_result(obj):
    if isinstance(obj, list):
        if not obj:
            raise ValueError("模型返回空 list")
        obj = obj[0]
    if not isinstance(obj, dict):
        raise ValueError(f"模型返回非 dict 类型: {type(obj)}，内容: {obj}")
    return obj


def _parse_json_result(content_text: str) -> dict:
    content = (content_text or "").strip()
    if not content:
        raise ValueError("模型返回空文本")

    if content.startswith("```json"):
        content = content[7:].strip()
    elif content.startswith("```"):
        content = content[3:].strip()
    if content.endswith("```"):
        content = content[:-3].strip()

    start = content.find("{")
    end = content.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"未找到有效 JSON 对象，返回内容前500字符: {content[:500]}")

    json_text = content[start:end + 1]

    try:
        return _normalize_result(json.loads(json_text))
    except Exception:
        pass

    repaired = json_text
    repaired = repaired.replace("“", '"').replace("”", '"')
    repaired = repaired.replace("‘", "'").replace("’", "'")
    repaired = repaired.replace("\r", " ")
    repaired = re.sub(r",\s*([}\]])", r"\1", repaired)
    repaired = re.sub(r'([{,]\s*)([a-zA-Z_][a-zA-Z0-9_]*)\s*:', r'\1"\2":', repaired)
    repaired = re.sub(r"'([^']*)'\s*:", r'"\1":', repaired)

    try:
        return _normalize_result(json.loads(repaired))
    except Exception:
        pass

    raise ValueError(f"JSON 解析失败，前500字符: {content[:500]}")


def llm_json(system_prompt: str, user_prompt: str, max_tokens: int = 1800) -> dict:
    if not ZHIPU_API_KEY:
        raise RuntimeError("未配置 ZHIPU_API_KEY，请检查 GitHub Secrets")

    url = f"{ZHIPU_BASE_URL}/chat/completions"
    headers = {
        "Authorization": f"Bearer {ZHIPU_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": ZHIPU_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.5,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "thinking": {"type": "disabled"},
    }

    last_error = None
    for attempt in range(5):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=(30, 240))

            if resp.status_code == 401:
                raise RuntimeError(
                    f"智谱 API 鉴权失败(401)，请检查 ZHIPU_API_KEY。响应片段: {resp.text[:300]}"
                )

            resp.raise_for_status()
            data = resp.json()

            choices = data.get("choices") or []
            if not choices:
                raise ValueError(f"接口返回缺少 choices: {json.dumps(data, ensure_ascii=False)[:600]}")

            message = (choices[0] or {}).get("message") or {}
            content_text = _extract_message_text(message)
            if not content_text:
                finish_reason = (choices[0] or {}).get("finish_reason")
                raise ValueError(f"模型返回空内容 | finish_reason={finish_reason}")

            return _parse_json_result(content_text)

        except RuntimeError:
            raise
        except Exception as e:
            last_error = e
            wait_s = 5 * (attempt + 1)
            print(f"[llm_json] 第 {attempt + 1} 次请求失败：{e}，{wait_s}s 后重试")
            time.sleep(wait_s)

    raise last_error


# =========================
# 写作 prompt
# =========================
def build_note_prompt(topic_item: dict, analysis: dict) -> str:
    return f"""
你是今日头条科技评论作者，请围绕给定选题写一篇判断型、分析型文章。

要求：
1. 字数控制在 700-1200 字，绝不能超过 1200 字
2. 开头第一段直接给判断
3. 风格克制，不写成资讯复述
4. 必须围绕这条核心判断展开：{topic_item['core_angle']}
5. 标题优先参考这条备选标题，但允许优化：{topic_item['draft_title']}
6. 避免与这些历史标题重复：{json.dumps(analysis.get("top_titles", [])[:20], ensure_ascii=False)}
7. 参考这些高分结构：{json.dumps(analysis.get("title_patterns", {}), ensure_ascii=False)}
8. 参考这些高分样本的写法，但不要复述样本：{json.dumps(analysis.get("reference_samples", [])[:2], ensure_ascii=False)}
9. 结合这些人工反馈优化表达：{json.dumps(analysis.get("feedback_pool", [])[:3], ensure_ascii=False)}
10. 只输出严格 JSON，不要加 markdown，不要加解释说明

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
    return f"""
你是今日头条科技评论作者，请基于给定选题写一篇 700-1100 字的判断型文章。

要求：
1. 第一段直接下判断
2. 不要复述新闻
3. 紧扣核心判断：{topic_item['core_angle']}
4. 参考备选标题：{topic_item['draft_title']}
5. 不要与这些历史标题重复：{json.dumps(analysis.get("top_titles", [])[:12], ensure_ascii=False)}
6. 只输出合法 JSON，不要加任何额外说明

本次选题：
{json.dumps(topic_item, ensure_ascii=False)}

输出：
{{
  "title": "",
  "content": "",
  "theme_main": "{topic_item['theme_main']}",
  "theme_sub": "{topic_item['theme_sub']}",
  "core_angle": "{topic_item['core_angle']}"
}}
""".strip()


# =========================
# 去重与校验
# =========================
def normalize_text(s: str) -> str:
    s = str(s or "")
    s = re.sub(r"\s+", "", s)
    return s


def jaccard_sim(a: str, b: str) -> float:
    sa = set(normalize_text(a))
    sb = set(normalize_text(b))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def validate_one_note(note: dict, history_df: pd.DataFrame, record_id: str) -> dict:
    title = str(note.get("title", "")).strip()
    content = str(note.get("content", "")).strip()
    angle = str(note.get("core_angle", "")).strip()
    theme_main = str(note.get("theme_main", "")).strip()

    reason = "通过"
    duplicate_with = ""

    if not title or not content:
        reason = "标题或正文为空"

    if reason == "通过" and len(content) > 1200:
        reason = "超过字数"

    history_without_self = history_df[history_df["_record_id"] != record_id].copy()
    history_titles = history_without_self[FIELDS["title"]].astype(str).tolist()
    history_texts = history_without_self[FIELDS["content"]].astype(str).tolist()
    history_angles = history_without_self[FIELDS["core_angle"]].astype(str).tolist()
    history_theme = history_without_self[FIELDS["theme_main"]].astype(str).tolist()

    if reason == "通过":
        for h in history_titles:
            if h and jaccard_sim(title, h) >= 0.72:
                reason = "标题重复"
                duplicate_with = h
                break

    if reason == "通过":
        for htxt, htitle in zip(history_texts, history_titles):
            if len(htxt) > 40 and jaccard_sim(content[:220], htxt[:220]) >= 0.72:
                reason = "内容疑似重复"
                duplicate_with = htitle
                break

    if reason == "通过" and angle:
        for ha, ht in zip(history_angles, history_theme):
            if ha and ht == theme_main and jaccard_sim(angle, ha) >= 0.68:
                reason = "主题过度重复"
                duplicate_with = ha
                break

    note["validation_status"] = reason
    note["duplicate_with"] = duplicate_with
    return note


# =========================
# 记录读写
# =========================

def find_today_plan(df: pd.DataFrame) -> pd.Series | None:
    today_str = now_dt().strftime("%Y-%m-%d")
    target_date = pd.to_datetime(today_str).date()
    print(f"[DEBUG] 今天日期: {today_str} (parsed: {target_date})")

    # ✅ 只打印那 14 条有计划的记录
    planned = df[df[FIELDS["plan_status"]] == "待生成"]
    print(f"[DEBUG] 待生成记录的计划日期（前5条）: {planned[FIELDS['planned_publish_date']].head(5).tolist()}")
    print(f"[DEBUG] 待生成记录的计划日期（全部）: {planned[FIELDS['planned_publish_date']].tolist()}")

    def _plan_date(x):
        try:
            x_str = str(x).strip()
            if not x_str:
                return None
            if x_str.isdigit() and len(x_str) >= 13:
                ts = int(x_str)
                if ts > 10**11:
                    return pd.to_datetime(ts, unit="ms").date()
            return pd.to_datetime(x_str, errors="coerce").date()
        except Exception:
            return None

    df["_plan_date"] = df[FIELDS["planned_publish_date"]].apply(_plan_date)

    unique_dates = sorted(d for d in df["_plan_date"].unique() if pd.notna(d))
    print(f"[DEBUG] 表格所有计划日期: {unique_dates}")

    candidates = df[
        (df["_plan_date"] == target_date) &
        (df[FIELDS["is_generated"]] == False) &
        (df[FIELDS["plan_status"]].astype(str).replace("", "待生成").isin(["待生成", "生成失败"]))
    ].copy()

    print(f"[DEBUG] 同时满足日期+未生成+状态的记录数: {len(candidates)}")

    if candidates.empty:
        print("[DEBUG] ❌ 没有待生成记录，返回 None")
        return None

    candidates["_sort_key"] = candidates[FIELDS["plan_status"]].apply(
        lambda x: 0 if str(x).strip() == "待生成" else 1
    )
    candidates = candidates.sort_values(["_sort_key", "_record_id"], ascending=[True, True])
    chosen = candidates.iloc[0]
    print(f"[DEBUG] ✅ 选中记录: date={chosen[FIELDS['planned_publish_date']]}, status={chosen[FIELDS['plan_status']]}, generated={chosen[FIELDS['is_generated']]}")
    return chosen
    
def write_generated_note(record_id: str, note: dict):
    fields = {
        FIELDS["title"]: note.get("title", ""),
        FIELDS["content"]: note.get("content", ""),
        FIELDS["theme_main"]: note.get("theme_main", ""),
        FIELDS["theme_sub"]: note.get("theme_sub", ""),
        FIELDS["core_angle"]: note.get("core_angle", ""),
        FIELDS["is_generated"]: True,
        FIELDS["plan_status"]: "已生成",
        FIELDS["validation_status"]: note.get("validation_status", "通过"),
        FIELDS["duplicate_with"]: note.get("duplicate_with", ""),
        FIELDS["review_status"]: "待审",
        # FIELDS["publish_time"]: note.get("planned_publish_date", ""),
        FIELDS["is_published"]: False,
        FIELDS["generate_fail_reason"]: "",
    }
    update_record(record_id, fields)

def mark_generation_failed(record_id: str, reason: str):
    update_record(record_id, {
        FIELDS["plan_status"]: "生成失败",
        FIELDS["validation_status"]: "生成失败",
        FIELDS["generate_fail_reason"]: reason[:500],
    })

# =========================
# 飞书推送
# =========================
def push_to_feishu(text: str):
    if not FEISHU_WEBHOOK:
        log("未配置 FEISHU_WEBHOOK，跳过摘要推送")
        return
    payload = {"msg_type": "text", "content": {"text": text}}
    resp = requests.post(FEISHU_WEBHOOK, json=payload, timeout=30)
    resp.raise_for_status()


def push_note_summary_to_feishu(note: dict):
    lines = [
        "【今日头条文章已生成】",
        "",
        f"日期：{note.get('planned_publish_date', '')}",
        f"标题：{note.get('title', '')}",
        f"主题：{note.get('theme_main', '')} / {note.get('theme_sub', '')}",
        f"核心判断：{note.get('core_angle', '')}",
    ]
    push_to_feishu("\n".join(lines))


# =========================
# 主流程
# =========================
def generate_one_note(topic_item: dict, analysis: dict) -> dict:
    system_prompt = "你是今日头条科技评论作者，擅长判断型、分析型短文写作。"

    try:
        note = llm_json(system_prompt, build_note_prompt(topic_item, analysis), max_tokens=2600)
    except Exception as e:
        log(f"首次生成失败，改用精简 prompt 重试：{e}")
        note = llm_json(system_prompt, build_note_prompt_compact(topic_item, analysis), max_tokens=2200)

    if not isinstance(note, dict):
        raise ValueError(f"模型返回类型异常: {type(note)}")

    note["planned_publish_date"] = topic_item["planned_publish_date"]
    note["theme_main"] = note.get("theme_main") or topic_item["theme_main"]
    note["theme_sub"] = note.get("theme_sub") or topic_item["theme_sub"]
    note["core_angle"] = note.get("core_angle") or topic_item["core_angle"]
    return note


def run_daily_generation():
    df = load_bitable_records()
    print(">>> 实际列名:", list(df.columns))          # 👈 新增
    sample = df.head(3).to_dict(orient="records")      # 👈 新增
    print(">>> 前3条记录:", json.dumps(sample, ensure_ascii=False, default=str))  # 👈 新增

    df = clean_dataframe(df)
    scored_df = build_score(df.copy())
    analysis = analyze_topic_system(scored_df)

    target = find_today_plan(df)
    if target is None:
        log("今天没有待生成选题")
        return None

    topic_item = {
        "record_id": target["_record_id"],
        "planned_publish_date": str(target[FIELDS["planned_publish_date"]]).strip(),
        "theme_main": str(target[FIELDS["theme_main"]]).strip(),
        "theme_sub": str(target[FIELDS["theme_sub"]]).strip(),
        "draft_title": str(target[FIELDS["draft_title"]]).strip(),
        "core_angle": str(target[FIELDS["core_angle"]]).strip(),
    }
    log(f"开始生成：{topic_item['planned_publish_date']}｜{topic_item['draft_title']}")

    try:
        note = generate_one_note(topic_item, analysis)
        note = validate_one_note(note, df, topic_item["record_id"])

        if note["validation_status"] != "通过":
            reason = f"{note['validation_status']} | {note.get('duplicate_with', '')}"
            mark_generation_failed(topic_item["record_id"], reason)
            raise RuntimeError(f"校验未通过：{reason}")

        write_generated_note(topic_item["record_id"], note)
        push_note_summary_to_feishu(note)
        return note

    except Exception as e:
        mark_generation_failed(topic_item["record_id"], str(e))
        raise


def find_today_plan(df: pd.DataFrame) -> pd.Series | None:
    today_str = now_dt().strftime("%Y-%m-%d")
    target_date = pd.to_datetime(today_str).date()
    print(f"[DEBUG] 今天日期: {today_str} (parsed: {target_date})")

    # 打印计划日期列的前几个值
    pdates = df[FIELDS["planned_publish_date"]].astype(str).head(10).tolist()
    print(f"[DEBUG] planned_publish_date 示例: {pdates}")

    # 直接解析成日期对象
    def _plan_date(x):
        try:
            return pd.to_datetime(str(x), errors="coerce").date()
        except Exception:
            return None
    df["_plan_date"] = df[FIELDS["planned_publish_date"]].apply(_plan_date)

    # 输出表格中所有唯一的计划日期
    unique_dates = sorted(d for d in df["_plan_date"].unique() if pd.notna(d))
    print(f"[DEBUG] 表格所有计划日期: {unique_dates}")

    # 检查日期匹配
    mask_date = df["_plan_date"] == target_date
    print(f"[DEBUG] 日期匹配记录数: {mask_date.sum()}")

    # 检查 is_generated 状态
    is_gen_counts = df[FIELDS["is_generated"]].value_counts().to_dict()
    print(f"[DEBUG] is_generated 分布: {is_gen_counts}")
    mask_gen = df[FIELDS["is_generated"]] == False
    print(f"[DEBUG] is_generated==False 记录数: {mask_gen.sum()}")

    # 检查 plan_status
    statuses = df[FIELDS["plan_status"]].value_counts().to_dict()
    print(f"[DEBUG] plan_status 分布: {statuses}")
    mask_status = df[FIELDS["plan_status"]].astype(str).replace("", "待生成").isin(["待生成", "生成失败"])
    print(f"[DEBUG] plan_status 符合条件的记录数: {mask_status.sum()}")

    # 组合条件
    candidates = df[mask_date & mask_gen & mask_status].copy()
    print(f"[DEBUG] 同时满足日期+未生成+状态的记录数: {len(candidates)}")

    if candidates.empty:
        print("[DEBUG]  没有待生成记录，返回 None")
        return None

    # 排序
    candidates["_sort_key"] = candidates[FIELDS["plan_status"]].apply(
        lambda x: 0 if str(x).strip() == "待生成" else 1
    )
    candidates = candidates.sort_values(["_sort_key", "_record_id"], ascending=[True, True])
    chosen = candidates.iloc[0]
    print(f"[DEBUG]  选中记录: date={chosen[FIELDS['planned_publish_date']]}, status={chosen[FIELDS['plan_status']]}, generated={chosen[FIELDS['is_generated']]}")
    return chosen


if __name__ == "__main__":
    result = run_daily_generation()
    print(json.dumps(result, ensure_ascii=False, indent=2) if result else "null")

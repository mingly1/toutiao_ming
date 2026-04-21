import os
import re
import json
import time
import requests
import pandas as pd
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import difflib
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
    # 新增字段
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

    rows = []
    for item in items:
        fields = item.get("fields", {})
        row = {"_record_id": item.get("record_id")}
        row.update(fields)
        rows.append(row)

    df = pd.DataFrame(rows)
    log(f"已读取历史记录 {len(df)} 条")
    return df


def batch_create_records(records: list[dict]):
    if not records:
        return
    url = (
        f"https://open.feishu.cn/open-apis/bitable/v1/apps/"
        f"{FEISHU_BITABLE_APP_TOKEN}/tables/{FEISHU_BITABLE_TABLE_ID}/records/batch_create"
    )
    for i in range(0, len(records), 1000):
        chunk = records[i:i + 1000]
        payload = {"records": [{"fields": r} for r in chunk]}
        resp = requests.post(url, headers=feishu_headers(), json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        if data.get("code") != 0:
            raise RuntimeError(f"批量新增记录失败: {data}")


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



TZ = ZoneInfo(APP_TIMEZONE)

def date_str_to_ms(s: str) -> int | None:
    s = str(s or "").strip()
    if not s:
        return None
    dt = datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=TZ)
    return int(dt.timestamp() * 1000)

def normalize_date_for_compare(x) -> str:
    if pd.isna(x) or x in ["", None]:
        return ""
    # 飞书 DateTime 常见返回毫秒时间戳
    if isinstance(x, (int, float)) or str(x).isdigit():
        try:
            ts = int(float(x))
            # 13位毫秒时间戳
            if ts > 10**11:
                return pd.to_datetime(ts, unit="ms").strftime("%Y-%m-%d")
        except Exception:
            pass
    try:
        return pd.to_datetime(x, errors="coerce").strftime("%Y-%m-%d")
    except Exception:
        return str(x).strip()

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

    df[FIELDS["is_expandable"]] = df[FIELDS["is_expandable"]].apply(to_bool_yes)
    df[FIELDS["is_generated"]] = df[FIELDS["is_generated"]].apply(to_bool_yes)
    df[FIELDS["is_published"]] = df[FIELDS["is_published"]].apply(to_bool_yes)
   
    col = df[FIELDS["publish_time"]]
    num = pd.to_numeric(col, errors="coerce")
    dt_from_ms = pd.to_datetime(num, unit="ms", errors="coerce")
    dt_from_text = pd.to_datetime(col, errors="coerce")
    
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

    theme_stats = []
    for theme, sub in df.groupby(FIELDS["theme_main"]):
        theme_stats.append({
            "theme": theme,
            "count": int(len(sub)),
            "avg_reads": round(float(sub[FIELDS["reads"]].mean()), 2),
            "avg_ctr": round(float(sub[FIELDS["ctr"]].mean()), 4),
            "avg_score": round(float(sub["_score"].mean()), 2),
        })
    theme_stats = sorted(theme_stats, key=lambda x: x["avg_score"], reverse=True)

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
        "top_themes": [x["theme"] for x in theme_stats[:5]],
        "theme_stats": theme_stats,
        "title_patterns": pattern_counter,
        "top_titles": top_df[FIELDS["title"]].head(12).tolist(),
        "reference_samples": reference_samples,
        "feedback_pool": feedback_pool,
    }



BANNED_ANGLE_WORDS = [
    "不是-而是", "为什么-却", "反转判断", "真正判断", "可能不是", "根本不是",
    "趋势判断", "关键矛盾", "岗位影响", "产业链变化", "制度/国家能力", "延展判断"
]

GENERIC_WORDS = [
    "生态构建", "生态融合", "伦理", "新治理模式", "人才结构优化",
    "技术挑战", "模式崛起", "协同发展", "产业升级", "能力建设"
]


def normalize_text_for_compare(s: str) -> str:
    s = str(s or "").strip().lower()
    s = s.replace("反转判断：", "")
    s = s.replace("反转判断:", "")
    s = s.replace("判断：", "")
    s = s.replace("判断:", "")
    s = re.sub(r"[：:，。、“”‘’\"\'？?！!（）()\[\]·\-\s]+", "", s)
    return s


def text_similarity(a: str, b: str) -> float:
    a_norm = normalize_text_for_compare(a)
    b_norm = normalize_text_for_compare(b)
    if not a_norm or not b_norm:
        return 0.0
    return difflib.SequenceMatcher(None, a_norm, b_norm).ratio()


def is_similar_to_any(text: str, pool: list[str], threshold: float = 0.72) -> tuple[bool, str]:
    for x in pool:
        if text_similarity(text, x) >= threshold:
            return True, x
    return False, ""


def is_valid_core_angle(core_angle: str) -> tuple[bool, str]:
    s = str(core_angle or "").strip()
    if not s:
        return False, "core_angle 为空"

    if len(s) < 12:
        return False, "core_angle 太短，不像完整判断句"

    for bad in BANNED_ANGLE_WORDS:
        if s == bad or bad in s:
            return False, f"core_angle 含模板词：{bad}"

    # 至少像一句完整判断，而不是一个标签
    judgment_markers = ["真正", "本质", "关键", "不是", "而是", "正在", "会", "将", "意味着", "核心"]
    if not any(m in s for m in judgment_markers):
        return False, "core_angle 不像明确判断句"

    return True, ""


def is_generic_angle(core_angle: str) -> tuple[bool, str]:
    s = str(core_angle or "").strip()
    hit_words = [w for w in GENERIC_WORDS if w in s]
    # 命中空泛词且整体又很短，判为过空
    if hit_words and len(s) < 26:
        return True, f"core_angle 过泛，命中词：{','.join(hit_words)}"
    return False, ""


def is_valid_title(title: str) -> tuple[bool, str]:
    s = str(title or "").strip()
    if not s:
        return False, "标题为空"
    if len(s) < 14:
        return False, "标题太短"
    if s.count("？") + s.count("?") > 1:
        return False, "标题问号过多"
    if "反转判断" in s:
        return False, "标题不应包含提示词“反转判断”"
    return True, ""


def validate_plan_card(
    card: dict,
    used_titles: list[str],
    used_angles: list[str],
    theme_cards: list[dict],
    history_titles: list[str],
) -> tuple[bool, str]:
    title = str(card.get("draft_title", "")).strip()
    angle = str(card.get("core_angle", "")).strip()
    theme_main = str(card.get("theme_main", "")).strip()

    ok, reason = is_valid_title(title)
    if not ok:
        return False, reason

    ok, reason = is_valid_core_angle(angle)
    if not ok:
        return False, reason

    generic, reason = is_generic_angle(angle)
    if generic:
        return False, reason

    dup, hit = is_similar_to_any(title, used_titles, threshold=0.74)
    if dup:
        return False, f"与本轮标题过近：{hit}"

    dup, hit = is_similar_to_any(title, history_titles, threshold=0.82)
    if dup:
        return False, f"与历史标题过近：{hit}"

    dup, hit = is_similar_to_any(angle, used_angles, threshold=0.70)
    if dup:
        return False, f"与本轮核心判断过近：{hit}"

    # 同一主题最多 2 篇，且不能是同一壳
    same_theme = [x for x in theme_cards if x.get("theme_main") == theme_main]
    if len(same_theme) >= 2:
        return False, f"主题 {theme_main} 超过 2 篇"

    for old in same_theme:
        old_title = old.get("draft_title", "")
        old_angle = old.get("core_angle", "")
        if text_similarity(title, old_title) >= 0.68:
            return False, f"同主题标题换壳重复：{old_title}"
        if text_similarity(angle, old_angle) >= 0.66:
            return False, f"同主题核心判断重复：{old_angle}"

    return True, ""





# =========================
# LLM 调用（规划阶段）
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


def llm_json(system_prompt: str, user_prompt: str, max_tokens: int = 900) -> dict:
    print("[DEBUG] llm_json version: 2026-04-20-timeout-fix")

    if not ZHIPU_API_KEY or not ZHIPU_API_KEY.strip():
        raise RuntimeError("未配置 ZHIPU_API_KEY，请检查 GitHub Secrets")

    url = f"{ZHIPU_BASE_URL}/chat/completions"
    headers = {
        "Authorization": f"Bearer {ZHIPU_API_KEY.strip()}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": ZHIPU_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.4,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "thinking": {"type": "disabled"},
    }

    last_error = None
    max_retries = 2

    for attempt in range(max_retries + 1):
        try:
            resp = requests.post(
                url,
                headers=headers,
                json=payload,
                timeout=(10, 45),
            )

            if resp.status_code in (401, 403):
                raise RuntimeError(
                    f"智谱鉴权失败({resp.status_code})，停止重试。响应片段: {resp.text[:300]}"
                )

            if resp.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(
                    f"可重试状态码 {resp.status_code}: {resp.text[:300]}",
                    response=resp,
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

        except (requests.Timeout, requests.ConnectionError) as e:
            last_error = e
            if attempt >= max_retries:
                break
            wait_s = 3 * (attempt + 1)
            print(f"[llm_json] 网络/超时，第 {attempt + 1} 次失败：{e}，{wait_s}s 后重试")
            time.sleep(wait_s)

        except requests.HTTPError as e:
            last_error = e
            status = getattr(e.response, "status_code", None)
            if status not in (429, 500, 502, 503, 504) or attempt >= max_retries:
                break
            wait_s = 5 * (attempt + 1)
            print(f"[llm_json] HTTP 可重试错误，第 {attempt + 1} 次失败：{e}，{wait_s}s 后重试")
            time.sleep(wait_s)

        except Exception as e:
            last_error = e
            if attempt >= max_retries:
                break
            wait_s = 3 * (attempt + 1)
            print(f"[llm_json] 解析/其他错误，第 {attempt + 1} 次失败：{e}，{wait_s}s 后重试")
            time.sleep(wait_s)

    raise last_error


# =========================
# 周选题规划
# =========================
def get_week_label(dt: datetime | None = None) -> str:
    dt = dt or now_dt()
    iso = dt.isocalendar()
    return f"{iso.year}-W{int(iso.week):02d}"


def next_week_dates() -> list[str]:
    today = now_dt().date()
    days_to_next_monday = (7 - today.weekday()) % 7
    if days_to_next_monday == 0:
        days_to_next_monday = 7
    monday = today + timedelta(days=days_to_next_monday)
    return [(monday + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(7)]


def make_weekly_topic_plan(analysis: dict) -> list[dict]:
    top = analysis["top_themes"][:4]
    while len(top) < 4:
        top.append("其他")

    return [
        {"day": "周一", "theme_main": top[0], "theme_sub": "趋势判断", "angle_hint": "判断未来一年的核心变化"},
        {"day": "周二", "theme_main": top[1], "theme_sub": "关键矛盾", "angle_hint": "找出行业真正卡点"},
        {"day": "周三", "theme_main": top[2], "theme_sub": "岗位影响", "angle_hint": "具体到先变化的岗位层"},
        {"day": "周四", "theme_main": top[0], "theme_sub": "产业链变化", "angle_hint": "换一个不同于周一的产业链矛盾"},
        {"day": "周五", "theme_main": top[3], "theme_sub": "制度/国家能力", "angle_hint": "从治理、执行或资源组织角度切"},
        {"day": "周六", "theme_main": top[1], "theme_sub": "企业入口/平台竞争", "angle_hint": "从入口、工作流或平台归属切"},
        {"day": "周日", "theme_main": top[2], "theme_sub": "延展判断", "angle_hint": "从个人分层、组织分层或长期影响切"},
    ]

def build_plan_prompt(topic_item: dict, analysis: dict, used_titles: list[str], used_angles: list[str]) -> str:
    return f"""
    你是今日头条科技评论作者的选题编辑，请为指定主题规划一条“可写成判断型文章”的选题卡。
    
    要求：
    1. 只做选题规划，不写正文
    2. 必须给出新角度、新判断，避免与历史高频标题重复
    3. 标题要像今日头条判断型标题，允许使用“不是…而是…”“真正…可能不是…”“为什么…却…”等结构
    4. 但“核心判断”必须是完整判断句，不能写成“不是-而是”“为什么-却”这类结构标签
    5. 不要输出“反转判断”“趋势判断”“关键矛盾”之类提示词
    6. 同一主题下，如果本周已经规划过一次，就必须换一个新的矛盾点，不能只替换一个抽象名词
    7. 禁止空泛表达，少用这些词直接充当判断：伦理、生态构建、模式崛起、人才结构优化、协同发展、能力建设
    8. 标题尽量靠近这些高表现结构：{json.dumps(analysis.get("title_patterns", {}), ensure_ascii=False)}
    9. 避免与这些历史高表现标题及本轮标题重复：{json.dumps((analysis.get("top_titles", [])[:12] + used_titles), ensure_ascii=False)}
    10. 避免与本轮已经规划过的核心判断重复：{json.dumps(used_angles, ensure_ascii=False)}
    11. 结合这些高分样本的写法，但不要复述样本：{json.dumps(analysis.get("reference_samples", [])[:2], ensure_ascii=False)}
    12. 只输出严格 JSON，不要加 markdown，不要加解释
    
    本次主题：
    {json.dumps(topic_item, ensure_ascii=False)}
    本条优先角度：{topic_item.get("angle_hint", "")}
    
    输出要求补充说明：
    - draft_title：给用户看的标题，必须具体、有矛盾点、能直接发
    - core_angle：一句完整判断，说明这篇文章真正想证明什么，长度建议 18-40 字
    - core_angle 不能是标题结构名，不能只是“不是-而是”
    - 如果主题是“岗位/就业/组织变化”，尽量具体到哪类岗位、哪类组织层、哪种能力变化
    - 如果主题是“AI芯片/算力/数据中心”，尽量具体到供电、上架、互联、散热、交付、利用率、生态等具体矛盾
    - 如果主题是“美国AI情报体系”，尽量具体到国家能力、企业边界、数据调用权、军工关系、预算分配、情报流程等具体矛盾
    
    请输出：
    {{
      "draft_title": "",
      "core_angle": "",
      "theme_main": "{topic_item['theme_main']}",
      "theme_sub": "{topic_item['theme_sub']}"
    }}
    """.strip()


def generate_weekly_plan_cards(analysis: dict) -> list[dict]:
    topic_plan = make_weekly_topic_plan(analysis)
    planned_dates = next_week_dates()
    cards = []
    used_titles = []
    used_angles = []
    history_titles = analysis.get("top_titles", [])[:20]

    for i, item in enumerate(topic_plan):
        system_prompt = "你是科技评论账号的选题编辑，擅长生成判断型内容选题。"

        last_reason = ""
        success = False

        for attempt in range(4):
            user_prompt = build_plan_prompt(item, analysis, used_titles, used_angles)
            if last_reason:
                user_prompt += f"\n\n上一版不合格，原因是：{last_reason}\n请重新生成，务必避开这个问题。"

            plan = llm_json(system_prompt, user_prompt)

            if not isinstance(plan, dict):
                last_reason = f"返回异常类型: {type(plan)}"
                continue

            card = {
                "planned_publish_date": planned_dates[i],
                "theme_main": str(plan.get("theme_main") or item["theme_main"]).strip(),
                "theme_sub": str(plan.get("theme_sub") or item["theme_sub"]).strip(),
                "draft_title": str(plan.get("draft_title", "")).strip(),
                "core_angle": str(plan.get("core_angle", "")).strip(),
            }

            ok, reason = validate_plan_card(
                card=card,
                used_titles=used_titles,
                used_angles=used_angles,
                theme_cards=cards,
                history_titles=history_titles,
            )
            if not ok:
                last_reason = reason
                log(f"第{i+1}条选题第{attempt+1}次重试：{reason}")
                continue

            cards.append(card)
            used_titles.append(card["draft_title"])
            used_angles.append(card["core_angle"])
            success = True
            break

        if not success:
            raise ValueError(f"第{i+1}条选题连续生成失败，最后原因：{last_reason}")

    return cards

def filter_existing_plans(cards: list[dict], history_df: pd.DataFrame) -> list[dict]:
    existing_dates = set(
        history_df[FIELDS["planned_publish_date"]].astype(str).str.strip().tolist()
    )
    existing_generated_dates = set(
        history_df.loc[
            history_df[FIELDS["is_generated"]] == True,
            FIELDS["planned_publish_date"]
        ].astype(str).str.strip().tolist()
    )

    new_cards = []
    for card in cards:
        date_str = normalize_date_for_compare(card["planned_publish_date"])
        if date_str in existing_dates or date_str in existing_generated_dates:
            log(f"跳过已存在计划日期：{date_str}")
            continue
        new_cards.append(card)
    return new_cards


def write_plan_cards_to_bitable(cards: list[dict]):
    if not cards:
        log("没有新的周计划需要写入")
        return

    batch_week = get_week_label()
    records = []
    for card in cards:
        fields = {
            FIELDS["title"]: "",
            FIELDS["content"]: "",
            FIELDS["theme_main"]: card["theme_main"],
            FIELDS["theme_sub"]: card["theme_sub"],
            FIELDS["draft_title"]: card["draft_title"],
            FIELDS["core_angle"]: card["core_angle"],
            FIELDS["is_generated"]: False,
            FIELDS["batch_week"]: batch_week,
            FIELDS["plan_batch_week"]: batch_week,
            FIELDS["planned_publish_date"]: card["planned_publish_date"],
            FIELDS["plan_status"]: "待生成",
            FIELDS["validation_status"]: "待生成",
            FIELDS["duplicate_with"]: "",
            FIELDS["review_status"]: "待生成",
            FIELDS["publish_time"]: card["planned_publish_date"],
            FIELDS["is_published"]: False,
            FIELDS["generate_fail_reason"]: "",
        }
        fields[FIELDS["planned_publish_date"]] = date_str_to_ms(card["planned_publish_date"])
        fields[FIELDS["publish_time"]] = ""
        records.append(fields)

    batch_create_records(records)
    log(f"已写入周计划 {len(records)} 条")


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


def push_plan_summary_to_feishu(cards: list[dict]):
    if not cards:
        return
    lines = ["【下周头条选题计划】", ""]
    for i, card in enumerate(cards, 1):
        lines.append(f"{i}. {card['planned_publish_date']}｜{card['draft_title']}")
        lines.append(f"   主题：{card['theme_main']} / {card['theme_sub']}")
        lines.append(f"   核心：{card['core_angle']}")
    push_to_feishu("\n".join(lines))


def run_weekly_planner() -> list[dict]:
    df = load_bitable_records()
    df = clean_dataframe(df)
    df = build_score(df)
    analysis = analyze_topic_system(df)
    log(f"高表现主题：{analysis['top_themes']}")

    cards = generate_weekly_plan_cards(analysis)
    cards = filter_existing_plans(cards, df)
    write_plan_cards_to_bitable(cards)
    push_plan_summary_to_feishu(cards)
    return cards


if __name__ == "__main__":
    result = run_weekly_planner()
    print(json.dumps(result, ensure_ascii=False, indent=2))

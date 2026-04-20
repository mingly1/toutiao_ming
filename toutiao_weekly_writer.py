import os
import re
import json
import time
import math
import requests
import pandas as pd
from datetime import datetime, timedelta

# =========================
# 环境变量
# =========================
LLM_API_KEY = os.getenv("LLM_API_KEY") or os.getenv("ZAI_API_KEY", "")
LLM_BASE_URL = (os.getenv("LLM_BASE_URL") or os.getenv("ZAI_BASE_URL") or "https://open.bigmodel.cn/api/paas/v4/").rstrip("/")
LLM_MODEL = os.getenv("LLM_MODEL") or os.getenv("ZAI_MODEL") or "glm-4.5-flash"

FEISHU_WEBHOOK = os.getenv("FEISHU_WEBHOOK", "")
FEISHU_APP_ID = os.getenv("FEISHU_APP_ID", "")
FEISHU_APP_SECRET = os.getenv("FEISHU_APP_SECRET", "")
FEISHU_BITABLE_APP_TOKEN = os.getenv("FEISHU_BITABLE_APP_TOKEN", "")
FEISHU_BITABLE_TABLE_ID = os.getenv("FEISHU_BITABLE_TABLE_ID", "")

# =========================
# 真实列名映射
# =========================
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
    # 新增字段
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


def log(msg: str):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")


# =========================
# 飞书多维表格 API
# =========================
_tenant_token = None
_tenant_expire_at = 0


def get_tenant_access_token() -> str:
    global _tenant_token, _tenant_expire_at
    now = time.time()
    if _tenant_token and now < _tenant_expire_at - 60:
        return _tenant_token

    url = "https://open.feishu.cn/open-apis/auth/v3/tenant_access_token/internal"
    payload = {"app_id": FEISHU_APP_ID, "app_secret": FEISHU_APP_SECRET}
    resp = requests.post(url, json=payload, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    if data.get("code") != 0:
        raise RuntimeError(f"获取 tenant_access_token 失败: {data}")

    _tenant_token = data["tenant_access_token"]
    _tenant_expire_at = now + int(data.get("expire", 7200))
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


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    for k, col in FIELDS.items():
        ensure_col(df, col, "" if k not in ["impressions", "reads", "ctr", "avg_read_time", "likes", "comments", "forwards", "shares", "collects", "fans_impressions", "fans_reads", "completion_rate", "manual_score"] else 0)

    numeric_keys = [
        "impressions", "reads", "ctr", "avg_read_time", "likes", "comments",
        "forwards", "shares", "collects", "fans_impressions", "fans_reads",
        "completion_rate", "manual_score"
    ]
    for key in numeric_keys:
        df[FIELDS[key]] = df[FIELDS[key]].apply(to_number)

    for key in ["title", "content", "theme_main", "theme_sub", "review_status", "review_feedback",
                "good_points", "bad_points", "revision_advice", "batch_week", "planned_publish_date",
                "validation_status", "duplicate_with"]:
        df[FIELDS[key]] = df[FIELDS[key]].fillna("").astype(str).str.strip()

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
    now = pd.Timestamp.now(tz=None)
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
        df[FIELDS["theme_main"]] = df.apply(lambda r: infer_theme(r[FIELDS["title"]], r[FIELDS["content"]]), axis=1)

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

    refs = df[(df[FIELDS["content"]].astype(str).str.len() > 40)].sort_values("_score", ascending=False).head(12)
    reference_samples = refs[[FIELDS["title"], FIELDS["content"], FIELDS["theme_main"]]].rename(columns={
        FIELDS["title"]: "title",
        FIELDS["content"]: "content",
        FIELDS["theme_main"]: "theme_main",
    }).to_dict(orient="records")

    feedback_sub = df[
        (df[FIELDS["review_feedback"]].astype(str).str.strip() != "") |
        (df[FIELDS["manual_score"]] > 0)
    ].copy()
    feedback_pool = feedback_sub[[FIELDS["title"], FIELDS["manual_score"], FIELDS["review_feedback"], FIELDS["good_points"], FIELDS["bad_points"], FIELDS["revision_advice"]]].rename(columns={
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


# =========================
# LLM 调用：通用 HTTP API
# =========================
def extract_json_text(text: str) -> str:
    text = text.strip()

    if text.startswith("```json"):
        text = text[len("```json"):].strip()
    elif text.startswith("```"):
        text = text[len("```"):].strip()

    if text.endswith("```"):
        text = text[:-3].strip()

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start:end + 1]

    raise ValueError(f"未找到有效 JSON：{text[:500]}")


def llm_json(system_prompt: str, user_prompt: str) -> dict:
    def normalize_result(obj):
        if isinstance(obj, list):
            if not obj:
                raise ValueError("模型返回空 list")
            obj = obj[0]
        if not isinstance(obj, dict):
            raise ValueError(f"模型返回非 dict 类型: {type(obj)}，内容: {obj}")
        return obj
    url = f"{LLM_BASE_URL.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {LLM_API_KEY}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.7,
        "max_tokens": 1800,
    }

    last_error = None

    for attempt in range(4):
        try:
            resp = requests.post(
                url,
                headers=headers,
                json=payload,
                timeout=(30, 240),  # (连接超时, 读取超时)
            )
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            if not content:
                raise ValueError("模型返回空内容")

            # ---- 清理 Markdown 代码块 ----
            content = content.strip()
            # 移除开头的 ```json 或 ```
            if content.startswith("```json"):
                content = content[7:].strip()
            elif content.startswith("```"):
                content = content[3:].strip()
            # 移除结尾的 ```
            if content.endswith("```"):
                content = content[:-3].strip()

            # ---- 提取 JSON 对象 ----
            start = content.find("{")
            end = content.rfind("}")
            if start == -1 or end == -1 or end <= start:
                raise ValueError(f"未找到有效 JSON 对象，返回内容前500字符: {content[:500]}")

            json_text = content[start:end+1]

            # ---- 多级修复尝试 ----
            # 尝试 1：直接解析
            try:
                result = json.loads(json_text)
                if isinstance(result, list):
                    if not result:
                        raise ValueError("模型返回空 list")
                    result = result[0]
                if not isinstance(result, dict):
                    raise ValueError(f"模型返回非 dict 类型: {type(result)}")
                return result
            except json.JSONDecodeError:
                pass

            # 尝试 2：基础字符替换
            repaired = json_text
            repaired = repaired.replace("“", '"').replace("”", '"')
            repaired = repaired.replace("‘", "'").replace("’", "'")
            repaired = repaired.replace("\r", " ")
            # 移除对象/数组末尾多余逗号
            repaired = re.sub(r",\s*([}\]])", r"\1", repaired)
            # 修复无引号键名： { key: "value" } → { "key": "value" }
            repaired = re.sub(r'([{,]\s*)([a-zA-Z_][a-zA-Z0-9_]*)\s*:', r'\1"\2":', repaired)
            # 修复单引号键名： {'key': "value"} → {"key": "value"}
            repaired = re.sub(r"'([^']*)'\s*:", r'"\1":', repaired)
            # 转义字符串内的裸换行符（避免破坏 JSON）
            def escape_newlines_in_strings(match):
                inner = match.group(1)
                inner = inner.replace("\n", "\\n")
                return f'": "{inner}"'
            repaired = re.sub(r'":\s*"([^"\\]*(?:\\.[^"\\]*)*)"', escape_newlines_in_strings, repaired, flags=re.S)

            try:
                result = json.loads(repaired)
                if isinstance(result, list):
                    if not result:
                        raise ValueError("模型返回空 list")
                    result = result[0]
                if not isinstance(result, dict):
                    raise ValueError(f"模型返回非 dict 类型: {type(result)}")
                return result
            except json.JSONDecodeError:
                pass

            # 尝试 3：使用 json_repair 库（如已安装）
            try:
                from json_repair import repair_json
                repaired_by_lib = repair_json(json_text)
                result = json.loads(repaired_by_lib)
                return normalize_result(result)
            except ImportError:
                print("[llm_json] 未安装 json_repair 库，跳过此修复步骤")
            except Exception:
                pass

            # 若所有修复均失败，打印调试信息并抛出异常
            print("[llm_json] 原始返回前500字符：", content[:500])
            print("[llm_json] 截取 JSON 前500字符：", json_text[:500])
            print("[llm_json] 修复后前500字符：", repaired[:500])
            raise ValueError("所有 JSON 修复手段均失败")

        except Exception as e:
            last_error = e
            wait_s = 5 * (attempt + 1)
            print(f"[llm_json] 第 {attempt + 1} 次请求失败：{e}，{wait_s}s 后重试")
            time.sleep(wait_s)

    # 所有重试均失败
    raise last_error

# =========================
# 生成周计划与 7 篇笔记
# =========================

def make_weekly_topic_plan(analysis: dict) -> list[dict]:
    top = analysis["top_themes"][:4]
    while len(top) < 4:
        top.append("其他")
    plan = [
        {"day": "周一", "theme_main": top[0], "theme_sub": "趋势判断"},
        {"day": "周二", "theme_main": top[1], "theme_sub": "关键矛盾"},
        {"day": "周三", "theme_main": top[2], "theme_sub": "岗位影响"},
        {"day": "周四", "theme_main": top[0], "theme_sub": "产业链变化"},
        {"day": "周五", "theme_main": top[3], "theme_sub": "制度/国家能力"},
        {"day": "周六", "theme_main": top[1], "theme_sub": "企业入口/平台竞争"},
        {"day": "周日", "theme_main": top[2], "theme_sub": "延展判断"},
    ]
    return plan


def next_week_dates() -> list[str]:
    today = datetime.now().date()
    days_to_next_monday = (7 - today.weekday()) % 7
    if days_to_next_monday == 0:
        days_to_next_monday = 7
    monday = today + timedelta(days=days_to_next_monday)
    return [(monday + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(7)]


def build_note_prompt(topic_item: dict, analysis: dict, used_titles: list[str], used_briefs: list[str]) -> str:
    return f"""
            你是今日头条科技评论作者，请围绕给定主题写一篇笔记。
            
            要求：
            1. 字数控制在 700-1200 字，绝不能超过 1200 字
            2. 开头第一段直接给判断
            3. 风格是判断型、分析型、克制表达
            4. 不能写成资讯复述
            5. 标题尽量靠近这些高表现结构：{json.dumps(
                analysis.get("title_patterns", analysis.get("top_title_patterns", analysis.get("top_patterns", {}))),
                ensure_ascii=False
            )}
            6. 不要与这些历史标题或本周已生成标题重复：{json.dumps((analysis['top_titles'][:20] + used_titles), ensure_ascii=False)}
            7. 不要围绕同一个判断反复换壳，已生成笔记摘要如下：{json.dumps(used_briefs, ensure_ascii=False)}
            8. 可以围绕主题展开，但必须给出新的角度、新的核心判断
            9. 请只输出严格合法的 JSON，不要加 markdown 代码块，不要加任何解释说明
            10. JSON 中所有 key 必须使用英文双引号
            11. content 字段如果包含换行，请正常输出文本内容，不要额外加注释
            12. 除了 JSON 本体，不要输出任何别的字符
            
            本次主题：
            {json.dumps(topic_item, ensure_ascii=False)}
            
            高分样本参考：
            {json.dumps(analysis['reference_samples'][:2], ensure_ascii=False)}
            
            人工反馈参考：
            {json.dumps(analysis['feedback_pool'][:3], ensure_ascii=False)}
            
            请输出：
            {{
              "title": "",
              "content": "",
              "theme_main": "{topic_item['theme_main']}",
              "theme_sub": "{topic_item['theme_sub']}",
              "core_angle": "用一句话概括这篇的核心判断"
            }}
            """.strip()


def generate_weekly_notes(analysis: dict) -> list:
    topic_plan = make_weekly_topic_plan(analysis)
    notes = []
    used_titles = []
    used_briefs = []
    planned_dates = next_week_dates()

    for item in topic_plan:
        system_prompt = "你是今日头条科技评论作者，擅长判断型、分析型短文写作。"

        user_prompt = build_note_prompt(
            topic_item=item,
            analysis=analysis,
            used_titles=used_titles,
            used_briefs=used_briefs,
        )

        note = llm_json(system_prompt, user_prompt)

        if isinstance(note, list):
            if len(note) == 0:
                raise ValueError("模型返回了空 list")
            note = note[0]

        if not isinstance(note, dict):
            raise ValueError(f"模型返回类型异常: {type(note)}, 内容: {note}")
       
        note["planned_publish_date"] = planned_dates[len(notes)]
        notes.append(note)


        used_titles.append(note.get("title", ""))
        if note.get("core_angle"):
            used_briefs.append(note["core_angle"])

    return notes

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


def validate_notes(new_notes: list[dict], history_df: pd.DataFrame) -> list[dict]:
    history_titles = history_df[FIELDS["title"]].astype(str).tolist()
    history_texts = history_df[FIELDS["content"]].astype(str).tolist()

    valid_notes = []
    week_titles = []
    week_angles = []

    for note in new_notes:
        title = str(note.get("title", "")).strip()
        content = str(note.get("content", "")).strip()
        angle = str(note.get("core_angle", "")).strip()
        theme_main = str(note.get("theme_main", "")).strip()

        reason = "通过"
        duplicate_with = ""

        if len(content) > 1200:
            reason = "超过字数"

        if reason == "通过":
            for h in history_titles:
                if jaccard_sim(title, h) >= 0.72:
                    reason = "标题重复"
                    duplicate_with = h
                    break

        if reason == "通过":
            for htxt, htitle in zip(history_texts, history_titles):
                if len(htxt) > 40 and jaccard_sim(content[:220], htxt[:220]) >= 0.72:
                    reason = "内容疑似重复"
                    duplicate_with = htitle
                    break

        if reason == "通过":
            for wt in week_titles:
                if jaccard_sim(title, wt) >= 0.68:
                    reason = "标题重复"
                    duplicate_with = wt
                    break

        if reason == "通过" and angle:
            for wa, wtheme in week_angles:
                if theme_main == wtheme and jaccard_sim(angle, wa) >= 0.65:
                    reason = "主题过度重复"
                    duplicate_with = wa
                    break

        note["validation_status"] = reason
        note["duplicate_with"] = duplicate_with

        if reason == "通过":
            valid_notes.append(note)
            week_titles.append(title)
            week_angles.append((angle, theme_main))

    return valid_notes


# =========================
# 写回多维表格
# =========================

def get_batch_week() -> str:
    now = datetime.now().isocalendar()
    return f"{now.year}-W{int(now.week):02d}"


def write_notes_back_to_bitable(notes: list[dict]):
    batch_week = get_batch_week()
    records = []
    for note in notes:
        fields = {
            FIELDS["title"]: note.get("title", ""),
            FIELDS["content"]: note.get("content", ""),
            FIELDS["theme_main"]: note.get("theme_main", ""),
            FIELDS["theme_sub"]: note.get("theme_sub", ""),
            FIELDS["is_generated"]: "是",
            FIELDS["batch_week"]: batch_week,
            FIELDS["planned_publish_date"]: note.get("planned_publish_date", ""),
            FIELDS["validation_status"]: note.get("validation_status", "待人工复核"),
            FIELDS["duplicate_with"]: note.get("duplicate_with", ""),
            FIELDS["review_status"]: "待审",
            FIELDS["publish_time"]: note.get("planned_publish_date", ""),
            FIELDS["is_published"]: "否",
        }
        records.append(fields)
    batch_create_records(records)
    log(f"已写回多维表格 {len(records)} 条")


# =========================
# 飞书消息摘要
# =========================

def push_to_feishu(text: str):
    if not FEISHU_WEBHOOK:
        log("未配置 FEISHU_WEBHOOK，跳过摘要推送")
        return
    payload = {"msg_type": "text", "content": {"text": text}}
    resp = requests.post(FEISHU_WEBHOOK, json=payload, timeout=30)
    resp.raise_for_status()


def push_summary_to_feishu(notes: list[dict]):
    if not notes:
        return
    lines = ["【下周头条笔记计划】", ""]
    for i, n in enumerate(notes, 1):
        lines.append(f"{i}. {n.get('planned_publish_date', '')}｜{n.get('title', '')}")
        lines.append(f"   主题：{n.get('theme_main', '')} / {n.get('theme_sub', '')}")
    push_to_feishu("\n".join(lines))


# =========================
# 主流程
# =========================

def run_weekly_generation() -> list[dict]:
    df = load_bitable_records()
    df = clean_dataframe(df)
    df = build_score(df)
    analysis = analyze_topic_system(df)
    log(f"高表现主题：{analysis['top_themes']}")
    raw_notes = generate_weekly_notes(analysis)
    valid_notes = validate_notes(raw_notes, df)
    if not valid_notes:
        raise RuntimeError("本轮生成全部未通过校验，请检查 prompt 或降低重复阈值")
    write_notes_back_to_bitable(valid_notes)
    push_summary_to_feishu(valid_notes)
    return valid_notes


if __name__ == "__main__":
    notes = run_weekly_generation()
    print(json.dumps(notes, ensure_ascii=False, indent=2))


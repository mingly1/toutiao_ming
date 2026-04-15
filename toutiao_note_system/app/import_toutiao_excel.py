import re
import pandas as pd
from app.config import settings
from app.utils import ensure_dir

def parse_int(val):
    if pd.isna(val):
        return None
    s = str(val).replace(",", "").strip()
    if s in ["", "--", "待更新"]:
        return None
    try:
        return int(float(s))
    except Exception:
        return None

def parse_float_percent(val):
    if pd.isna(val):
        return None
    s = str(val).strip().replace("%", "")
    if s in ["", "--", "待更新"]:
        return None
    try:
        return float(s) / 100
    except Exception:
        return None

def parse_duration_to_sec(val):
    if pd.isna(val):
        return None
    s = str(val).strip()
    if s in ["", "--", "待更新"]:
        return None

    m = re.match(r"^(\d{2}):(\d{2})$", s)
    if m:
        return int(m.group(1)) * 60 + int(m.group(2))
    return None

def parse_revenue(val):
    if pd.isna(val):
        return None
    s = str(val).replace(",", "").strip()
    if s in ["", "--", "待更新"]:
        return None
    try:
        return float(s)
    except Exception:
        return None

def clean_toutiao_excel(input_file: str, output_file: str):
    df = pd.read_excel(input_file)

    rename_map = {
        "作品": "title",
        "发布时间": "publish_time",
        "内容类型": "content_type",
        "展现量": "impressions",
        "阅读量": "reads",
        "点击率": "ctr",
        "阅读时长": "avg_read_time",
        "点赞量": "likes",
        "评论量": "comments",
        "收益": "revenue",
    }

    df = df.rename(columns=rename_map)

    if "content_type" not in df.columns:
        df["content_type"] = "文章"

    df["impressions"] = df["impressions"].apply(parse_int) if "impressions" in df.columns else None
    df["reads"] = df["reads"].apply(parse_int) if "reads" in df.columns else None
    df["ctr"] = df["ctr"].apply(parse_float_percent) if "ctr" in df.columns else None
    df["avg_read_time_sec"] = df["avg_read_time"].apply(parse_duration_to_sec) if "avg_read_time" in df.columns else None
    df["likes"] = df["likes"].apply(parse_int) if "likes" in df.columns else None
    df["comments"] = df["comments"].apply(parse_int) if "comments" in df.columns else None
    df["revenue"] = df["revenue"].apply(parse_revenue) if "revenue" in df.columns else None

    keep_cols = [
        c for c in [
            "title",
            "publish_time",
            "content_type",
            "impressions",
            "reads",
            "ctr",
            "avg_read_time_sec",
            "likes",
            "comments",
            "revenue",
        ] if c in df.columns
    ]

    clean_df = df[keep_cols].copy()

    ensure_dir(settings.METRICS_DIR)
    clean_df.to_csv(output_file, index=False, encoding="utf-8-sig")
    return clean_df

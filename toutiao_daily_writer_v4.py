import ast
import json
from typing import Any

import toutiao_daily_writer_v4 as prev
import toutiao_daily_writer as base

# 修复日更读取时的飞书富文本脏值问题，并继承 v4 的研究型写作校验。

_ORIG_CLEAN_DF = base.clean_dataframe
_ORIG_ANALYZE = base.analyze_topic_system

VALID_THEMES = [
    "AI芯片/算力/数据中心",
    "Agent/自动化/企业入口",
    "岗位/就业/组织变化",
    "美国AI情报体系",
    "开源/商业化/平台竞争",
    "其他",
]


def _feishu_textify(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join([_feishu_textify(x) for x in value if _feishu_textify(x)]).strip()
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
        base.FIELDS["title"], base.FIELDS["content"], base.FIELDS["draft_title"], base.FIELDS["core_angle"],
        base.FIELDS["review_feedback"], base.FIELDS["good_points"], base.FIELDS["revision_advice"], base.FIELDS["theme_sub"],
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


base.clean_dataframe = clean_dataframe
base.analyze_topic_system = analyze_topic_system
prev.base.clean_dataframe = clean_dataframe
prev.base.analyze_topic_system = analyze_topic_system

if __name__ == "__main__":
    result = prev.run_daily_generation()
    print(json.dumps(result, ensure_ascii=False, indent=2) if result else "null")

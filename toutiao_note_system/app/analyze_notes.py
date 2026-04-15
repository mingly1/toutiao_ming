import os
import re
import pandas as pd
from app.config import settings
from app.utils import write_json

def detect_title_pattern(title: str):
    patterns = []
    if not isinstance(title, str):
        return patterns

    if "不是" in title and "而是" in title:
        patterns.append("不是-而是")
    elif "不是" in title:
        patterns.append("反转判断")

    if "为什么" in title and "却" in title:
        patterns.append("为什么-却")
    if "真正" in title:
        patterns.append("真正判断")
    if "可能不是" in title:
        patterns.append("可能不是")
    if "暴露了" in title:
        patterns.append("事件暴露问题")
    if "突然" in title:
        patterns.append("突然变化")
    return patterns

def build_analysis():
    merged_file = os.path.join(settings.MERGED_DIR, "toutiao_notes_full.csv")
    df = pd.read_csv(merged_file)

    df["likes"] = df["likes"].fillna(0)
    df["comments"] = df["comments"].fillna(0)
    df["reads"] = df["reads"].fillna(0)
    df["ctr"] = df["ctr"].fillna(0)
    df["avg_read_time_sec"] = df["avg_read_time_sec"].fillna(0)
    df["revenue"] = df["revenue"].fillna(0)

    df["score"] = (
        df["reads"] * 0.35 +
        df["ctr"] * 1000 * 0.25 +
        df["likes"] * 0.20 +
        df["comments"] * 0.10 +
        df["avg_read_time_sec"] * 0.05 +
        df["revenue"] * 100 * 0.05
    )

    top_df = df.sort_values("score", ascending=False).head(15).copy()
    top_titles = top_df["title"].tolist()

    pattern_counter = {}
    for title in top_titles:
        for p in detect_title_pattern(title):
            pattern_counter[p] = pattern_counter.get(p, 0) + 1

    hour_stats = {}
    if "publish_time" in df.columns:
        df["publish_hour"] = pd.to_datetime(df["publish_time"], errors="coerce").dt.hour
        hour_group = df.groupby("publish_hour")["score"].mean().dropna()
        hour_stats = {str(int(k)): round(float(v), 2) for k, v in hour_group.items()}

    top_topics_guess = []
    keyword_map = {
        "AI芯片/算力": ["芯片", "算力", "数据中心", "机房"],
        "Agent": ["Agent", "Manus"],
        "岗位/就业": ["岗位", "就业", "白领", "工资"],
        "中美AI竞争": ["中美", "美国", "中国", "五角大楼", "情报"],
        "企业入口/商业化": ["企业入口", "商业化", "产品", "大厂"],
    }

    for topic, kws in keyword_map.items():
        score_sum = 0
        hit = 0
        for _, row in df.iterrows():
            title = str(row.get("title", ""))
            if any(k in title for k in kws):
                score_sum += row["score"]
                hit += 1
        if hit > 0:
            top_topics_guess.append({
                "topic": topic,
                "avg_score": round(score_sum / hit, 2),
                "count": hit
            })

    top_topics_guess = sorted(top_topics_guess, key=lambda x: x["avg_score"], reverse=True)

    analysis = {
        "top_titles": top_titles,
        "top_title_patterns": pattern_counter,
        "best_publish_hours": hour_stats,
        "topic_performance_guess": top_topics_guess[:5],
        "writing_rules": {
            "title": [
                "优先使用判断型标题",
                "多使用不是……而是…… / 为什么……却…… / 真正……可能不是……",
                "避免纯资讯播报式标题"
            ],
            "opening": [
                "第一段直接给判断",
                "不要先复述背景"
            ],
            "body": [
                "正文围绕一个核心判断展开",
                "尽量用2-4段完成"
            ],
            "ending": [
                "结尾给明确结论，不要喊口号"
            ]
        }
    }

    output_file = os.path.join(settings.OUTPUTS_DIR, "note_analysis.json")
    write_json(output_file, analysis)
    return analysis

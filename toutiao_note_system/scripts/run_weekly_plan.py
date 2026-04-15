import json
from app.weekly_note_plan import generate_weekly_note_plan
from app.push_feishu import push_text

def main():
    plan = generate_weekly_note_plan()

    msg = "【下周头条笔记规划】\n\n"
    msg += "主线主题：\n"
    for idx, topic in enumerate(plan["main_topics"], 1):
        msg += f"{idx}. {topic}\n"

    msg += "\n每日建议：\n"
    for item in plan["daily_notes"]:
        msg += f"{item['day']}：{item['title']}\n"

    push_text(msg)
    print(json.dumps(plan, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()

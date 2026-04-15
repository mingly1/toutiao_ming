import json
from app.generate_daily_note import generate_daily_note
from app.push_feishu import push_text

def main():
    note = generate_daily_note(index=0)

    msg = "【今日候选头条笔记】\n\n"
    msg += f"标题：{note['title']}\n\n"
    msg += f"正文：\n{note['content']}"

    push_text(msg)
    print(json.dumps(note, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()

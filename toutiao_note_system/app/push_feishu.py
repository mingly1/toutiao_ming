import requests
from app.config import settings

def push_text(text: str):
    if not settings.FEISHU_WEBHOOK:
        raise ValueError("FEISHU_WEBHOOK 未配置")

    payload = {
        "msg_type": "text",
        "content": {
            "text": text
        }
    }

    resp = requests.post(settings.FEISHU_WEBHOOK, json=payload, timeout=20)
    resp.raise_for_status()
    return resp.json()

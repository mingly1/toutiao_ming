import os
from dotenv import load_dotenv

load_dotenv()

class Settings:
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-5.4-thinking")
    FEISHU_WEBHOOK = os.getenv("FEISHU_WEBHOOK", "")

    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR = os.path.join(BASE_DIR, "data")

    RAW_DIR = os.path.join(DATA_DIR, "raw")
    NOTES_DIR = os.path.join(DATA_DIR, "notes")
    METRICS_DIR = os.path.join(DATA_DIR, "metrics")
    MERGED_DIR = os.path.join(DATA_DIR, "merged")
    OUTPUTS_DIR = os.path.join(DATA_DIR, "outputs")
    FEEDBACK_DIR = os.path.join(DATA_DIR, "feedback")

settings = Settings()

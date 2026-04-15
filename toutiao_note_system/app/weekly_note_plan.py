import os
import json
import pandas as pd
from openai import OpenAI
from app.config import settings
from app.prompts import WEEKLY_NOTE_PLAN_PROMPT
from app.utils import read_json, write_json

client = OpenAI(api_key=settings.OPENAI_API_KEY)

def load_feedback():
    feedback_file = os.path.join(settings.FEEDBACK_DIR, "leader_feedback.csv")
    if not os.path.exists(feedback_file):
        return []
    df = pd.read_csv(feedback_file)
    return df.fillna("").to_dict(orient="records")

def generate_weekly_note_plan():
    merged_file = os.path.join(settings.MERGED_DIR, "toutiao_notes_full.csv")
    analysis_file = os.path.join(settings.OUTPUTS_DIR, "note_analysis.json")

    merged_df = pd.read_csv(merged_file)
    analysis = read_json(analysis_file)
    feedback = load_feedback()

    sample_notes = merged_df[["title", "publish_time", "content"]].fillna("").tail(20).to_dict(orient="records")

    payload = {
        "analysis": analysis,
        "sample_notes": sample_notes,
        "feedback": feedback[-20:]
    }

    resp = client.responses.create(
        model=settings.OPENAI_MODEL,
        input=[
            {"role": "system", "content": WEEKLY_NOTE_PLAN_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}
        ]
    )

    result = json.loads(resp.output_text)
    output_file = os.path.join(settings.OUTPUTS_DIR, "weekly_note_plan.json")
    write_json(output_file, result)
    return result

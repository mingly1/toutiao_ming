import os
import json
import pandas as pd
from openai import OpenAI
from app.config import settings
from app.prompts import DAILY_NOTE_PROMPT
from app.utils import read_json, write_json

client = OpenAI(api_key=settings.OPENAI_API_KEY)

def generate_daily_note(index: int = 0):
    plan_file = os.path.join(settings.OUTPUTS_DIR, "weekly_note_plan.json")
    merged_file = os.path.join(settings.MERGED_DIR, "toutiao_notes_full.csv")
    analysis_file = os.path.join(settings.OUTPUTS_DIR, "note_analysis.json")

    plan = read_json(plan_file)
    analysis = read_json(analysis_file)
    merged_df = pd.read_csv(merged_file)

    chosen_note = plan["daily_notes"][index]
    reference_notes = merged_df[["title", "content"]].fillna("").tail(10).to_dict(orient="records")

    payload = {
        "plan_note": chosen_note,
        "analysis": analysis,
        "reference_notes": reference_notes
    }

    resp = client.responses.create(
        model=settings.OPENAI_MODEL,
        input=[
            {"role": "system", "content": DAILY_NOTE_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}
        ]
    )

    result = json.loads(resp.output_text)
    output_file = os.path.join(settings.OUTPUTS_DIR, "daily_note_candidate.json")
    write_json(output_file, result)
    return result

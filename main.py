from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import os, json
from datetime import datetime
from zoneinfo import ZoneInfo
from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()

app = FastAPI()
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

class ExtractRequest(BaseModel):
    text: str
    now_iso: str
    tz: str  # e.g., "Asia/Karachi"

class ExtractResponse(BaseModel):
    title: str
    datetime_iso: Optional[str]  # absolute time in user tz, ISO8601
    offset_minutes: Optional[int]  # e.g., “30 before”
    ask_clarify: bool
    reason: str

SYSTEM_PROMPT = """You extract reminder intents from casual chat.
Return STRICT JSON with keys: title, datetime_iso, offset_minutes, ask_clarify, reason.
Rules:
- Interpret time relative to now (now_iso, tz).
- If the user said “30 min before”, set offset_minutes=30 and datetime_iso=the base event time.
- If time is ambiguous (“next Friday” with no hour), set ask_clarify=true, put reason.
- Title: short, human-friendly (e.g., "Meeting with Ali").
- datetime_iso must be full ISO with timezone offset (e.g., 2025-08-09T15:00:00+05:00).
- If only an offset like “in 2 hours”, set datetime_iso = resolved final reminder time and offset_minutes=null.
- If recurring or complex, still fill best single next occurrence; set ask_clarify=true.
Respond ONLY with JSON.
"""

def _clamp_iso(dt: datetime) -> str:
    return dt.isoformat()

@app.post("/extract", response_model=ExtractResponse)
def extract(req: ExtractRequest):
    try:
        # Validate now/tz
        now = datetime.fromisoformat(req.now_iso)
        tz = ZoneInfo(req.tz)
        now = now.astimezone(tz)
    except Exception:
        raise HTTPException(400, "Invalid now_iso or tz")

    user_prompt = json.dumps({
        "text": req.text,
        "now_iso": _clamp_iso(now),
        "tz": req.tz
    })

    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",  # fast + cheap; upgrade later if needed
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.2
        )
        content = resp.choices[0].message.content
        data = json.loads(content)
        # Minimal sanity checks
        for k in ["title", "ask_clarify", "reason"]:
            if k not in data:
                raise ValueError("Missing keys")

        return ExtractResponse(
            title=str(data.get("title", "")).strip() or "Reminder",
            datetime_iso=data.get("datetime_iso"),
            offset_minutes=data.get("offset_minutes"),
            ask_clarify=bool(data.get("ask_clarify")),
            reason=str(data.get("reason", ""))[:500]
        )
    except Exception as e:
        raise HTTPException(500, f"AI parse error: {e}")

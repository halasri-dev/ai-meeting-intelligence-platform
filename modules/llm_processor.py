import os
import json
import re
from datetime import datetime
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

# =========================================================
# GROQ CLIENT
# =========================================================

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

MODEL = "llama-3.3-70b-versatile"

SYSTEM_PROMPT = """
You are an expert meeting analyst for enterprise teams.
You receive a meeting transcript and extract structured information.

Return ONLY valid JSON in this exact format — no extra text, no markdown:
{
  "summary": "3-5 sentence professional summary of the meeting",
  "tasks": [
    {
      "task": "clear action item description",
      "owner": "first name of responsible person or Unassigned",
      "priority": "High or Medium or Low",
      "deadline": "YYYY-MM-DD or null"
    }
  ]
}

Rules:
- Only extract tasks that have a clear action verb
- High priority: urgent / asap / critical / immediately
- Low priority: later / low priority / whenever possible
- Medium priority: everything else
- Deadline null if not mentioned
- Owner Unassigned if unclear
- Do not fabricate tasks not in the transcript
""".strip()

# =========================================================
# MAIN PROCESSOR
# =========================================================

def process_meeting_transcript(transcript: str) -> dict:

    print("[llm] Calling Groq API...")

    try:

        if len(transcript) > 12000:
            transcript = transcript[:12000] + "\n[transcript truncated]"
            print("[llm] Transcript truncated to 12000 chars")

        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Transcript:\n\n{transcript}"
                },
            ],
            temperature=0.2,
            max_tokens=2000,
        )

        raw = response.choices[0].message.content.strip()

        result = _parse_json(raw)

        tasks = [
            {
                "task": str(t.get("task", "")).strip(),
                "owner": str(t.get("owner", "Unassigned")).strip(),
                "priority": _clean_priority(t.get("priority")),
                "deadline": _clean_deadline(t.get("deadline")),
            }
            for t in result.get("tasks", [])
            if str(t.get("task", "")).strip()
        ]

        print(f"[llm] Done — {len(tasks)} tasks extracted")

        return {
            "summary": result.get("summary", ""),
            "tasks": tasks,
        }

    except Exception as e:
        print(f"[llm] ERROR: {e}")
        return {
            "summary": "Meeting processed. AI analysis unavailable.",
            "tasks": [],
        }


def _parse_json(raw: str) -> dict:

    clean = re.sub(r"```(?:json)?\s*|\s*```", "", raw).strip()

    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        match = re.search(r'\{[\s\S]*\}', clean)
        if match:
            return json.loads(match.group())
        raise ValueError(f"Cannot parse JSON: {raw[:300]}")


def _clean_priority(value) -> str:
    v = str(value or "").strip().lower()
    if v == "high":
        return "High"
    if v == "low":
        return "Low"
    return "Medium"


def _clean_deadline(value) -> str | None:
    if not value or str(value).lower() in ("null", "none", "", "n/a"):
        return None
    try:
        datetime.strptime(str(value), "%Y-%m-%d")
        return str(value)
    except ValueError:
        return None


def process_manager_reply(reply: str) -> dict:
    return process_meeting_transcript(reply)
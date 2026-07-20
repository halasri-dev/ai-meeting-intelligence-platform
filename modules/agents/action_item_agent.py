import os

from dotenv import load_dotenv
from groq import Groq

from modules.agents.llm_json import parse_llm_json
from modules.agents.state import MeetingState

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = "llama-3.3-70b-versatile"

SYSTEM_PROMPT = """
You are the Action Item Agent in a meeting-intelligence pipeline. You
extract ONLY action items (tasks) from a meeting transcript — concrete
things someone must do. A separate Decision Tracker Agent handles
decisions the team already made, so leave those out unless the same
sentence also produced a clear, distinct action item.

Return ONLY valid JSON, no extra text, no markdown:
{
  "tasks": [
    {
      "text": "clear action item description",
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


def action_item_agent(state: MeetingState) -> dict:

    transcript = state.get("transcript", "")

    print("[action_item_agent] Calling Groq...")

    try:
        if len(transcript) > 12000:
            transcript = transcript[:12000] + "\n[transcript truncated]"
            print("[action_item_agent] Transcript truncated to 12000 chars")

        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Transcript:\n\n{transcript}"},
            ],
            temperature=0.2,
            max_tokens=2000,
        )

        raw = response.choices[0].message.content.strip()
        result = parse_llm_json(raw)

        tasks = [
            {
                "text": str(t.get("text", "")).strip(),
                "owner": str(t.get("owner", "Unassigned")).strip(),
                "priority": _clean_priority(t.get("priority")),
                "deadline": _clean_deadline(t.get("deadline")),
                "source_agent": "action_item",
            }
            for t in result.get("tasks", [])
            if str(t.get("text", "")).strip()
        ]

        print(f"[action_item_agent] Done — {len(tasks)} task(s) extracted")

        return {"raw_tasks": tasks}

    except Exception as e:
        print(f"[action_item_agent] ERROR: {e}")
        return {
            "raw_tasks": [],
            "errors": [f"action_item_agent failed: {e}"],
        }


def _clean_priority(value) -> str:
    v = str(value or "").strip().lower()
    if v == "high":
        return "High"
    if v == "low":
        return "Low"
    return "Medium"


def _clean_deadline(value):
    from datetime import datetime

    if not value or str(value).lower() in ("null", "none", "", "n/a"):
        return None
    try:
        datetime.strptime(str(value), "%Y-%m-%d")
        return str(value)
    except ValueError:
        return None

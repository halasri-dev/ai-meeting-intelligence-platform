import os
from datetime import datetime

from dotenv import load_dotenv
from groq import Groq

from modules.agents.deadline_resolver import resolve_deadline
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

The transcript may use anonymous speaker labels like "SPEAKER_00:",
"SPEAKER_01:" instead of names, when diarization ran but couldn't
identify who's who. When a task belongs to a SPEAKER_XX label, try to
resolve their real name from context — for example, if one speaker
says "Tanya, can you fix that?" and the very next turn is a different
speaker agreeing to do it, that next speaker is likely Tanya. Only
resolve a name when context genuinely supports it.

If you cannot resolve a real name, the owner MUST be exactly
"Unassigned" — never output a SPEAKER_XX label itself as the owner
value. For example, if the responsible speaker is only ever
identified as "SPEAKER_01" with no name ever mentioned for them
anywhere in the transcript, the correct owner is "Unassigned", NOT
"SPEAKER_01". A raw speaker label is not a name and must never appear
in the owner field.

Return ONLY valid JSON, no extra text, no markdown:
{
  "tasks": [
    {
      "text": "clear action item description",
      "owner": "first name of responsible person or Unassigned",
      "priority": "High or Medium or Low",
      "raw_deadline": "the deadline exactly as said in the transcript, or null"
    }
  ]
}

For raw_deadline, report the deadline phrase VERBATIM — "tomorrow",
"Friday", "by end of week", "next month", whatever was actually said.
Do NOT compute, convert, or resolve it into a calendar date yourself —
a separate deterministic step handles that using the real meeting
date as an anchor, which you don't have access to. Reporting the raw
phrase is the correct, complete answer for this field.

Rules:
- Only extract tasks that have a clear action verb
- High priority: urgent / asap / critical / immediately
- Low priority: later / low priority / whenever possible
- Medium priority: everything else
- raw_deadline null if no deadline was mentioned at all
- Never compute a date for raw_deadline — report the phrase as said
- Owner Unassigned if unclear, including an unresolved SPEAKER_XX label
- Do not guess a name for a SPEAKER_XX label unless context clearly
  supports it
- Never put a SPEAKER_XX label in the owner field — it is either a
  resolved real name or exactly "Unassigned", nothing else
- Do not fabricate tasks not in the transcript
""".strip()


def action_item_agent(state: MeetingState) -> dict:

    transcript = state.get("transcript", "")

    # Anchor for resolving relative deadlines. Falls back to today
    # when not provided (e.g. ad-hoc/standalone calls) -- api.py wires
    # the real meeting date through in the live pipeline.
    meeting_date_str = state.get("meeting_date")
    if meeting_date_str:
        anchor_date = datetime.strptime(meeting_date_str, "%Y-%m-%d")
    else:
        anchor_date = datetime.now()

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
                "deadline": resolve_deadline(t.get("raw_deadline"), anchor_date),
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

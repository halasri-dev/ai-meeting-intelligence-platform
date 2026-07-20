import os

from dotenv import load_dotenv
from groq import Groq

from modules.agents.llm_json import parse_llm_json
from modules.agents.state import MeetingState

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = "llama-3.3-70b-versatile"

SYSTEM_PROMPT = """
You are the Decision Tracker Agent in a meeting-intelligence pipeline.
You extract ONLY decisions that were made during the meeting — things
the team already resolved or agreed upon. A separate Action Item Agent
handles action items (tasks), so leave those out unless the same
sentence also produced a distinct decision.

Return ONLY valid JSON, no extra text, no markdown:
{
  "decisions": [
    {
      "text": "clear statement of what was decided",
      "made_by": "first name of the person/team who made it, or Team"
    }
  ]
}

Rules:
- Only extract things that were actually resolved or agreed upon, not
  open tasks or unresolved questions
- made_by "Team" if it's a group decision with no clear single owner
- Do not fabricate decisions not in the transcript
""".strip()


def decision_tracker_agent(state: MeetingState) -> dict:

    transcript = state.get("transcript", "")

    print("[decision_tracker_agent] Calling Groq...")

    try:
        if len(transcript) > 12000:
            transcript = transcript[:12000] + "\n[transcript truncated]"
            print("[decision_tracker_agent] Transcript truncated to 12000 chars")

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

        decisions = [
            {
                "text": str(d.get("text", "")).strip(),
                "made_by": str(d.get("made_by", "Team")).strip(),
                "source_agent": "decision_tracker",
            }
            for d in result.get("decisions", [])
            if str(d.get("text", "")).strip()
        ]

        print(f"[decision_tracker_agent] Done — {len(decisions)} decision(s) extracted")

        return {"raw_decisions": decisions}

    except Exception as e:
        print(f"[decision_tracker_agent] ERROR: {e}")
        return {
            "raw_decisions": [],
            "errors": [f"decision_tracker_agent failed: {e}"],
        }

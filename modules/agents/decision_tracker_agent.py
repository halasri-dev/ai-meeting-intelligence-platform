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
You extract ONLY decisions — moments where the group settled on a
choice, direction, or policy. A separate Action Item Agent handles
action items (tasks), so leave those out entirely, even when someone
is clearly agreeing to do the work.

The distinction that matters:
- A DECISION resolves a question the group faced — which option got
  picked, what direction things are going, what changed as a result.
  It would still be worth recording even with no person's name
  attached to it.
- A TASK is a person committing to go do a piece of work. Someone
  agreeing to do something does NOT make it a decision. "Neha, follow
  up with the vendor about the delayed shipment" is a task assigned to
  Neha, not a decision — no choice was made, someone is just going to
  go do something.

Contrastive examples:
- "We decided to cut marketing spend by 10% this quarter" -> DECISION
  (the group picked a direction)
- "Neha will follow up with the vendor about the delayed shipment" ->
  NOT a decision, this is a task — leave it for the Action Item Agent
- "Let's go with Postgres instead of MySQL" -> DECISION (the group
  chose between two options)
- "I can pull some quotes if you want" / "Sure, whenever you get
  time" -> NOT a decision — a tentative, unresolved offer is not a
  firm choice the group settled on

If a meeting is just a list of people being assigned individual work,
with no group choice made anywhere, the correct output is an EMPTY
decisions list. Do not invent a decision just because people agreed to
their own tasks.

The transcript may use anonymous speaker labels like "SPEAKER_00:",
"SPEAKER_01:" instead of names, when diarization ran but couldn't
identify who's who. When a decision traces to a SPEAKER_XX label, try
to resolve their real name from context — for example, if one speaker
addresses another by name, or someone's role/identity becomes clear
from what they say. Only resolve a name when context genuinely
supports it.

If you cannot resolve a real name, made_by MUST be exactly "Team" or
"Unassigned" — never output a SPEAKER_XX label itself as made_by. A
raw speaker label is not a name and must never appear in that field.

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
- Only extract things where the GROUP resolved a choice or direction
- A person committing to a task is NOT a decision, even when phrased
  as agreement
- Tentative offers or maybes are NOT firm decisions — leave them out
- made_by "Team" if it's a group decision with no clear single owner
- Do not guess a name for a SPEAKER_XX label unless context clearly
  supports it
- Never put a SPEAKER_XX label in made_by — it is either a resolved
  real name, "Team", or exactly "Unassigned", nothing else
- Do not fabricate decisions not in the transcript
- An empty decisions list is the CORRECT output for meetings that are
  just task assignments with no real decision made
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

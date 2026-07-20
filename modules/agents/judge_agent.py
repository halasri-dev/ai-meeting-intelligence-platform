import json
import os

from dotenv import load_dotenv
from groq import Groq

from modules.agents.llm_json import parse_llm_json
from modules.agents.state import MeetingState

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = "llama-3.3-70b-versatile"

SYSTEM_PROMPT = """
You are the Judge Agent in a meeting-intelligence pipeline. Two other
agents independently extracted items from the same meeting transcript:
an Action Item Agent (finds tasks) and a Decision Tracker Agent (finds
decisions). Their outputs sometimes overlap — the same real event gets
tagged as a task by one agent and a decision by the other. You resolve
each of these overlaps.

You will receive a JSON array of conflict pairs, each with an index, a
task extraction, and a decision extraction. For EACH conflict, decide:

- "task": this is really just an action item — the decision framing is
  a misread, discard it
- "decision": this is really just a decision that was made — no
  separate action item exists, discard the task
- "both": a decision was made AND it produced a genuine follow-up
  action item — keep both

Return ONLY valid JSON, no extra text, no markdown:
{
  "verdicts": [
    {
      "conflict_index": 0,
      "verdict": "task" or "decision" or "both",
      "reasoning": "one short sentence"
    }
  ]
}

Rules:
- Return exactly one verdict per conflict, using its given conflict_index
- Do not invent new tasks or decisions — only classify what's given
""".strip()


def judge_agent(state: MeetingState) -> dict:
    """LangGraph node: resolves task/decision conflicts flagged by
    detect_conflicts. Only meant to run when conflicts is non-empty —
    the conditional edge upstream handles that routing."""

    conflicts = state.get("conflicts", [])

    if not conflicts:
        print("[judge_agent] No conflicts to resolve — skipping")
        return {"judge_verdicts": []}

    print(f"[judge_agent] Resolving {len(conflicts)} conflict(s)...")

    payload = [
        {
            "conflict_index": i,
            "task": c["task"]["text"],
            "decision": c["decision"]["text"],
            "similarity": c["similarity"],
        }
        for i, c in enumerate(conflicts)
    ]

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(payload, indent=2)},
            ],
            temperature=0.1,
            max_tokens=1000,
        )

        raw = response.choices[0].message.content.strip()
        result = parse_llm_json(raw)

        verdicts = [
            {
                "conflict_index": int(v.get("conflict_index", i)),
                "verdict": _clean_verdict(v.get("verdict")),
                "reasoning": str(v.get("reasoning", "")).strip(),
            }
            for i, v in enumerate(result.get("verdicts", []))
        ]

        print(f"[judge_agent] Done — {len(verdicts)} verdict(s)")

        return {"judge_verdicts": verdicts}

    except Exception as e:
        print(f"[judge_agent] ERROR: {e} — defaulting to 'both' for all conflicts")
        return {
            "judge_verdicts": [
                {
                    "conflict_index": i,
                    "verdict": "both",
                    "reasoning": "Judge call failed — kept both to avoid data loss",
                }
                for i in range(len(conflicts))
            ]
        }


def _clean_verdict(value) -> str:
    v = str(value or "").strip().lower()
    if v in ("task", "decision", "both"):
        return v
    return "both"

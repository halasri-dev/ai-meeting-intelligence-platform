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
You are the Judge Agent in a meeting-intelligence pipeline. You
resolve two different kinds of conflicts flagged between items other
agents extracted from the same transcript.

1. TASK_VS_DECISION — an Action Item Agent and a Decision Tracker
   Agent both extracted something from the same real event: one calls
   it a task, the other calls it a decision. Decide:
   - "task": this is really just an action item — discard item_b
   - "decision": this is really just a decision — discard item_a
   - "both": a decision was made AND it produced a genuine follow-up
     action item — keep both

2. DECISION_VS_DECISION — the Decision Tracker extracted two decisions
   that look like they're resolving the same question, e.g. one is an
   initial proposal or position and the other is what the group
   actually settled on. Decide:
   - "first": item_a is the real, final decision — discard item_b
   - "second": item_b is the real, final decision — discard item_a
   - "both": on closer look these are genuinely different decisions,
     not the same question — keep both

You will receive a JSON array of conflicts, each with an index, a
type, item_a, and item_b. Answer using the verdict vocabulary that
matches the conflict's type.

Return ONLY valid JSON, no extra text, no markdown:
{
  "verdicts": [
    {
      "conflict_index": 0,
      "verdict": "one of: task, decision, both, first, second",
      "reasoning": "one short sentence"
    }
  ]
}

Rules:
- Return exactly one verdict per conflict, using its given conflict_index
- Use the verdict vocabulary for the conflict's type — task/decision/
  both for task_vs_decision, first/second/both for decision_vs_decision
- For decision_vs_decision, prefer the LATER decision as final unless
  the transcript clearly shows otherwise — meetings usually resolve
  competing proposals as the conversation goes on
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
            "type": c["type"],
            "item_a": c["item_a"]["text"],
            "item_b": c["item_b"]["text"],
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
    if v in ("task", "decision", "both", "first", "second"):
        return v
    return "both"

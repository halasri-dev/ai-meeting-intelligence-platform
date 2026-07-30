import itertools

from modules.agents.embeddings import cosine_similarity, embed_texts
from modules.agents.state import MeetingState

# INTERIM value, not calibrated. A guessed 0.75 default measured 0.454
# on a genuine task/decision conflict during smoke-testing (paraphrase
# across imperative vs. declarative framing scores lower with MiniLM
# than same-genre rewording does) — the eval harness must replace this
# with a real number once we have labeled meetings to tune against.
CONFLICT_THRESHOLD = 0.4

# Separate from CONFLICT_THRESHOLD — same-category (decision vs.
# decision) similarity has different characteristics than the
# cross-category comparison above, and there's no calibration data for
# it yet. Provisional, to be tuned against Meeting 2's Arjun/Meera case.
DECISION_CONFLICT_THRESHOLD = 0.5


def detect_conflicts(state: MeetingState) -> dict:
    """LangGraph node: flags two kinds of likely conflicts so the
    Judge only runs when there's something real to resolve —
    task_vs_decision (same event mislabeled by two different agents)
    and decision_vs_decision (two decisions that look like they're
    resolving the same question, e.g. a proposal vs. what actually got
    settled on)."""

    tasks = state.get("raw_tasks", [])
    decisions = state.get("raw_decisions", [])

    conflicts = []

    decision_vecs = embed_texts([d["text"] for d in decisions]) if decisions else None

    if tasks and decisions:
        task_vecs = embed_texts([t["text"] for t in tasks])

        for i, task in enumerate(tasks):
            for j, decision in enumerate(decisions):
                similarity = cosine_similarity(task_vecs[i], decision_vecs[j])

                if similarity >= CONFLICT_THRESHOLD:
                    conflicts.append({
                        "type": "task_vs_decision",
                        "item_a": task,
                        "item_b": decision,
                        "similarity": round(similarity, 3),
                    })

    if decisions and len(decisions) >= 2:
        for i, j in itertools.combinations(range(len(decisions)), 2):
            similarity = cosine_similarity(decision_vecs[i], decision_vecs[j])

            if similarity >= DECISION_CONFLICT_THRESHOLD:
                conflicts.append({
                    "type": "decision_vs_decision",
                    "item_a": decisions[i],
                    "item_b": decisions[j],
                    "similarity": round(similarity, 3),
                })

    print(
        f"[conflict_detector] {len(conflicts)} conflict(s) found "
        f"(task_vs_decision>={CONFLICT_THRESHOLD}, "
        f"decision_vs_decision>={DECISION_CONFLICT_THRESHOLD})"
    )

    return {"conflicts": conflicts}

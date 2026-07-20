from modules.agents.embeddings import cosine_similarity, embed_texts
from modules.agents.state import MeetingState

# INTERIM value, not calibrated. A guessed 0.75 default measured 0.454
# on a genuine task/decision conflict during smoke-testing (paraphrase
# across imperative vs. declarative framing scores lower with MiniLM
# than same-genre rewording does) — the eval harness must replace this
# with a real number once we have labeled meetings to tune against.
CONFLICT_THRESHOLD = 0.4


def detect_conflicts(state: MeetingState) -> dict:
    """LangGraph node: flags task/decision pairs that are likely the
    same underlying item, so the Judge only runs when there's a real
    disagreement to resolve."""

    tasks = state.get("raw_tasks", [])
    decisions = state.get("raw_decisions", [])

    if not tasks or not decisions:
        print("[conflict_detector] Nothing to compare — skipping")
        return {"conflicts": []}

    task_vecs = embed_texts([t["text"] for t in tasks])
    decision_vecs = embed_texts([d["text"] for d in decisions])

    conflicts = []

    for i, task in enumerate(tasks):
        for j, decision in enumerate(decisions):
            similarity = cosine_similarity(task_vecs[i], decision_vecs[j])

            if similarity >= CONFLICT_THRESHOLD:
                conflicts.append({
                    "task": task,
                    "decision": decision,
                    "similarity": round(similarity, 3),
                })

    print(
        f"[conflict_detector] {len(conflicts)} conflict(s) found "
        f"(threshold={CONFLICT_THRESHOLD})"
    )

    return {"conflicts": conflicts}

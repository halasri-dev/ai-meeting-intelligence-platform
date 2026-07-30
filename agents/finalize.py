from modules.agents.state import MeetingState


def finalize(state: MeetingState) -> dict:
    """LangGraph node: assembles final_tasks/final_decisions from the
    raw extractions, applying the Judge's verdict to any conflicting
    pairs — task_vs_decision or decision_vs_decision. Runs on both
    branches — when there were no conflicts it's just a pass-through
    merge.

    Known limitation: if a single decision appears in more than one
    conflict (e.g. 3+ competing decisions producing multiple pairs),
    each conflict is resolved independently and could double-add or
    disagree on that decision. Not handled yet — fine for the current
    2-decision test cases, needs revisiting once meetings with 3+
    decisions are run through this."""

    raw_tasks = state.get("raw_tasks", [])
    raw_decisions = state.get("raw_decisions", [])
    conflicts = state.get("conflicts", [])
    verdicts = state.get("judge_verdicts", [])

    verdict_by_index = {v["conflict_index"]: v["verdict"] for v in verdicts}

    resolved_task_ids = set()
    resolved_decision_ids = set()

    final_tasks = []
    final_decisions = []

    for i, conflict in enumerate(conflicts):
        verdict = verdict_by_index.get(i, "both")
        item_a, item_b = conflict["item_a"], conflict["item_b"]

        if conflict["type"] == "task_vs_decision":
            resolved_task_ids.add(id(item_a))
            resolved_decision_ids.add(id(item_b))

            if verdict in ("task", "both"):
                final_tasks.append(item_a)
            if verdict in ("decision", "both"):
                final_decisions.append(item_b)

        elif conflict["type"] == "decision_vs_decision":
            resolved_decision_ids.add(id(item_a))
            resolved_decision_ids.add(id(item_b))

            if verdict in ("first", "both"):
                final_decisions.append(item_a)
            if verdict in ("second", "both"):
                final_decisions.append(item_b)

    final_tasks.extend(t for t in raw_tasks if id(t) not in resolved_task_ids)
    final_decisions.extend(
        d for d in raw_decisions if id(d) not in resolved_decision_ids
    )

    print(
        f"[finalize] {len(final_tasks)} final task(s), "
        f"{len(final_decisions)} final decision(s)"
    )

    return {"final_tasks": final_tasks, "final_decisions": final_decisions}

from modules.agents.state import MeetingState


def finalize(state: MeetingState) -> dict:
    """LangGraph node: assembles final_tasks/final_decisions from the
    raw extractions, applying the Judge's verdict to any conflicting
    pairs. Runs on both branches — when there were no conflicts it's
    just a pass-through merge."""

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

        resolved_task_ids.add(id(conflict["task"]))
        resolved_decision_ids.add(id(conflict["decision"]))

        if verdict in ("task", "both"):
            final_tasks.append(conflict["task"])
        if verdict in ("decision", "both"):
            final_decisions.append(conflict["decision"])

    final_tasks.extend(t for t in raw_tasks if id(t) not in resolved_task_ids)
    final_decisions.extend(
        d for d in raw_decisions if id(d) not in resolved_decision_ids
    )

    print(
        f"[finalize] {len(final_tasks)} final task(s), "
        f"{len(final_decisions)} final decision(s)"
    )

    return {"final_tasks": final_tasks, "final_decisions": final_decisions}

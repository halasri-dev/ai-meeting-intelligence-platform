import operator
from typing import Annotated, Optional, TypedDict


class TaskItem(TypedDict):
    text: str
    owner: str
    priority: str
    deadline: Optional[str]
    source_agent: str


class DecisionItem(TypedDict):
    text: str
    made_by: str
    source_agent: str


class ConflictItem(TypedDict):
    type: str  # "task_vs_decision" | "decision_vs_decision"
    item_a: dict
    item_b: dict
    similarity: float


class JudgeVerdict(TypedDict):
    conflict_index: int
    # "task" | "decision" | "both" for task_vs_decision conflicts,
    # "first" | "second" | "both" for decision_vs_decision conflicts
    verdict: str
    reasoning: str


class MeetingState(TypedDict, total=False):
    transcript: str
    # ISO date (YYYY-MM-DD) the meeting actually happened -- the
    # anchor for resolving relative deadlines ("tomorrow", "Friday").
    # Falls back to today if not provided (see action_item_agent.py).
    meeting_date: str

    summary: str

    raw_tasks: list[TaskItem]
    raw_decisions: list[DecisionItem]

    conflicts: list[ConflictItem]
    judge_verdicts: list[JudgeVerdict]

    final_tasks: list[TaskItem]
    final_decisions: list[DecisionItem]

    errors: Annotated[list[str], operator.add]

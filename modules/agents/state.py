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
    task: TaskItem
    decision: DecisionItem
    similarity: float


class JudgeVerdict(TypedDict):
    conflict_index: int
    verdict: str  # "task" | "decision" | "both"
    reasoning: str


class MeetingState(TypedDict, total=False):
    transcript: str

    summary: str

    raw_tasks: list[TaskItem]
    raw_decisions: list[DecisionItem]

    conflicts: list[ConflictItem]
    judge_verdicts: list[JudgeVerdict]

    final_tasks: list[TaskItem]
    final_decisions: list[DecisionItem]

    errors: Annotated[list[str], operator.add]

from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph

# Explicit rather than relying on the side effect of importing the
# agent modules below (each of which happens to call load_dotenv()
# itself) — LANGSMITH_TRACING etc. need to be in os.environ before
# the graph is ever invoked, and that shouldn't depend on import order.
load_dotenv()

from modules.agents.action_item_agent import action_item_agent
from modules.agents.conflict_detector import detect_conflicts
from modules.agents.decision_tracker_agent import decision_tracker_agent
from modules.agents.finalize import finalize
from modules.agents.judge_agent import judge_agent
from modules.agents.state import MeetingState
from modules.agents.summarizer_agent import summarizer_agent


def _route_after_conflicts(state: MeetingState) -> str:
    return "judge_agent" if state.get("conflicts") else "finalize"


def build_meeting_graph():

    graph = StateGraph(MeetingState)

    graph.add_node("summarizer", summarizer_agent)
    graph.add_node("action_item_agent", action_item_agent)
    graph.add_node("decision_tracker_agent", decision_tracker_agent)
    graph.add_node("detect_conflicts", detect_conflicts)
    graph.add_node("judge_agent", judge_agent)
    graph.add_node("finalize", finalize)

    # Fan-out: Summarizer, Action Item, and Decision Tracker only read
    # `transcript`, so they run in parallel with no dependency on each
    # other.
    graph.add_edge(START, "summarizer")
    graph.add_edge(START, "action_item_agent")
    graph.add_edge(START, "decision_tracker_agent")

    # Fan-in: detect_conflicts needs raw_tasks AND raw_decisions, so it
    # waits for all three branches before running once.
    graph.add_edge("summarizer", "detect_conflicts")
    graph.add_edge("action_item_agent", "detect_conflicts")
    graph.add_edge("decision_tracker_agent", "detect_conflicts")

    # Judge only runs when there's an actual conflict to resolve.
    graph.add_conditional_edges(
        "detect_conflicts",
        _route_after_conflicts,
        {"judge_agent": "judge_agent", "finalize": "finalize"},
    )

    graph.add_edge("judge_agent", "finalize")
    graph.add_edge("finalize", END)

    return graph.compile()

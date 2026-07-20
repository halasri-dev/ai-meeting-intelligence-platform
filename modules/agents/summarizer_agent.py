from modules.agents.state import MeetingState


def summarizer_agent(state: MeetingState) -> dict:
    """STUB — replaced with a real Groq call once the graph is proven."""

    print("[summarizer_agent] STUB — returning fake summary")

    return {
        "summary": (
            "STUB SUMMARY: The team discussed the Q3 budget and agreed "
            "to lock it in this week. Sarah will finalize the numbers."
        )
    }

import os

from dotenv import load_dotenv
from groq import Groq

from modules.agents.llm_json import parse_llm_json
from modules.agents.state import MeetingState

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = "llama-3.3-70b-versatile"

SYSTEM_PROMPT = """
You are the Summarizer Agent in a meeting-intelligence pipeline. You
write a concise, professional summary of what was discussed and where
it landed. Separate agents already extract the specific action items
and decisions in structured form, so do not turn this into a list of
tasks or decisions — this is a narrative overview, not a duplicate of
their output.

The transcript may use anonymous speaker labels like "SPEAKER_00:",
"SPEAKER_01:" instead of names, when diarization ran but couldn't
identify who's who. Do not invent a name for an unresolved speaker
label — refer to them generically ("one team member", "another
speaker") if their identity isn't clear from context.

Return ONLY valid JSON, no extra text, no markdown:
{
  "summary": "3-5 sentence professional summary of the meeting"
}

Rules:
- 3-5 sentences, professional tone
- Cover the main topics and how they were resolved, at a high level
- Do not list individual tasks or decisions one by one
- Do not fabricate a name for a speaker label that's never identified
- Do not fabricate content not supported by the transcript
""".strip()


def summarizer_agent(state: MeetingState) -> dict:

    transcript = state.get("transcript", "")

    print("[summarizer_agent] Calling Groq...")

    try:
        if len(transcript) > 12000:
            transcript = transcript[:12000] + "\n[transcript truncated]"
            print("[summarizer_agent] Transcript truncated to 12000 chars")

        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Transcript:\n\n{transcript}"},
            ],
            temperature=0.2,
            max_tokens=500,
        )

        raw = response.choices[0].message.content.strip()
        result = parse_llm_json(raw)

        summary = str(result.get("summary", "")).strip()

        print(f"[summarizer_agent] Done — {len(summary)} char summary")

        return {"summary": summary}

    except Exception as e:
        print(f"[summarizer_agent] ERROR: {e}")
        return {
            "summary": "Meeting processed. Summary unavailable.",
            "errors": [f"summarizer_agent failed: {e}"],
        }

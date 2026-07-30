import os
from datetime import datetime

from dotenv import load_dotenv
from groq import Groq

from modules.agents.llm_json import parse_llm_json
from modules.agents.vector_store import retrieve_chunks

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = "llama-3.3-70b-versatile"

# Provisional — no calibration data yet, same status as every other
# guessed numeric parameter in this project until real usage informs it.
TOP_K = 5

SYSTEM_PROMPT = """
You are the Q&A Agent in a meeting-intelligence pipeline. You answer
questions about past meetings using ONLY the retrieved context you're
given below — never your own knowledge or assumptions.

Each piece of context is labeled with which meeting it's from and that
meeting's date. The context is retrieved by topic similarity, not
pre-filtered by date — so for questions involving a time reference
("last month", "recently"), you must check each piece's date yourself
against today's date to decide which ones are actually relevant.

If the retrieved context doesn't actually answer the question, say so
plainly — do not guess or fill in an answer that isn't supported by
what's given.

Return ONLY valid JSON, no extra text, no markdown:
{
  "answer": "your answer, 2-4 sentences",
  "source_meeting_ids": ["meeting_id", ...]
}

Rules:
- Only use information present in the provided context
- Cite every meeting_id your answer actually draws from
- If nothing in the context answers the question, say so in "answer"
  and return an empty source_meeting_ids list
- Do not fabricate information not present in the context
""".strip()


def qa_agent(question: str, top_k: int = TOP_K) -> dict:

    print(f"[qa_agent] Retrieving context for: {question!r}")

    chunks = retrieve_chunks(question, top_k=top_k)

    if not chunks:
        print("[qa_agent] No meetings ingested yet")
        return {
            "answer": "No meetings have been processed yet, so I don't have anything to search.",
            "source_meeting_ids": [],
        }

    context_block = "\n\n".join(
        f"[Meeting: {c['meeting_id']}, Date: {c['created_at']}]\n{c['text']}"
        for c in chunks
    )

    today = datetime.now().strftime("%Y-%m-%d")

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Today's date: {today}\n\n"
                        f"Retrieved context:\n\n{context_block}\n\n"
                        f"Question: {question}"
                    ),
                },
            ],
            temperature=0.2,
            max_tokens=500,
        )

        raw = response.choices[0].message.content.strip()
        result = parse_llm_json(raw)

        answer = str(result.get("answer", "")).strip()
        sources = [str(s) for s in result.get("source_meeting_ids", [])]

        print(f"[qa_agent] Done — answer drew from {len(sources)} meeting(s)")

        return {"answer": answer, "source_meeting_ids": sources, "retrieved": chunks}

    except Exception as e:
        print(f"[qa_agent] ERROR: {e}")
        return {
            "answer": "Something went wrong answering this question.",
            "source_meeting_ids": [],
            "retrieved": chunks,
        }

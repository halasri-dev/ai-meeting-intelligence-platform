import os
import re

import chromadb

from modules.agents.embeddings import embed_texts

CHROMA_PATH = os.path.join("data", "chroma")
COLLECTION_NAME = "meeting_transcripts"

# Provisional, like every other size guess in this project — tune once
# real long-form meetings show whether this is too coarse or too fine.
CHUNK_TARGET_CHARS = 800

_client = None
_collection = None


def _get_collection():

    global _client, _collection

    if _collection is None:
        os.makedirs(CHROMA_PATH, exist_ok=True)
        _client = chromadb.PersistentClient(path=CHROMA_PATH)
        # Explicit cosine space so returned distances are directly
        # comparable to cosine_similarity used everywhere else in this
        # project (1 - distance = similarity), rather than Chroma's L2
        # default.
        _collection = _client.get_or_create_collection(
            COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    return _collection


def chunk_transcript(transcript: str) -> list[str]:
    """Groups consecutive sentences into chunks up to
    CHUNK_TARGET_CHARS, never splitting mid-sentence. Short transcripts
    that already fit under the limit come back as a single chunk."""

    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", transcript.strip())
        if s.strip()
    ]

    if not sentences:
        return []

    chunks = []
    current = sentences[0]

    for sentence in sentences[1:]:
        if len(current) + 1 + len(sentence) <= CHUNK_TARGET_CHARS:
            current += " " + sentence
        else:
            chunks.append(current)
            current = sentence

    chunks.append(current)
    return chunks


def ingest_meeting(meeting_id: str, transcript: str, created_at: str):
    """Chunks and embeds a meeting's transcript for later cross-meeting
    retrieval. Called from api.py's pipeline right after a meeting is
    saved. Protects its own errors internally, same pattern as
    send_email/send_slack_notification — a vector-store hiccup should
    never mark the whole meeting as failed."""

    try:
        chunks = chunk_transcript(transcript)

        if not chunks:
            print(f"[vector_store] {meeting_id}: nothing to ingest (empty transcript)")
            return

        collection = _get_collection()
        vectors = embed_texts(chunks)

        ids = [f"{meeting_id}_chunk{i}" for i in range(len(chunks))]
        metadatas = [
            {"meeting_id": meeting_id, "chunk_index": i, "created_at": created_at}
            for i in range(len(chunks))
        ]

        collection.upsert(
            ids=ids,
            embeddings=vectors.tolist(),
            documents=chunks,
            metadatas=metadatas,
        )

        print(f"[vector_store] {meeting_id}: ingested {len(chunks)} chunk(s)")

    except Exception as e:
        print(f"[vector_store] ERROR ingesting {meeting_id}: {e}")


def retrieve_chunks(question: str, top_k: int = 5) -> list[dict]:
    """Cross-meeting semantic search — no meeting_id filter, so this
    searches every ingested meeting, not just one."""

    collection = _get_collection()
    count = collection.count()

    if count == 0:
        return []

    query_vec = embed_texts([question])[0]

    results = collection.query(
        query_embeddings=[query_vec.tolist()],
        n_results=min(top_k, count),
    )

    return [
        {
            "text": results["documents"][0][i],
            "meeting_id": results["metadatas"][0][i]["meeting_id"],
            "created_at": results["metadatas"][0][i]["created_at"],
            "similarity": round(1 - results["distances"][0][i], 3),
        }
        for i in range(len(results["ids"][0]))
    ]

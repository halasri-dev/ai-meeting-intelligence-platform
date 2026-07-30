"""
One-off diagnostic: logs EVERY (ground_truth, extracted, similarity)
pair across all 8 meetings -- not just pass/fail against
MATCH_THRESHOLD -- to a file, so threshold decisions are made from a
saved, inspectable distribution rather than memory of a terminal run.

Does not modify MATCH_THRESHOLD. Reuses GROUND_TRUTH from eval_score.py
so there's one source of truth for what's "correct" per meeting.
"""

import os
import sys
from datetime import datetime

# Explicit rather than relying on Python's "script's own directory
# goes on sys.path" behavior, which doesn't apply the same way to
# every invocation method -- same reasoning as the explicit
# load_dotenv() in agents/graph.py.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_SCRIPT_DIR))  # repo root: agents/, services/
sys.path.insert(0, _SCRIPT_DIR)  # this dir: eval_score.py

from agents.embeddings import cosine_similarity, embed_texts
from agents.graph import build_meeting_graph
from services.transcriber import transcribe_with_speakers
from eval_score import GROUND_TRUTH, MATCH_THRESHOLD

OUTPUT_PATH = os.path.join(_SCRIPT_DIR, "eval_match_scores.log")


def collect_pairs(number, label, gt_texts, ex_texts):
    if not gt_texts or not ex_texts:
        return []

    gt_vecs = embed_texts(gt_texts)
    ex_vecs = embed_texts(ex_texts)

    pairs = []
    for i, gt in enumerate(gt_texts):
        for j, ex in enumerate(ex_texts):
            sim = cosine_similarity(gt_vecs[i], ex_vecs[j])
            pairs.append({
                "meeting": number,
                "category": label,
                "similarity": sim,
                "ground_truth": gt,
                "extracted": ex,
            })
    return pairs


def main():
    graph = build_meeting_graph()
    all_pairs = []

    for number in range(1, 9):
        print(f"[meeting {number}] transcribing + running graph...")

        diarized = transcribe_with_speakers(os.path.join(_SCRIPT_DIR, "eval_audio", f"meeting{number}.mp3"))
        transcript = diarized["full_transcript"]

        result = graph.invoke({"transcript": transcript})
        gt = GROUND_TRUTH[number]

        all_pairs.extend(collect_pairs(
            number, "decision", gt["decisions"],
            [d["text"] for d in result["final_decisions"]],
        ))
        all_pairs.extend(collect_pairs(
            number, "task", [t["text"] for t in gt["tasks"]],
            [t["text"] for t in result["final_tasks"]],
        ))

    all_pairs.sort(key=lambda p: p["similarity"], reverse=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write(f"# Full ground-truth x extracted similarity distribution\n")
        f.write(f"# Generated: {datetime.now().isoformat()}\n")
        f.write(f"# Current MATCH_THRESHOLD: {MATCH_THRESHOLD}\n")
        f.write(f"# Total pairs: {len(all_pairs)}\n")
        f.write(f"# Sorted descending by similarity\n\n")

        for p in all_pairs:
            marker = "PASS" if p["similarity"] >= MATCH_THRESHOLD else "fail"
            f.write(
                f"{p['similarity']:.4f}  [{marker}]  meeting{p['meeting']}  "
                f"{p['category']}\n"
                f"    GT: {p['ground_truth']!r}\n"
                f"    EX: {p['extracted']!r}\n\n"
            )

    print(f"\nWrote {len(all_pairs)} pairs to {OUTPUT_PATH}")
    return all_pairs


if __name__ == "__main__":
    main()

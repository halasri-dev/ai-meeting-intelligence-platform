"""
One-off diagnostic: logs every (ground_truth_owner, extracted_owner,
item_text, transcript_line) triple where owner comparison failed,
across all 8 meetings -- full detail, not aggregate stats, saved to a
file so the failure distribution can be inspected and categorized
rather than re-derived from memory of a terminal run.

Does not change owners_match() or any scoring logic. Reuses
eval_score.py's real functions so this reflects the actual current
scoring behavior, not a reimplementation of it.
"""

import os
import sys
from datetime import datetime

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_SCRIPT_DIR))  # repo root: agents/, services/
sys.path.insert(0, _SCRIPT_DIR)  # this dir: eval_score.py

from agents.graph import build_meeting_graph
from services.transcriber import transcribe_with_speakers
from eval_score import GROUND_TRUTH, owners_match, greedy_match, split_sentences, find_relevant_line

OUTPUT_PATH = os.path.join(_SCRIPT_DIR, "eval_owner_mismatches.log")


def main():
    meeting_numbers = [int(a) for a in sys.argv[1:]] or list(range(1, 9))

    graph = build_meeting_graph()
    all_mismatches = []
    total_matched_tasks = 0
    total_correct = 0

    for number in meeting_numbers:
        print(f"[meeting {number}] transcribing + running graph...")

        diarized = transcribe_with_speakers(os.path.join(_SCRIPT_DIR, "eval_audio", f"meeting{number}.mp3"))
        transcript = diarized["full_transcript"]
        sentences = split_sentences(transcript)

        result = graph.invoke({"transcript": transcript})
        gt = GROUND_TRUTH[number]

        gt_task_texts = [t["text"] for t in gt["tasks"]]
        ex_task_texts = [t["text"] for t in result["final_tasks"]]

        task_matches, task_missed, task_extra = greedy_match(gt_task_texts, ex_task_texts)
        total_matched_tasks += len(task_matches)

        for gt_idx, ex_idx, sim in task_matches:
            gt_owner = gt["tasks"][gt_idx]["owner"]
            ex_owner = result["final_tasks"][ex_idx]["owner"]
            task_text = result["final_tasks"][ex_idx]["text"]

            if owners_match(gt_owner, ex_owner):
                total_correct += 1
            else:
                all_mismatches.append({
                    "meeting": number,
                    "text_similarity": round(sim, 3),
                    "gt_owner": gt_owner,
                    "ex_owner": ex_owner,
                    "gt_text": gt_task_texts[gt_idx],
                    "ex_text": task_text,
                    "transcript_line": find_relevant_line(task_text, sentences),
                })

        # also record tasks that never text-matched at all -- owner was
        # never compared for these, but worth surfacing since they're
        # invisible to the "owner accuracy" denominator entirely
        for i in task_missed:
            all_mismatches.append({
                "meeting": number,
                "text_similarity": None,
                "gt_owner": gt["tasks"][i]["owner"],
                "ex_owner": "(N/A -- ground truth task never matched to any extraction)",
                "gt_text": gt_task_texts[i],
                "ex_text": None,
                "transcript_line": None,
            })

    accuracy_pct = (
        f"{100 * total_correct / total_matched_tasks:.1f}%"
        if total_matched_tasks else "N/A (no tasks matched)"
    )

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write("# Owner attribution mismatch log\n")
        f.write(f"# Generated: {datetime.now().isoformat()}\n")
        f.write(f"# Owner accuracy: {total_correct}/{total_matched_tasks} "
                f"({accuracy_pct}) of TEXT-MATCHED tasks only\n")
        f.write(f"# Total mismatches logged (including never-matched tasks): "
                f"{len(all_mismatches)}\n\n")

        for m in all_mismatches:
            f.write(f"{'=' * 90}\n")
            f.write(f"meeting{m['meeting']}  "
                    f"text_similarity={m['text_similarity']}\n")
            f.write(f"  GT owner: {m['gt_owner']!r}\n")
            f.write(f"  EX owner: {m['ex_owner']!r}\n")
            f.write(f"  GT text:  {m['gt_text']!r}\n")
            f.write(f"  EX text:  {m['ex_text']!r}\n")
            f.write(f"  transcript line: {m['transcript_line']!r}\n\n")

    print(f"\nOwner accuracy: {total_correct}/{total_matched_tasks} ({accuracy_pct})")
    print(f"Wrote {len(all_mismatches)} mismatch entries to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

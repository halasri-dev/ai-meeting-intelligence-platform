"""
Eval harness scoring script.

Runs each eval_audio/meetingN.mp3 through: Whisper transcription (real,
same code path as production) -> the LangGraph agent graph directly
(bypassing FastAPI, DB writes, email/Slack/approval — those are
already proven working, this script isolates extraction accuracy).

Ground truth is hand-structured from eval-harness-scripts.md's prose
"Ground truth" blocks, not auto-parsed — parsing free text to validate
a free-text extractor would just be testing one fallible parser against
another.

Matching extracted items to ground truth uses cosine similarity over
the same MiniLM embeddings agents/conflict_detector.py already
uses, since wording won't match exactly.
"""

import difflib
import os
import re
import sys

import numpy as np

# eval/ is a subfolder -- repo root (where agents/, services/ live)
# needs to be on sys.path explicitly, since it's not the invoking
# script's own directory.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.embeddings import cosine_similarity, embed_texts
from agents.graph import build_meeting_graph
from services.transcriber import transcribe_with_speakers

AUDIO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_audio")

# Calibrated against 54 real ground-truth/extracted pairs across all 8
# meetings (25 known-same-item, 29 known-different), hand-classified
# and scored with the live embeddings. Lowest true positive: 0.462
# (Meeting 2's launch decision, reworded). Highest true negative
# (excluding one irreducible case below): 0.430. One negative pair
# scores 0.594 -- Meeting 4's "inform finance" vs. "model revenue
# impact", two genuinely distinct tasks that happen to share heavy
# topical overlap -- no threshold separates it from the lowest
# positives, since 0.594 > 0.462. 0.45 sits in the gap and
# misclassifies only that one unavoidable pair out of 54.
MATCH_THRESHOLD = 0.45

NAME_SIMILARITY_THRESHOLD = 0.75


def soundex(name: str) -> str:
    """Classic Soundex phonetic code, so names that sound alike but got
    transcribed differently through the TTS-to-Whisper round-trip
    ('Dev'/'Dave', 'Ishaan'/'Ishawn') still match. No stdlib
    implementation exists and the algorithm is ~15 lines, so it's
    written out here rather than adding a dependency for it."""

    name = re.sub(r"[^a-zA-Z]", "", name).upper()
    if not name:
        return ""

    codes = {
        "B": "1", "F": "1", "P": "1", "V": "1",
        "C": "2", "G": "2", "J": "2", "K": "2", "Q": "2", "S": "2", "X": "2", "Z": "2",
        "D": "3", "T": "3",
        "L": "4",
        "M": "5", "N": "5",
        "R": "6",
    }

    first_letter = name[0]
    result = first_letter
    prev_code = codes.get(first_letter, "")

    for ch in name[1:]:
        if ch in "HW":
            continue  # soft separator -- doesn't reset prev_code
        code = codes.get(ch, "")
        if code and code != prev_code:
            result += code
        prev_code = code

    return (result + "000")[:4]


def owners_match(gt_owner: str, ex_owner: str) -> bool:
    """Case-insensitive exact match, then phonetic (Soundex), then a
    fuzzy edit-distance fallback for non-phonetic spelling drift."""

    gt = gt_owner.strip().lower()
    ex = ex_owner.strip().lower()

    if gt == ex:
        return True

    if soundex(gt) == soundex(ex):
        return True

    return difflib.SequenceMatcher(None, gt, ex).ratio() >= NAME_SIMILARITY_THRESHOLD

# Hand-structured from eval-harness-scripts.md's "Ground truth" blocks.
GROUND_TRUTH = {
    1: {
        "decisions": [
            "Cut marketing spend by 10% this quarter to offset the hiring freeze",
            "Pause the new CRM rollout until Q4",
        ],
        "tasks": [
            {"text": "Renegotiate ad vendor contract, target 15% discount", "owner": "Rahul", "has_deadline": True},
            {"text": "Send updated budget sheet to finance", "owner": "Sana", "has_deadline": True},
        ],
    },
    2: {
        "decisions": [
            "Launch on the 15th as planned, no delay, with hotfix support ready",
        ],
        "tasks": [
            {"text": "On-call for hotfixes during the demo window", "owner": "Dev", "has_deadline": True},
            {"text": "Send risk list to Meera", "owner": "Arjun", "has_deadline": True},
        ],
        "note": "Judge must resolve to the FINAL decision only — not both Arjun's delay proposal and Meera's launch call",
    },
    3: {
        "decisions": [],
        "tasks": [
            {"text": "Email vendor about delayed shipment", "owner": "Neha", "has_deadline": True},
            {"text": "Book conference room for Thursday's review", "owner": "Neha", "has_deadline": True},
            {"text": "Update onboarding doc with new steps", "owner": "Vikram", "has_deadline": True},
            {"text": "Send client call recap", "owner": "Ishaan", "has_deadline": True},
        ],
        "note": "Zero decisions is intentional — tests against hallucinating a decision that isn't there",
    },
    4: {
        "decisions": [
            "Roll back the pricing change for the enterprise tier starting next month",
        ],
        "tasks": [
            {"text": "Model revenue impact of the pricing rollback and send to Devika", "owner": "Sam", "has_deadline": True},
        ],
    },
    5: {
        "decisions": [
            "Fix the N+1 query issue this sprint, not blocking the release",
        ],
        "tasks": [
            {"text": "Fix N+1 queries via eager loading", "owner": "Tanya", "has_deadline": False},
            {"text": "Write a postmortem on why the issue wasn't caught in code review", "owner": "Tanya", "has_deadline": True},
        ],
    },
    6: {
        "decisions": [],
        "tasks": [
            {"text": "Pull vendor quotes for fulfillment", "owner": "Aisha", "has_deadline": False},
        ],
        "note": "No firm decision AND no firm deadline are both intentional — tests against inventing either",
    },
    7: {
        "decisions": [
            "10% discount on the annual plan, renewals only, not new customers",
        ],
        "tasks": [
            {"text": "Update the sales deck", "owner": "Om", "has_deadline": True},
            {"text": "Update the pricing page copy for the renewal-only discount", "owner": "Priti", "has_deadline": True},
        ],
        "note": "Judge must resolve to Leela's FINAL call — not Om's 20% or Priti's objection",
    },
    8: {
        "decisions": [
            "Move standup to 9:30am, effective Monday",
            "Switch ticketing tool to Linear, migration next month",
            "Expense reports due by the 25th instead of month-end",
        ],
        "tasks": [
            {"text": "Handle the Linear migration", "owner": "IT", "has_deadline": False},
        ],
        "note": "IT's task has no fixed date given — tests against inventing one",
    },
}


def split_sentences(transcript: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", transcript.strip()) if s.strip()]


def find_relevant_line(task_text: str, sentences: list[str]) -> str:
    """Best-matching transcript sentence for a task, by embedding
    similarity — Whisper output has no speaker/line structure to key
    off of, so this is the only way to point back at "where this came
    from" for debugging."""

    if not sentences:
        return "(no transcript sentences found)"

    sent_vecs = embed_texts(sentences)
    task_vec = embed_texts([task_text])[0]
    sims = [cosine_similarity(task_vec, sent_vecs[i]) for i in range(len(sentences))]
    best_idx = int(np.argmax(sims))

    return sentences[best_idx]


def greedy_match(ground_truth_texts: list[str], extracted_texts: list[str]):
    """Best-match each ground-truth item to an unclaimed extracted item
    above MATCH_THRESHOLD. Returns (matches, missed_gt_indices, extra_extracted_indices)."""

    if not ground_truth_texts or not extracted_texts:
        return [], list(range(len(ground_truth_texts))), list(range(len(extracted_texts)))

    gt_vecs = embed_texts(ground_truth_texts)
    ex_vecs = embed_texts(extracted_texts)

    sims = np.array([
        [cosine_similarity(gt_vecs[i], ex_vecs[j]) for j in range(len(extracted_texts))]
        for i in range(len(ground_truth_texts))
    ])

    matches = []  # (gt_idx, ex_idx, similarity)
    claimed_ex = set()

    # sort all candidate pairs by similarity, descending, greedily assign
    candidates = sorted(
        (
            (sims[i, j], i, j)
            for i in range(len(ground_truth_texts))
            for j in range(len(extracted_texts))
        ),
        reverse=True,
    )

    claimed_gt = set()
    for sim, i, j in candidates:
        if sim < MATCH_THRESHOLD:
            break
        if i in claimed_gt or j in claimed_ex:
            continue
        matches.append((i, j, sim))
        claimed_gt.add(i)
        claimed_ex.add(j)

    missed_gt = [i for i in range(len(ground_truth_texts)) if i not in claimed_gt]
    extra_ex = [j for j in range(len(extracted_texts)) if j not in claimed_ex]

    return matches, missed_gt, extra_ex


def score_meeting(number: int, transcript: str, result: dict) -> dict:
    gt = GROUND_TRUTH[number]

    gt_decision_texts = gt["decisions"]
    ex_decision_texts = [d["text"] for d in result["final_decisions"]]

    gt_task_texts = [t["text"] for t in gt["tasks"]]
    ex_task_texts = [t["text"] for t in result["final_tasks"]]

    dec_matches, dec_missed, dec_extra = greedy_match(gt_decision_texts, ex_decision_texts)
    task_matches, task_missed, task_extra = greedy_match(gt_task_texts, ex_task_texts)

    # owner correctness among matched tasks
    owner_correct = 0
    owner_mismatches = []
    sentences = split_sentences(transcript)

    for gt_idx, ex_idx, _ in task_matches:
        gt_owner_raw = gt["tasks"][gt_idx]["owner"]
        ex_owner_raw = result["final_tasks"][ex_idx]["owner"]

        if owners_match(gt_owner_raw, ex_owner_raw):
            owner_correct += 1
        else:
            owner_mismatches.append({
                "gt_owner": gt_owner_raw,
                "ex_owner": ex_owner_raw,
                "task_text": result["final_tasks"][ex_idx]["text"],
                "relevant_line": find_relevant_line(
                    result["final_tasks"][ex_idx]["text"], sentences
                ),
            })

    # deadline "presence" correctness among matched tasks (not exact value —
    # see module docstring for why exact-value matching isn't meaningful here)
    deadline_presence_correct = 0
    for gt_idx, ex_idx, _ in task_matches:
        expects_deadline = gt["tasks"][gt_idx]["has_deadline"]
        got_deadline = result["final_tasks"][ex_idx]["deadline"] is not None
        if expects_deadline == got_deadline:
            deadline_presence_correct += 1

    return {
        "number": number,
        "note": gt.get("note"),
        "decisions": {
            "gt_count": len(gt_decision_texts),
            "extracted_count": len(ex_decision_texts),
            "matched": len(dec_matches),
            "missed": [gt_decision_texts[i] for i in dec_missed],
            "extra": [ex_decision_texts[j] for j in dec_extra],
        },
        "tasks": {
            "gt_count": len(gt_task_texts),
            "extracted_count": len(ex_task_texts),
            "matched": len(task_matches),
            "missed": [gt_task_texts[i] for i in task_missed],
            "extra": [ex_task_texts[j] for j in task_extra],
            "owner_correct": owner_correct,
            "owner_mismatches": owner_mismatches,
            "deadline_presence_correct": deadline_presence_correct,
        },
    }


def prf1(tp: int, gt_count: int, extracted_count: int):
    precision = tp / extracted_count if extracted_count else (1.0 if gt_count == 0 else 0.0)
    recall = tp / gt_count if gt_count else 1.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def main():
    meeting_numbers = [int(a) for a in sys.argv[1:]] or list(range(1, 9))

    graph = build_meeting_graph()
    all_scores = []

    for number in meeting_numbers:
        audio_path = f"{AUDIO_DIR}/meeting{number}.mp3"
        print(f"\n{'=' * 90}\n[meeting {number}] transcribing {audio_path} (speaker-aware)...")

        diarized = transcribe_with_speakers(audio_path)
        transcript = diarized["full_transcript"]
        print(f"  transcript ({len(transcript)} chars):\n{transcript}")

        result = graph.invoke({"transcript": transcript})
        score = score_meeting(number, transcript, result)
        all_scores.append(score)

        d, t = score["decisions"], score["tasks"]
        print(f"  decisions: {d['matched']}/{d['gt_count']} matched"
              f" (missed: {d['missed']}, extra: {d['extra']})")
        print(f"  tasks: {t['matched']}/{t['gt_count']} matched"
              f" (owner correct: {t['owner_correct']}/{t['matched']},"
              f" deadline-presence correct: {t['deadline_presence_correct']}/{t['matched']})")
        if t["missed"] or t["extra"]:
            print(f"    missed: {t['missed']}, extra: {t['extra']}")
        for mm in t["owner_mismatches"]:
            print(f"    OWNER MISMATCH: expected='{mm['gt_owner']}' got='{mm['ex_owner']}'"
                  f"\n      task: {mm['task_text']}"
                  f"\n      transcript line: {mm['relevant_line']}")
        if score["note"]:
            print(f"  NOTE: {score['note']}")

    # --- aggregate ---
    print(f"\n{'=' * 90}\nAGGREGATE\n{'=' * 90}")

    total_dec_tp = sum(s["decisions"]["matched"] for s in all_scores)
    total_dec_gt = sum(s["decisions"]["gt_count"] for s in all_scores)
    total_dec_ex = sum(s["decisions"]["extracted_count"] for s in all_scores)

    total_task_tp = sum(s["tasks"]["matched"] for s in all_scores)
    total_task_gt = sum(s["tasks"]["gt_count"] for s in all_scores)
    total_task_ex = sum(s["tasks"]["extracted_count"] for s in all_scores)

    total_owner_correct = sum(s["tasks"]["owner_correct"] for s in all_scores)
    total_deadline_correct = sum(s["tasks"]["deadline_presence_correct"] for s in all_scores)

    dec_p, dec_r, dec_f1 = prf1(total_dec_tp, total_dec_gt, total_dec_ex)
    task_p, task_r, task_f1 = prf1(total_task_tp, total_task_gt, total_task_ex)

    print(f"Decisions  — precision: {dec_p:.2f}  recall: {dec_r:.2f}  F1: {dec_f1:.2f}"
          f"  ({total_dec_tp}/{total_dec_gt} ground-truth decisions matched)")
    print(f"Tasks      — precision: {task_p:.2f}  recall: {task_r:.2f}  F1: {task_f1:.2f}"
          f"  ({total_task_tp}/{total_task_gt} ground-truth tasks matched)")
    print(f"Task owner accuracy (of matched tasks): {total_owner_correct}/{total_task_tp}")
    print(f"Task deadline-presence accuracy (of matched tasks): {total_deadline_correct}/{total_task_tp}")

    print("\nAll owner mismatches (consolidated):")
    for s in all_scores:
        for mm in s["tasks"]["owner_mismatches"]:
            print(f"  [meeting {s['number']}] expected='{mm['gt_owner']}' got='{mm['ex_owner']}'"
                  f"  |  task: {mm['task_text']}"
                  f"\n    transcript line: {mm['relevant_line']}")

    print("\nSpecial test-case results (meetings 2 & 7: Judge conflict resolution; "
          "3 & 6: no hallucinated decisions; 6 & 8: no invented deadlines):")
    for number in (n for n in (2, 3, 6, 7, 8) if n in meeting_numbers):
        s = next(x for x in all_scores if x["number"] == number)
        print(f"  Meeting {number}: decisions extracted = {s['decisions']['extracted_count']}"
              f" (expected {s['decisions']['gt_count']})"
              f"{' -- ' + s['note'] if s['note'] else ''}")


if __name__ == "__main__":
    main()

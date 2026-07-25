# Eval Harness Notes

Findings from calibrating and stress-testing the eval scoring logic
itself — kept separate from `PROMPTS.md` since these are about eval
methodology, not agent prompts.

---

## MATCH_THRESHOLD = 0.45 — confirmed via score distribution, not guessed

`eval_score.py`'s `greedy_match()` scores extracted tasks/decisions
against ground truth using cosine similarity over `all-MiniLM-L6-v2`
embeddings (`modules/agents/embeddings.py` — same shared singleton
`detect_conflicts` uses, different comparison: ground-truth-vs-extracted
here, task-vs-decision there).

Ran `eval_match_scores.py`, which logs *every* (ground_truth,
extracted, similarity) pair across all 8 meetings — not just
pass/fail — to `eval_match_scores.log`, so this is inspectable
evidence, not a remembered number.

**Result (54 pairs, most recent run):**
- Highest true negative (genuinely different items): **0.4298**
- Lowest true positive (same item, different wording): **0.4619**
- `MATCH_THRESHOLD = 0.45` sits correctly inside that gap.

**One known false positive, confirmed not fixable by threshold choice:**
Meeting 4 — "look into finance so they're not blindsided by the pricing
change rollback" scores **0.5198** against "Model revenue impact of the
pricing rollback and send to Devika." These are two genuinely distinct
tasks (the ground truth itself separately notes one as an "implied,
softer" action item), but they share enough topical vocabulary
("pricing," "rollback," Sam's line) that MiniLM scores them above
several *real* same-item pairs (0.4619, 0.4787, 0.4949). No threshold
value separates this cleanly from those — pushing the cutoff above
0.52 to exclude it would also reject genuine paraphrase matches sitting
just below it.

**Conclusion: this is a MiniLM topic-vs-task-identity limitation, not a
threshold-tuning problem.** A general-purpose sentence embedding model
tracks "what is this about" more reliably than "is this the same
specific real-world action" — fixing it for real would mean a
different retrieval approach (e.g. a cross-encoder reranker over the
top candidates, or a stricter matching signal beyond pure cosine
similarity), not a different number here.

Re-run anytime with `python eval_match_scores.py` — writes a fresh,
sorted, fully inspectable log without changing `MATCH_THRESHOLD`.

Separately, `CONFLICT_THRESHOLD` and `DECISION_CONFLICT_THRESHOLD` in
`modules/agents/conflict_detector.py` are a different comparison
context (cross-category task-vs-decision, and decision-vs-decision)
and remain provisional/uncalibrated — don't conflate their status with
this one.

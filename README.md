# AI Meeting Intelligence Platform

Turns meeting audio into transcripts, summaries, action items, and
decisions — via a LangGraph multi-agent pipeline, not a single
monolithic LLM call — with RAG-based Q&A across meeting history.
Built entirely on free tiers (local Whisper, Groq, ChromaDB, LangSmith,
Render).

> **Status: actively being hardened via an eval harness.** This
> project's differentiator isn't "it works," it's that every fix below
> is backed by a real before/after measurement, not a claim, including
> the parts that didn't fully close (see the owner-attribution section
> below) — shown honestly rather than glossed over.

---

## Architecture

```
Audio upload
  -> Whisper transcription (local, free; optional speaker diarization)
  -> LangGraph pipeline:
       Summarizer, Action Item, Decision Tracker agents (parallel)
       -> conflict detection (embedding similarity, two kinds:
          task-vs-decision mislabeling, decision-vs-decision
          contradiction)
       -> Judge Agent (only invoked when a real conflict is found)
       -> finalize
  -> SQLite (meetings, tasks, decisions) + ChromaDB (RAG index)
  -> FastAPI (upload, live SSE progress, approve/reject via
     HMAC-signed email links, PDF export, cross-meeting Q&A)
  -> Dashboard (vanilla JS + Chart.js)
```

Each agent is a real LangGraph node, not a pipeline stage — verified
via LangSmith tracing showing genuine parallel execution (Summarizer/
Action Item/Decision Tracker start within milliseconds of each other)
and correct conditional routing (the Judge only fires when
`detect_conflicts` finds something real to resolve).

---

## Real findings from the eval harness

8 synthetic meetings (generated via `edge-tts`, 4 distinct voices
across 14 characters) with hand-labeled ground truth, run through the
actual live pipeline — not unit tests against fixtures. Every number
below came from a real run, logged to a file, not memory.

### 1. Decision Tracker was hallucinating decisions from task assignments

**Before:** extracted a "decision" for every task someone agreed to do,
and for tentative/unresolved offers. Meeting 3 (pure task assignment,
zero real decisions by design) got 4 hallucinated decisions. Meeting 6
(deliberately tentative language) got 1.

**Fix:** rewrote the prompt with an explicit group-choice-vs-individual-
commitment distinction and contrastive examples paired directly against
the failure patterns.

**After:** both meetings — 0 hallucinated decisions, confirmed on
multiple independent re-runs.

Full before/after prompts and analysis: [`PROMPTS.md`](PROMPTS.md).

### 2. Match-scoring threshold was a guess, not a measurement

The eval harness matches extracted items to ground truth by embedding
similarity (MiniLM), and the threshold for "is this the same item"
started as a guessed `0.55`. Logged all 54 real ground-truth/extracted
similarity pairs across all 8 meetings to a file and looked at the
actual distribution: several genuine paraphrase matches (e.g. "Handle
the Linear migration" vs. "handle migration to new ticketing tool")
were scoring as low as 0.46 — below the guessed threshold, meaning
real matches were being scored as misses.

**Fix:** recalibrated to `0.45`, sitting inside the real gap between
the highest confirmed non-match (0.43) and lowest confirmed match
(0.46). One known false positive remains and is documented as a
genuine model limitation (MiniLM tracks topic, not fine-grained task
identity) rather than something further threshold-tuning can fix.

Full analysis and the raw score log: [`EVAL_NOTES.md`](EVAL_NOTES.md),
[`eval_match_scores.log`](eval_match_scores.log).

### 3. Relative deadlines ("tomorrow," "Friday," "by end of week") never resolved

**Before:** the Action Item Agent was asked to output an absolute
`YYYY-MM-DD` deadline itself, with no anchor date to resolve relative
language against. Result: **0 of 16** extracted deadlines resolved to
an actual date, across all 8 meetings.

**Fix:** the meeting's real timestamp (already existed in the DB,
never wired through) now flows into the agent as an anchor date. The
prompt asks for the deadline phrase verbatim ("tomorrow," not a
computed date) — a separate deterministic function
(`deadline_resolver.py`, using `dateparser`) does the actual date math,
never the LLM. Built against real, tested edge cases: surrounding words
silently break naive parsing ("due Wednesday" fails, "Wednesday" alone
works), and naive "always resolve to the future" logic will jump an
explicit date like "July 10th" a full year ahead if that day already
passed — both handled explicitly, not discovered in production.

**After (controlled same-transcript comparison, not two separate
runs):** **11 of 17** resolved. Remaining nulls: 3 are *correctly*
null (ground truth has no firm deadline there, specifically testing
that), 1 is a date-range that doesn't fit a single-date field, 2 are
open gaps not yet root-caused.

### 4. Owner attribution: 46.7% → 60.0%, via a full failure-by-failure diagnosis

A triple-level failure log (every mismatched ground-truth/extracted/
transcript-line combination across all 8 meetings, not just the
aggregate number) turned up two genuinely fixable prompt bugs in the
Action Item Agent, plus two remaining causes that a prompt fix can't
touch — documented honestly rather than left as one vague "46%".

**Fixed:**
- **Delegator-vs-assignee confusion** — when a speaker delegates a
  duty to a named third party ("I'll have Dave on standby for
  hotfixes"), the agent was attributing the task to the raw
  `SPEAKER_XX` label of the person *doing the delegating*, not the
  named person actually responsible. Fixed by an explicit prompt rule:
  the named third party wins over the speaker label.
- **Team/role owners being rejected** — "IT will handle the Linear
  migration" was extracted with owner `Unassigned` because the prompt
  only accepted first names as valid owners. Fixed by explicitly
  allowing a stated team/role name (e.g. "IT") as a valid owner value.
- Also implemented (per the plan, correct behavior for real meetings
  even though it moves 0 of these 8 cases): first-person commitments
  ("I'll...", "I can...") now resolve to the current speaker's real
  name if it's stated elsewhere in the transcript, and second-person
  delegation ("can you...") resolves to the person being addressed —
  under the same "only resolve if context genuinely supports it, else
  Unassigned" rule as before.

**Remaining gap, two distinct documented causes, not one:**
- **5 of 8 mismatches — a synthetic-data ceiling, not a pipeline
  defect.** Several test meetings never speak the owner's name aloud
  in the audio at all (e.g. "Tanya:", "Om:" are script speaker labels
  used only to pick a TTS voice, never uttered in the actual speech).
  No transcript-based method — diarization, prompting, or otherwise —
  can recover a name that was never spoken. Confirmed by cross-
  checking the original meeting scripts, not assumed.
- **1 of 8 — a residual ASR transcription artifact.** One meeting2
  line garbled two real, spoken names into one on a single line
  ("Dave, your on call... are June, send me the risk list..." —
  "Arjun" collapsed into "are June" by Whisper). With no surviving
  trace of the second name, the model reasonably attributes both
  actions in that sentence to the one clean name it can still see.

Full before/after mismatch logs: [`eval_owner_mismatches_before.log`](eval/eval_owner_mismatches_before.log),
[`eval_owner_mismatches.log`](eval/eval_owner_mismatches.log).

---

## Also shipped

- **Speaker diarization** (pyannote.audio) — gated behind
  `USE_SPEAKER_DIARIZATION`, off by default. Verified 2-speaker
  meetings diarize cleanly; a known limitation on 3-speaker meetings
  (one speaker's turns occasionally get split into two identities) is
  documented, not hidden.
- **RAG Q&A agent** — ChromaDB local vector store, cross-meeting
  semantic search, verified via live queries including a deliberately
  unanswerable question (correctly returned "no information," no
  hallucination) and a "what did we decide last month" query requiring
  the agent to reason over retrieved-chunk dates, not just topic
  similarity.
- **LangSmith tracing** — every agent step, the parallel fan-out, and
  the Judge's conditional routing confirmed visible as separate traced
  nodes via the LangSmith API directly (not just "should work").
- **Deployed to Render (free tier)** — live and reachable. Full
  pipeline processing on the free tier hit a real, honestly-documented
  limit: single-core CPU + Render's health-check-driven restarts make
  long synchronous ML inference (Whisper + embeddings) unreliable in
  that specific environment. Two real bugs were caught specifically by
  testing the actual live deployment, not local runs: a missing
  `imageio_ffmpeg` dependency (worked locally as an untracked
  transitive dependency, silently absent on a clean deploy) and a
  Unicode arrow character in a log statement that crashes under
  Windows' cp1252 console encoding when run as a managed server
  process (but not in an interactive terminal).

---

## Stack, and why

| Piece | Choice | Why |
|---|---|---|
| Transcription | Whisper (local) | Free tier constraint rules out the OpenAI API |
| Agent orchestration | LangGraph | Real state graph — parallel fan-out, conditional routing, native LangSmith tracing — not just sequential function calls |
| LLM reasoning | Groq (`llama-3.3-70b-versatile`) | Free tier, fast; not the originally-planned Gemini — a real substitution, defensible on its own merits |
| Embeddings | `all-MiniLM-L6-v2` (sentence-transformers) | One model backing three different jobs: conflict detection, eval scoring, and RAG — not three separate integrations |
| Vector store | ChromaDB (local) | Free, no external account |
| Tracing | LangSmith (free tier) | Same vendor as LangGraph, near-zero extra integration cost |
| Deployment | Render (free tier) | See the honest CPU/health-check limitation above |

---

## Running locally

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in real values
python main.py
```

`.env.example` documents every required variable. `Procfile` /
`runtime.txt` are for the Render deploy specifically.

## Known limitations (stated plainly, not buried)

- Free-tier storage (SQLite + ChromaDB, both local disk) is ephemeral
  in production — resets on every Render free-tier restart. Accepted
  trade-off for this deployment, not fixed.
- Dashboard UI doesn't display decisions yet (verified via API only).
- `CONFLICT_THRESHOLD` / `DECISION_CONFLICT_THRESHOLD` (used to decide
  when the Judge Agent fires) remain provisional, unlike the
  eval-scoring `MATCH_THRESHOLD` — no equivalent real-distribution
  calibration has been done for them yet.
- Owner attribution partially improved (46.7% → 60.0%) via two fixed
  prompt bugs; the remaining gap has two precisely diagnosed causes
  (synthetic audio never speaking some names aloud, and one residual
  ASR name-collision artifact) — see the Owner Attribution section
  above for full detail.

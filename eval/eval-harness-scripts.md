# Eval Harness Test Set: 8 Meeting Scripts + Ground Truth

Use these to generate audio via TTS, then run through your pipeline and score
output against the "ground truth" listed under each script.

---

## Meeting 1: Budget Cut Decision (simple, single speaker)
**Speakers:** Priya (Manager)

> "Okay team, quick sync on Q3 budget. We've decided to cut marketing spend by 10% this quarter to offset the hiring freeze. Rahul, I need you to renegotiate our ad vendor contract by Friday — get at least a 15% discount if you can. Also, we're pausing the new CRM rollout until Q4, that's decided. Sana, can you send the updated budget sheet to finance by end of day tomorrow?"

**Ground truth:**
- Decisions: (1) Cut marketing spend by 10% this quarter, (2) Pause CRM rollout until Q4
- Action items: Rahul — renegotiate ad vendor contract, 15% discount target, due Friday. Sana — send updated budget sheet to finance, due tomorrow EOD.

---

## Meeting 2: Multi-speaker Disagreement (tests Judge Agent)
**Speakers:** Arjun (Eng Lead), Meera (PM)

> Arjun: "I think we should delay the launch by two weeks, the API isn't stable enough."
> Meera: "We can't delay, the client demo is locked for the 15th. Let's launch with the current API and patch live if needed."
> Arjun: "Okay, fine, but I want it on record that this is risky. I'll have Dev on standby for hotfixes during the demo window."
> Meera: "Agreed. Dev, you're on call from the 14th to the 16th. Arjun, send me the risk list by tomorrow so I can flag it to the client."

**Ground truth:**
- Decision (final, after disagreement): Launch on the 15th as planned, no delay, with hotfix support ready — this is the KEY test case where two speakers initially conflict and Meera's call wins; your Judge Agent should resolve to the final decision, not both.
- Action items: Dev — on-call for hotfixes, 14th-16th. Arjun — send risk list to Meera, due tomorrow.

---

## Meeting 3: Dense Action Items, No Real Decisions
**Speakers:** Karan (Team Lead)

> "Alright, going around the room for updates. Neha, follow up with the vendor about the delayed shipment — email them today. Vikram, update the onboarding doc with the new steps, no rush but get it done this week. Ishaan, the client asked for a call recap — send that out by tomorrow morning. And someone needs to book the conference room for Thursday's review — Neha can you also handle that?"

**Ground truth:**
- Decisions: none (this is intentional — tests that the agent doesn't hallucinate decisions where there are none)
- Action items: Neha — email vendor about delayed shipment, today; also book conference room for Thursday. Vikram — update onboarding doc, this week. Ishaan — send client call recap, tomorrow morning.

---

## Meeting 4: Long Rambling Meeting (tests summarization under noise)
**Speakers:** Devika (Director), Sam (Analyst)

> Devika: "So before we get into the numbers, I just want to say the team's done a great job this quarter, really proud of everyone. Okay, Sam, walk us through the churn numbers."
> Sam: "Sure, so churn is at 4.2%, up from 3.8% last quarter. Main driver looks like the pricing change we made in May."
> Devika: "Right, that tracks with what support's been hearing too. Okay, decision — we're rolling back the pricing change for the enterprise tier starting next month. Sam, can you model the revenue impact of that rollback and send it to me by Wednesday?"
> Sam: "Yep, I'll also loop in finance so they're not blindsided."
> Devika: "Good call. Let's also revisit this in the next monthly review."

**Ground truth:**
- Decisions: Roll back pricing change for enterprise tier starting next month
- Action items: Sam — model revenue impact of rollback, send to Devika, due Wednesday; loop in finance proactively (implied, softer action item)

---

## Meeting 5: Technical Deep-Dive (domain-specific vocabulary)
**Speakers:** Tanya (Backend Eng), Farhan (Eng Manager)

> Tanya: "The latency issue is in the database layer, we're doing N+1 queries on the orders endpoint. I can fix it with eager loading, should take a day."
> Farhan: "Okay go ahead. Is this blocking the release?"
> Tanya: "Not blocking, but I'd rather fix it before we scale up traffic next month."
> Farhan: "Agreed, let's prioritize it this sprint then. Also, can you write up a short postmortem on why this wasn't caught in code review? Due end of week."

**Ground truth:**
- Decisions: Fix the N+1 query issue this sprint (prioritized, not blocking release)
- Action items: Tanya — fix N+1 queries via eager loading, ~1 day; write postmortem on review gap, due end of week

---

## Meeting 6: Short & Ambiguous (tests low-confidence handling)
**Speakers:** Rohan (Founder), Aisha (Ops)

> Rohan: "We might want to look at switching vendors for the fulfillment stuff, costs are getting weird."
> Aisha: "Yeah I've noticed that too. I can pull some quotes if you want."
> Rohan: "Sure, whenever you get time."

**Ground truth:**
- Decisions: none firm — this is intentional, tests whether your agent correctly flags this as LOW CONFIDENCE / tentative rather than stating a hard decision
- Action items: Aisha — pull vendor quotes (soft/no firm deadline — tests whether the agent invents a fake deadline, which it shouldn't)

---

## Meeting 7: Two Competing Decisions Resolved Later (tests Judge Agent again)
**Speakers:** Leela (VP), Om (Sales Lead), Priti (Marketing Lead)

> Om: "I really think we should discount the annual plan by 20% for Q4 to hit target."
> Priti: "That'll hurt our positioning though, we just repositioned as premium."
> Leela: "Let's split the difference — 10% discount, only for renewals, not new customers. That's final."
> Om: "Got it, I'll update the sales deck by Monday."
> Priti: "I'll update the pricing page copy to reflect the renewal-only discount, same deadline."

**Ground truth:**
- Decision (final): 10% discount, renewals only, not new customers — again tests correctly capturing the FINAL resolved decision, not the initial competing proposals
- Action items: Om — update sales deck, due Monday. Priti — update pricing page copy, due Monday.

---

## Meeting 8: Multiple Small Decisions Packed Together (tests extraction completeness)
**Speakers:** Nikhil (Ops Manager)

> "Quick fire round — we're moving standup to 9:30 instead of 9, effective Monday. We've also decided to switch our ticketing tool to Linear, IT will handle migration, no fixed date yet but sometime next month. Oh, and expense reports are now due by the 25th instead of end of month, decided that in yesterday's finance sync too. That's it, short one today."

**Ground truth:**
- Decisions: (1) Standup moved to 9:30am, effective Monday, (2) Switch ticketing tool to Linear, migration next month, (3) Expense reports due by 25th instead of month-end
- Action items: IT — handle Linear migration, no fixed date (tests handling of vague/no-deadline items correctly)

---

# How to convert these to audio

**Option: edge-tts (free, multiple voices, good quality)**

```bash
pip install edge-tts --break-system-packages

# List available voices to pick different ones per speaker
edge-tts --list-voices | grep en-

# Generate audio for meeting 1 (single speaker)
edge-tts --voice en-IN-NeerjaNeural --text "Okay team, quick sync on Q3 budget..." --write-media meeting1.mp3

# For multi-speaker meetings, generate each speaker's lines separately with
# different voices, then concatenate with a tool like ffmpeg or pydub
```

For multi-speaker scripts (Meetings 2, 4, 5, 6, 7), use a different voice per
speaker and stitch the clips together — this also gives your diarization
feature (once you re-enable it later) something real to test against.

# What to tell Claude Code once you have the audio files

> "I've generated 8 test meeting audio files with known ground-truth
> decisions/action items (in eval-harness-scripts.md). Build an eval script
> that: runs each through the pipeline, compares extracted decisions/action
> items against ground truth, and outputs a score (e.g. field-level
> precision/recall). Meetings 2 and 7 specifically test whether we correctly
> resolve conflicting statements to the final decision — meeting 6 tests
> whether we avoid hallucinating a firm decision/deadline when the source
> is ambiguous."
# Prompt Engineering Log

Real before/after cases from building this project's LangGraph agents,
each one caught by the eval harness rather than by inspection — kept
here because they're easy to lose track of once you've moved on to the
next bug, and they're genuinely useful to be able to walk through in
an interview.

---

## Decision Tracker Agent: hallucinating decisions from task assignments

**The bug:** the Decision Tracker Agent was extracting a "decision" for
every task where someone agreed to do something, and for tentative,
unresolved offers — neither of which is actually a decision. This
directly hurt precision (0.41 on the first full eval run) and failed
both meetings in the eval set specifically designed to catch it.

### Before

```
You are the Decision Tracker Agent in a meeting-intelligence pipeline.
You extract ONLY decisions that were made during the meeting — things
the team already resolved or agreed upon. A separate Action Item Agent
handles action items (tasks), so leave those out unless the same
sentence also produced a distinct decision.

Return ONLY valid JSON, no extra text, no markdown:
{
  "decisions": [
    {
      "text": "clear statement of what was decided",
      "made_by": "first name of the person/team who made it, or Team"
    }
  ]
}

Rules:
- Only extract things that were actually resolved or agreed upon, not
  open tasks or unresolved questions
- made_by "Team" if it's a group decision with no clear single owner
- Do not fabricate decisions not in the transcript
```

**Why this failed:** "things ... agreed upon" is ambiguous between "the
group agreed on a direction" (a real decision) and "a person agreed to
do a piece of work" (a task). The model read both as the same thing.

### The failure, concretely

**Meeting 3** — "Dense Action Items, No Real Decisions" (ground truth:
0 decisions, this meeting is intentionally pure task assignment):

> "Alright, going around the room for updates. Neha, follow up with the
> vendor about the delayed shipment — email them today. Vikram, update
> the onboarding doc with the new steps, no rush but get it done this
> week. Ishaan, the client asked for a call recap — send that out by
> tomorrow morning. And someone needs to book the conference room for
> Thursday's review — Neha can you also handle that?"

Extracted (wrong) — 4 decisions, every one just a task restated:
- "Neha will follow up with the vendor about the delayed shipment"
- "Vikram will update the onboarding doc with the new steps"
- "Ishawn will send the call recap to the client by tomorrow morning"
- "Neha will book the conference room for Thursday's review"

**Meeting 6** — "Short & Ambiguous" (ground truth: 0 decisions,
intentionally tentative/unresolved language):

> Rohan: "We might want to look at switching vendors for the fulfillment
> stuff, costs are getting weird."
> Aisha: "Yeah I've noticed that too. I can pull some quotes if you want."
> Rohan: "Sure, whenever you get time."

Extracted (wrong) — 1 decision:
- "to have someone pull quotes for switching vendors for the fulfillment staff"

A different flavor of the same underlying bug: a tentative, unresolved
offer ("I can... if you want") treated as a firm choice.

### After

```
You are the Decision Tracker Agent in a meeting-intelligence pipeline.
You extract ONLY decisions — moments where the group settled on a
choice, direction, or policy. A separate Action Item Agent handles
action items (tasks), so leave those out entirely, even when someone
is clearly agreeing to do the work.

The distinction that matters:
- A DECISION resolves a question the group faced — which option got
  picked, what direction things are going, what changed as a result.
  It would still be worth recording even with no person's name
  attached to it.
- A TASK is a person committing to go do a piece of work. Someone
  agreeing to do something does NOT make it a decision. "Neha, follow
  up with the vendor about the delayed shipment" is a task assigned to
  Neha, not a decision — no choice was made, someone is just going to
  go do something.

Contrastive examples:
- "We decided to cut marketing spend by 10% this quarter" -> DECISION
  (the group picked a direction)
- "Neha will follow up with the vendor about the delayed shipment" ->
  NOT a decision, this is a task — leave it for the Action Item Agent
- "Let's go with Postgres instead of MySQL" -> DECISION (the group
  chose between two options)
- "I can pull some quotes if you want" / "Sure, whenever you get
  time" -> NOT a decision — a tentative, unresolved offer is not a
  firm choice the group settled on

If a meeting is just a list of people being assigned individual work,
with no group choice made anywhere, the correct output is an EMPTY
decisions list. Do not invent a decision just because people agreed to
their own tasks.

Return ONLY valid JSON, no extra text, no markdown:
{
  "decisions": [
    {
      "text": "clear statement of what was decided",
      "made_by": "first name of the person/team who made it, or Team"
    }
  ]
}

Rules:
- Only extract things where the GROUP resolved a choice or direction
- A person committing to a task is NOT a decision, even when phrased
  as agreement
- Tentative offers or maybes are NOT firm decisions — leave them out
- made_by "Team" if it's a group decision with no clear single owner
- Do not fabricate decisions not in the transcript
- An empty decisions list is the CORRECT output for meetings that are
  just task assignments with no real decision made
```

(Later gained a third section handling anonymous `SPEAKER_XX` diarization
labels, added when speaker diarization was wired in — omitted here
since it's a separate concern from the hallucination fix. Current full
version: `modules/agents/decision_tracker_agent.py`.)

### What actually fixed it

Two things, not just "add examples":
1. **A definition that separates the two concepts by what kind of
   question they answer** — a decision resolves something the *group*
   faced; a task is an *individual* committing to work. The old prompt
   never drew that line.
2. **Contrastive examples paired directly against the real failure
   patterns** — not generic examples, but the literal phrasing that
   had just been shown to fail, on both sides of the line ("this looks
   like a decision but isn't" / "this is a decision even with no name
   attached").

### Result

Both meetings re-run live against the fixed prompt:

| | Meeting 3 decisions | Meeting 6 decisions |
|---|---|---|
| Before | 4 (expected 0) | 1 (expected 0) |
| After | 0 (expected 0) | 0 (expected 0) |

Confirmed twice more since: once in the full 8-meeting eval re-run
immediately after the fix, and again via a fresh standalone call
re-verifying Meeting 6 specifically. Both anti-hallucination test
cases have held on every run since.

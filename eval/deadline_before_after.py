"""
Controlled before/after comparison for relative-deadline resolution.

Transcribes each of the 8 eval meetings ONCE, then runs both the
last-committed Action Item Agent (no anchor date, LLM asked to compute
YYYY-MM-DD directly) and the new one (raw_deadline + deterministic
resolve_deadline against the real anchor) against the identical
transcript -- true apples-to-apples, not two separate live runs that
could differ due to transcription/LLM variance alone.
"""

import importlib.util
import os
import subprocess
import sys
import tempfile
from datetime import datetime

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_SCRIPT_DIR)
sys.path.insert(0, _REPO_ROOT)

from services.transcriber import transcribe_with_speakers

# Commit right before the deadline-resolver fix landed, at the path the
# Action Item Agent lived at back then (pre reorg into agents/) -- lets
# us diff old vs. new behavior against identical transcripts instead of
# relying on a hand-copied scratch file.
OLD_COMMIT_REF = "d1f3c40"
OLD_AGENT_PATH_AT_COMMIT = "modules/agents/action_item_agent.py"


def load_old_agent():
    old_source = subprocess.run(
        ["git", "show", f"{OLD_COMMIT_REF}:{OLD_AGENT_PATH_AT_COMMIT}"],
        capture_output=True, text=True, cwd=_REPO_ROOT, check=True,
    ).stdout

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", delete=False, encoding="utf-8"
    ) as tmp:
        tmp.write(old_source)
        tmp_path = tmp.name

    try:
        spec = importlib.util.spec_from_file_location("old_action_item_agent", tmp_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.action_item_agent
    finally:
        os.remove(tmp_path)


def main():
    from agents.action_item_agent import action_item_agent as new_agent

    old_agent = load_old_agent()

    # Fixed anchor so results are reproducible and reviewable, not tied
    # to whatever day this happens to run
    meeting_date = "2026-07-22"

    rows = []

    for number in range(1, 9):
        print(f"[meeting {number}] transcribing...")
        diarized = transcribe_with_speakers(os.path.join(_SCRIPT_DIR, "eval_audio", f"meeting{number}.mp3"))
        transcript = diarized["full_transcript"]

        state = {"transcript": transcript, "meeting_date": meeting_date}

        old_result = old_agent(state)
        new_result = new_agent(state)

        rows.append({
            "meeting": number,
            "old_tasks": old_result["raw_tasks"],
            "new_tasks": new_result["raw_tasks"],
        })

    output_path = os.path.join(_SCRIPT_DIR, "deadline_before_after.log")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("# Deadline resolution before/after -- controlled comparison\n")
        f.write(f"# Generated: {datetime.now().isoformat()}\n")
        f.write(f"# Anchor meeting_date used: {meeting_date}\n\n")

        total_old_null = total_old_nonnull = 0
        total_new_null = total_new_nonnull = 0

        for row in rows:
            f.write(f"{'=' * 90}\nMEETING {row['meeting']}\n{'=' * 90}\n")

            f.write(f"\nOLD (n={len(row['old_tasks'])}):\n")
            for t in row["old_tasks"]:
                f.write(f"  deadline={t['deadline']!r:15}  {t['text']}\n")
                if t["deadline"]:
                    total_old_nonnull += 1
                else:
                    total_old_null += 1

            f.write(f"\nNEW (n={len(row['new_tasks'])}):\n")
            for t in row["new_tasks"]:
                f.write(f"  deadline={t['deadline']!r:15}  {t['text']}\n")
                if t["deadline"]:
                    total_new_nonnull += 1
                else:
                    total_new_null += 1

            f.write("\n")

        f.write(f"{'=' * 90}\nTOTALS\n{'=' * 90}\n")
        f.write(f"OLD: {total_old_nonnull} resolved, {total_old_null} null "
                f"(of {total_old_nonnull + total_old_null} tasks)\n")
        f.write(f"NEW: {total_new_nonnull} resolved, {total_new_null} null "
                f"(of {total_new_nonnull + total_new_null} tasks)\n")

    print(f"\nOLD: {total_old_nonnull} resolved / {total_old_null} null")
    print(f"NEW: {total_new_nonnull} resolved / {total_new_null} null")
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()

"""
Generates TTS audio for the 8 meeting scripts in eval-harness-scripts.md
using edge-tts, so the eval harness has real audio (not just raw text)
to run through the actual pipeline.

Parses the markdown directly rather than hardcoding the scripts here,
so editing eval-harness-scripts.md (wording, ground truth, adding a
9th meeting) doesn't require touching this file too.

Uses edge_tts's async Python API instead of shelling out to the CLI
shown in eval-harness-scripts.md — the dialogue has apostrophes and
nested quotes ("isn't", "We've") that are a headache to pass through
a shell command safely; calling the library directly sidesteps that
entirely.
"""

import asyncio
import os
import re
import shutil
from pathlib import Path

import edge_tts
from pydub import AudioSegment

PROJECT_DIR = Path(__file__).parent
SCRIPT_PATH = PROJECT_DIR / "eval-harness-scripts.md"
OUTPUT_DIR = PROJECT_DIR / "eval_audio"
TMP_DIR = OUTPUT_DIR / "_tmp_clips"

# Exactly 4 voices, per spec. Speaker names get mapped onto these
# round-robin in order of first appearance (see assign_voices), so the
# same person keeps the same voice across every meeting they appear in.
VOICE_POOL = [
    "en-IN-NeerjaNeural",   # female
    "en-IN-PrabhatNeural",  # male
    "en-US-AriaNeural",     # female
    "en-US-GuyNeural",      # male
]

GAP_MS = 400  # silence between speaker turns, for a natural conversational pace


def _ensure_ffmpeg():
    """Same PATH-injection pattern modules/transcriber.py already uses —
    pydub also just shells out to ffmpeg under the hood for mp3 export."""

    import imageio_ffmpeg

    ffmpeg_dir = os.path.dirname(imageio_ffmpeg.get_ffmpeg_exe())
    if ffmpeg_dir not in os.environ.get("PATH", ""):
        os.environ["PATH"] = ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")


def parse_meetings(md_text: str) -> list[dict]:
    """Splits eval-harness-scripts.md into per-meeting (speaker, line)
    turns, handling both single-speaker (one unattributed quote block)
    and multi-speaker ("Name: ..." per line) formats."""

    raw_sections = re.split(r"\n## Meeting (\d+): (.*)\n", md_text)[1:]

    meetings = []

    for i in range(0, len(raw_sections), 3):
        number = int(raw_sections[i])
        title = raw_sections[i + 1].strip()
        body = raw_sections[i + 2].split("\n---")[0]

        speakers_match = re.search(r"\*\*Speakers:\*\*\s*(.+)", body)
        declared = speakers_match.group(1) if speakers_match else ""
        sole_speaker = re.split(r"[,(]", declared)[0].strip() if declared else None

        quote_lines = [
            line.strip()[1:].strip()
            for line in body.splitlines()
            if line.strip().startswith(">")
        ]

        turns = []
        for line in quote_lines:
            m = re.match(r'^(\w+):\s*"?(.+?)"?$', line)
            if m:
                turns.append((m.group(1), m.group(2)))
            else:
                text = line.strip().strip('"')
                if text:
                    turns.append((sole_speaker, text))

        meetings.append({"number": number, "title": title, "turns": turns})

    return meetings


def assign_voices(meetings: list[dict]) -> dict[str, str]:
    """Round-robin over VOICE_POOL in order of first appearance, so the
    same speaker name always maps to the same voice everywhere."""

    voice_map = {}
    next_idx = 0

    for meeting in meetings:
        for speaker, _ in meeting["turns"]:
            if speaker not in voice_map:
                voice_map[speaker] = VOICE_POOL[next_idx % len(VOICE_POOL)]
                next_idx += 1

    return voice_map


async def synthesize_line(text: str, voice: str, out_path: Path):
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(str(out_path))


async def generate_clips(meeting: dict, voice_map: dict) -> list[Path]:
    clip_paths = []

    for i, (speaker, text) in enumerate(meeting["turns"]):
        voice = voice_map[speaker]
        clip_path = TMP_DIR / f"m{meeting['number']}_{i:02d}_{speaker}.mp3"
        await synthesize_line(text, voice, clip_path)
        clip_paths.append(clip_path)

    return clip_paths


def stitch_clips(clip_paths: list[Path], output_path: Path):
    combined = AudioSegment.empty()
    silence = AudioSegment.silent(duration=GAP_MS)

    for i, path in enumerate(clip_paths):
        combined += AudioSegment.from_mp3(path)
        if i < len(clip_paths) - 1:
            combined += silence

    combined.export(output_path, format="mp3")


async def main():
    _ensure_ffmpeg()

    OUTPUT_DIR.mkdir(exist_ok=True)
    TMP_DIR.mkdir(exist_ok=True)

    md_text = SCRIPT_PATH.read_text(encoding="utf-8")
    meetings = parse_meetings(md_text)

    assert len(meetings) == 8, f"expected 8 meetings, parsed {len(meetings)}"

    voice_map = assign_voices(meetings)

    print(f"Parsed {len(meetings)} meetings, {len(voice_map)} distinct speakers, "
          f"{len(VOICE_POOL)} voices:\n")
    for speaker, voice in voice_map.items():
        print(f"  {speaker:<10} -> {voice}")

    for meeting in meetings:
        print(f"\n[meeting {meeting['number']}] {meeting['title']} "
              f"({len(meeting['turns'])} line(s))")

        clip_paths = await generate_clips(meeting, voice_map)
        output_path = OUTPUT_DIR / f"meeting{meeting['number']}.mp3"
        stitch_clips(clip_paths, output_path)

        print(f"  -> {output_path}")

    shutil.rmtree(TMP_DIR)
    print(f"\nDone. 8 files written to {OUTPUT_DIR}")


if __name__ == "__main__":
    asyncio.run(main())

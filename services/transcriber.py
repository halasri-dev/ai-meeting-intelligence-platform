import os
import time
import requests
from dotenv import load_dotenv

load_dotenv()

PROVIDER = os.getenv("TRANSCRIBE_PROVIDER", "whisper")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
S3_BUCKET = os.getenv("S3_BUCKET", "")

# =========================================================
# FFMPEG PATH — inject before Whisper runs
# =========================================================

def _ensure_ffmpeg():
    try:
        import imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        ffmpeg_dir = os.path.dirname(ffmpeg_exe)
        if ffmpeg_dir not in os.environ.get("PATH", ""):
            os.environ["PATH"] = ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")
        print(f"[transcriber] ffmpeg path set: {ffmpeg_dir}")
    except Exception as e:
        print(f"[transcriber] ffmpeg setup warning: {e}")

# =========================================================
# WHISPER MODEL — cached singleton
# =========================================================

_whisper_model = None


def _get_whisper_model():

    global _whisper_model

    if _whisper_model is None:

        try:
            import whisper
        except ImportError:
            raise RuntimeError("Run: pip install openai-whisper")

        model_name = os.getenv("WHISPER_MODEL", "base")
        print(f"[transcriber] Loading Whisper '{model_name}'...")
        _whisper_model = whisper.load_model(model_name)
        print("[transcriber] Whisper model cached")

    return _whisper_model


# =========================================================
# WHISPER TRANSCRIPTION
# =========================================================

def _transcribe_whisper(audio_path: str) -> str:

    _ensure_ffmpeg()

    model = _get_whisper_model()

    print(f"[transcriber] Transcribing: {audio_path}")

    result = model.transcribe(audio_path)
    transcript = result["text"].strip()

    print(f"[transcriber] Done — {len(transcript.split())} words")

    return transcript


# =========================================================
# AWS TRANSCRIBE
# =========================================================

def _upload_to_s3(audio_path: str, meeting_id: str) -> str:

    import boto3

    s3 = boto3.client("s3", region_name=AWS_REGION)
    key = f"audio/{meeting_id}/{os.path.basename(audio_path)}"
    s3.upload_file(audio_path, S3_BUCKET, key)

    return f"s3://{S3_BUCKET}/{key}"


def _transcribe_aws(audio_path: str, meeting_id: str) -> str:

    import boto3

    transcribe = boto3.client("transcribe", region_name=AWS_REGION)
    s3_uri = _upload_to_s3(audio_path, meeting_id)

    safe_id = meeting_id.replace("_", "-")
    job_name = f"meeting-{safe_id}"

    try:
        transcribe.delete_transcription_job(TranscriptionJobName=job_name)
        time.sleep(2)
    except Exception:
        pass

    ext = os.path.splitext(audio_path)[-1].replace(".", "").lower()
    format_map = {
        "mp3": "mp3", "mp4": "mp4", "wav": "wav",
        "flac": "flac", "ogg": "ogg", "m4a": "mp4",
    }

    transcribe.start_transcription_job(
        TranscriptionJobName=job_name,
        Media={"MediaFileUri": s3_uri},
        MediaFormat=format_map.get(ext, "mp3"),
        LanguageCode="en-US",
    )

    for _ in range(60):
        time.sleep(10)
        job = transcribe.get_transcription_job(
            TranscriptionJobName=job_name
        )["TranscriptionJob"]

        status = job["TranscriptionJobStatus"]

        if status == "COMPLETED":
            url = job["Transcript"]["TranscriptFileUri"]
            data = requests.get(url, timeout=30).json()
            return data["results"]["transcripts"][0]["transcript"]

        elif status == "FAILED":
            raise RuntimeError(
                f"AWS Transcribe failed: {job.get('FailureReason')}"
            )

    raise TimeoutError("AWS Transcribe timed out")


# =========================================================
# SPEAKER-AWARE TRANSCRIPTION
# =========================================================

def transcribe_with_speakers(audio_path: str) -> dict:

    from services.speaker_diarizer import diarize_audio

    _ensure_ffmpeg()

    print("[transcriber] Running speaker diarization...")
    speaker_segments = diarize_audio(audio_path)

    model = _get_whisper_model()
    print("[transcriber] Running Whisper...")
    result = model.transcribe(audio_path, verbose=False)

    merged = []

    for ws in result["segments"]:

        best_speaker = "UNKNOWN"
        best_overlap = 0

        for ds in speaker_segments:
            overlap = (
                min(ws["end"], ds["end"])
                - max(ws["start"], ds["start"])
            )
            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = ds["speaker"]

        merged.append({
            "speaker": best_speaker,
            "start": round(ws["start"], 2),
            "end": round(ws["end"], 2),
            "text": ws["text"].strip(),
        })

    full_transcript = "\n".join(
        f"{s['speaker']}: {s['text']}" for s in merged
    )

    print("[transcriber] Speaker-aware transcription complete")

    return {
        "full_transcript": full_transcript,
        "segments": merged,
    }


# =========================================================
# MAIN PUBLIC FUNCTION
# =========================================================

def transcribe_audio(audio_path: str, meeting_id: str = None) -> str:

    if not meeting_id:
        import uuid
        meeting_id = uuid.uuid4().hex[:8]

    if PROVIDER == "aws":
        print("[transcriber] Using AWS Transcribe")
        return _transcribe_aws(audio_path, meeting_id)

    print("[transcriber] Using Whisper")
    return _transcribe_whisper(audio_path)
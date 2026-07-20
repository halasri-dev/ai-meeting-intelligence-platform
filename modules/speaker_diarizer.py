import os
import torch
from dotenv import load_dotenv

load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")

_pipeline = None


def _get_pipeline():

    global _pipeline

    if _pipeline is None:

        from pyannote.audio import Pipeline

        print("[diarizer] Loading pyannote pipeline...")

        _pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=HF_TOKEN,
        )

        print("[diarizer] Pipeline loaded")

    return _pipeline


def diarize_audio(audio_path: str) -> list:

    import librosa

    pipeline = _get_pipeline()

    waveform, sample_rate = librosa.load(
        audio_path, sr=16000, mono=True
    )

    waveform = torch.tensor(waveform).unsqueeze(0)

    diarization = pipeline({
        "waveform": waveform,
        "sample_rate": sample_rate,
    })

    segments = [
        {
            "speaker": speaker,
            "start": round(turn.start, 2),
            "end": round(turn.end, 2),
        }
        for turn, _, speaker
        in diarization.itertracks(yield_label=True)
    ]

    print(f"[diarizer] {len(segments)} segments detected")

    return segments
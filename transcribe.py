# /// script
# requires-python = ">=3.10"
# dependencies = ["faster-whisper>=1.1"]
# ///
"""Transcribe an audio file via faster-whisper: KB-Whisper for Swedish, stock Whisper otherwise.
Usage: uv run transcribe.py AUDIO OUT.txt
Env: MEETING_MODEL_SV (default KBLab/kb-whisper-large), MEETING_MODEL (default large-v3-turbo),
MEETING_LANG (default auto; e.g. "sv" to force)."""

import os
import subprocess
import sys
import time

import numpy as np
from faster_whisper import WhisperModel

audio, out = sys.argv[1], sys.argv[2]
model_sv = os.environ.get("MEETING_MODEL_SV", "KBLab/kb-whisper-large")
model_multi = os.environ.get("MEETING_MODEL", "large-v3-turbo")
lang = os.environ.get("MEETING_LANG", "auto")
t0 = time.time()
# Decode with ffmpeg (avoids PyAV version issues): 16 kHz mono float32.
pcm = subprocess.run(
    [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-i",
        audio,
        "-f",
        "s16le",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-",
    ],
    check=True,
    capture_output=True,
).stdout
samples = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768.0


def load(model_id):
    return WhisperModel(
        model_id, device="cpu", compute_type="int8", cpu_threads=os.cpu_count() or 8
    )


model = None
if lang == "auto":
    # The stock model detects: KB-Whisper labels English speech as Swedish (p=1.0).
    model = load(model_multi)
    lang, p, _ = model.detect_language(samples, vad_filter=True, language_detection_segments=3)
    print(f"detected language {lang} (p={p:.2f})", file=sys.stderr)
if lang == "sv":
    model = load(model_sv)
elif model is None:
    model = load(model_multi)
segments, info = model.transcribe(
    samples,
    language=lang,
    vad_filter=True,
    condition_on_previous_text=False,
    beam_size=5,
)


def ts(s):
    return f"{int(s // 3600):02d}:{int(s % 3600 // 60):02d}:{int(s % 60):02d}"


with open(out, "w") as f:
    f.writelines(f"[{ts(seg.start)}] {seg.text.strip()}\n" for seg in segments)
print(
    f"transcribed {info.duration:.0f}s audio in {time.time() - t0:.0f}s ({info.language})",
    file=sys.stderr,
)

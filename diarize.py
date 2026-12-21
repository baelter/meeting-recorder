# /// script
# requires-python = ">=3.10"
# dependencies = ["sherpa-onnx==2.0.1", "numpy==2.5.4"]
# ///
"""Label transcript lines with speakers (sherpa-onnx diarization, CPU).
Stereo recordings: left = your mic, right = call audio. Mono recordings count as mic only.
Usage:
  uv run diarize.py turns AUDIO TURNS.json             find who speaks when (CPU, runs during transcription)
  uv run diarize.py label AUDIO TRANSCRIPT TURNS.json  rewrite TRANSCRIPT with speaker labels
  uv run diarize.py enroll [SECONDS]                   record your voice from the mic (default 45 s)
Env: MEETING_DIARIZE_DIR (models + voiceprint, default ~/.local/share/meeting-diarize),
MEETING_CLUSTER_THRESHOLD (default 0.4, higher = fewer speakers),
MEETING_VOICEPRINT_MIN (default 0.5, cosine similarity needed to call a voice yours),
MEETING_ME (default Me, the label for your voice)."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import sherpa_onnx

SR = 16000
DATA = Path(os.environ.get("MEETING_DIARIZE_DIR", Path.home() / ".local/share/meeting-diarize"))
THRESHOLD = float(os.environ.get("MEETING_CLUSTER_THRESHOLD", "0.4"))
VOICEPRINT_MIN = float(os.environ.get("MEETING_VOICEPRINT_MIN", "0.5"))
REL = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
SEG_TAR = (
    f"{REL}/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
    "24615ee884c897d9d2ba09bb4d30da6bb1b15e685065962db5b02e76e4996488",
)
EMB_URL = (
    f"{REL}/speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx",
    "e9848563da86f263117134dfd7ad63c92355b37de492b55e325400c9d9c39012",
)
SEG = DATA / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx"
EMB = DATA / "wespeaker_en_voxceleb_resnet34_LM.onnx"
VOICEPRINT = DATA / "voiceprint.npy"
ME = os.environ.get("MEETING_ME", "Me")
CHANNELS = ("mic", "call")
LINE = re.compile(r"^\[(\d+):(\d+):(\d+)\] (.*)$")
MIN_VOICEPRINT_SECONDS = 10
THREADS = min(8, os.cpu_count() or 4)


def download(url_sha, dest):
    url, sha = url_sha
    tmp = dest.with_suffix(dest.suffix + ".part")
    # The timeout covers each read, so a stalled download fails instead of blocking meeting-process.
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    got = hashlib.sha256(tmp.read_bytes()).hexdigest()
    if got != sha:
        tmp.unlink()
        raise SystemExit(f"checksum mismatch for {url}: got {got}, want {sha}")
    tmp.rename(dest)


def fetch_models():
    DATA.mkdir(parents=True, exist_ok=True)
    if not SEG.exists():
        tar = DATA / "segmentation.tar.bz2"
        download(SEG_TAR, tar)
        with tarfile.open(tar) as t:
            t.extractall(DATA, filter="data")
        tar.unlink()
    if not EMB.exists():
        download(EMB_URL, EMB)


def load_audio(audio):
    """Returns float32 samples shaped (n, channels) at 16 kHz."""
    ch = int(
        subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=channels",
                "-of",
                "csv=p=0",
                audio,
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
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
            "-ar",
            str(SR),
            "-",
        ],
        check=True,
        capture_output=True,
    ).stdout
    x = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768.0
    return x.reshape(-1, ch)[:, :2]


def extractor():
    cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(EMB), num_threads=THREADS)
    if not cfg.validate():
        raise SystemExit(f"invalid embedding config: {EMB}")
    return sherpa_onnx.SpeakerEmbeddingExtractor(cfg)


def embed(ext, x):
    s = ext.create_stream()
    s.accept_waveform(SR, np.ascontiguousarray(x))
    s.input_finished()
    v = np.array(ext.compute(s))
    return v / np.linalg.norm(v)


def diarize(x):
    """Returns [(start, end, cluster)] for one channel."""
    cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(SEG)),
            num_threads=THREADS,
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(EMB), num_threads=THREADS),
        clustering=sherpa_onnx.FastClusteringConfig(num_clusters=-1, threshold=THRESHOLD),
        min_duration_on=0.3,
        min_duration_off=0.5,
    )
    if not cfg.validate():
        raise SystemExit("invalid diarization config")
    result = sherpa_onnx.OfflineSpeakerDiarization(cfg).process(np.ascontiguousarray(x))
    return [(r.start, r.end, r.speaker) for r in result.sort_by_start_time()]


def parse(path):
    lines = []
    for raw in Path(path).read_text().splitlines():
        m = LINE.match(raw)
        if m and not raw.startswith("#"):
            h, mi, s, text = m.groups()
            lines.append((int(h) * 3600 + int(mi) * 60 + int(s), text))
    return lines


def assign(lines, x, turns, duration):
    """Returns one (channel, cluster) key per line, or None when no turn overlaps it."""
    keys = []
    for i, (t0, _) in enumerate(lines):
        t1 = lines[i + 1][0] if i + 1 < len(lines) else duration
        t1 = max(t1, t0 + 1)
        seg = x[int(t0 * SR) : int(t1 * SR)]
        # The louder channel wins: the call channel never carries your own voice.
        ch = int(np.argmax((seg**2).sum(axis=0))) if seg.shape[1] > 1 and len(seg) else 0
        overlap = {}
        for a, b, c in turns[ch]:
            o = min(b, t1) - max(a, t0)
            if o > 0:
                overlap[c] = overlap.get(c, 0) + o
        keys.append((ch, max(overlap, key=overlap.get)) if overlap else None)
    return keys


def cluster_audio(x, turns, ch, cluster, limit=60):
    parts, total = [], 0.0
    for a, b, c in sorted(turns[ch], key=lambda t: t[1] - t[0], reverse=True):
        if c == cluster and total < limit:
            parts.append(x[int(a * SR) : int(b * SR), ch])
            total += b - a
    return np.concatenate(parts) if parts else np.zeros(0, np.float32)


def find_me(x, turns, talk, has_call):
    """Returns (key, reason) for your voice, or (None, "")."""
    mic = {k: v for k, v in talk.items() if k[0] == 0}
    if VOICEPRINT.exists():
        vp, ext = np.load(VOICEPRINT), extractor()
        scores = {
            k: float(embed(ext, cluster_audio(x, turns, *k)) @ vp)
            for k, v in mic.items()
            if v >= MIN_VOICEPRINT_SECONDS
        }
        if scores:
            best = max(scores, key=scores.get)
            if scores[best] >= VOICEPRINT_MIN:
                return best, f"voiceprint {scores[best]:.2f}"
        return None, ""
    if has_call and mic:
        return max(mic, key=mic.get), "only voice on the mic channel" if len(
            mic
        ) == 1 else "most talk on mic"
    return None, ""


def has_sound(x):
    """True when at least 1 % of one-second windows are above -45 dBFS."""
    n = len(x) // SR
    if n == 0:
        return False
    rms = np.sqrt((x[: n * SR].reshape(n, SR) ** 2).mean(axis=1))
    return (rms > 10 ** (-45 / 20)).mean() >= 0.01


def find_turns(audio, out):
    fetch_models()
    x = load_audio(audio)
    turns = [diarize(x[:, ch]) if has_sound(x[:, ch]) else [] for ch in range(x.shape[1])]
    Path(out).write_text(json.dumps(turns))


def label(audio, transcript, turns_file):
    fetch_models()
    x = load_audio(audio)
    duration = len(x) / SR
    turns = json.loads(Path(turns_file).read_text())
    lines = parse(transcript)
    if not lines:
        raise SystemExit(f"no timestamped lines in {transcript}")
    keys = assign(lines, x, turns, duration)
    talk = {}
    for i, k in enumerate(keys):
        if k:
            end = lines[i + 1][0] if i + 1 < len(lines) else duration
            talk[k] = talk.get(k, 0) + end - lines[i][0]
    has_call = any(k[0] == 1 for k in talk)
    me, why = find_me(x, turns, talk, has_call)
    names, n = {}, 0
    for k in keys:
        if k and k not in names:
            if k == me:
                names[k] = ME
            else:
                n += 1
                names[k] = f"S{n}"
    summary = "; ".join(
        f"{names[k]} ({CHANNELS[k[0]]}, {talk[k] / 60:.0f} min{', ' + why if k == me else ''})"
        for k in sorted(names, key=lambda k: -talk[k])
    )
    out = [f"# speakers: {summary}; ? = no speaker found"]
    out += [
        f"[{t // 3600:02d}:{t % 3600 // 60:02d}:{t % 60:02d}] {names.get(k, '?')}: {text}"
        for (t, text), k in zip(lines, keys)
    ]
    Path(transcript).write_text("\n".join(out) + "\n")
    print(f"labelled {len(lines)} lines: {summary}", file=sys.stderr)


def enroll(seconds):
    fetch_models()
    print(
        f"Read any text aloud in your normal voice for {seconds} s. Recording now.", file=sys.stderr
    )
    pcm = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-f",
            "pulse",
            "-i",
            "default",
            "-t",
            str(seconds),
            "-ac",
            "1",
            "-ar",
            str(SR),
            "-f",
            "s16le",
            "-",
        ],
        check=True,
        capture_output=True,
    ).stdout
    x = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768.0
    np.save(VOICEPRINT, embed(extractor(), x))
    print(f"saved {VOICEPRINT}", file=sys.stderr)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "turns":
        find_turns(sys.argv[2], sys.argv[3])
    elif len(sys.argv) == 5 and sys.argv[1] == "label":
        label(sys.argv[2], sys.argv[3], sys.argv[4])
    elif len(sys.argv) in (2, 3) and sys.argv[1] == "enroll":
        enroll(int(sys.argv[2]) if len(sys.argv) == 3 else 45)
    else:
        raise SystemExit(__doc__)

# Meeting recorder

Records your meetings on a Linux laptop, transcribes them on your own machine and writes a summary note with Claude. The audio never leaves your machine. Only the transcript goes to Claude.

- Records your mic and the system audio (PipeWire or PulseAudio).
- Transcribes with whisper.cpp on the GPU (Vulkan), or with faster-whisper on the CPU as a fallback. Swedish uses KB-Whisper (KBLab). English and all other languages use Whisper large-v3-turbo. The stock model detects the language from 3 clips at 25, 50 and 75 % of the recording. KB-Whisper can't do this: it labels English speech as Swedish.
- Labels speakers with sherpa-onnx (CPU) while whisper transcribes.
- Deletes the audio after transcription. Keeps raw transcripts for 30 days.
- Can start and stop by itself for Google Meet, Slack huddles and Tuple calls.

Tell participants that you record. In many places that is the law.

## Privacy

Transcripts and notes hold what people said in private meetings. Never make them public.

- The audio stays on your machine. `meeting-process` deletes it after transcription.
- The transcript goes to Claude for the summary. Nothing else leaves your machine.
- Raw transcripts stay in `$MEETING_DIR/raw/` for 30 days. Then `meeting-process` deletes them.
- `meeting-guard` runs before each recording and before each summary. It refuses a `MEETING_DIR` in this clone, or in a git repo with a remote that anyone can read. A private remote on any host is fine, and so is a remote that is a folder on your own machine. The guard checks the remote with an anonymous `git ls-remote`. Sometimes it can't check the remote (e.g., you're offline). Then it allows a remote that it checked as private in the last 24 hours, and refuses all others.
- The `.gitignore` of this repo allows only the tool's own files.

## Commands

- `meeting-record`: toggle. Start records to `$MEETING_DIR/raw/`. Stop runs `meeting-process` in the background.
  Also `start [label] [--auto]`, `stop`, `status` and `status-json` (for a status bar).
- `meeting-process AUDIO`: transcribes, labels the speakers, deletes the audio, then runs the summary command.
- `meeting-summarize TRANSCRIPT START [SOURCE]`: the default summary command. `claude -p` writes `$MEETING_DIR/<start>-<slug>.md`. If you connected Google Calendar in Claude, it gets the title and attendees from the event.
- `meeting-guard DIR`: exits 1 if notes in `DIR` could become public. See [Privacy](#privacy).
- `meeting-autodetect`: a loop that starts and stops recordings for calls. Run it with `meeting-autodetect.service`.

## Install

Needs: `ffmpeg`, `pactl`, `notify-send`, [`uv`](https://docs.astral.sh/uv/), [Claude Code](https://claude.com/claude-code) (`claude`). `meeting-autodetect` also uses `hyprctl` to read Meet window titles. Without Hyprland it still detects calls, but it names Meet calls "Browser call".

```sh
git clone https://github.com/baelter/meeting-recorder ~/src/meeting-recorder
cd ~/src/meeting-recorder
ln -sf "$PWD"/meeting-{record,process,summarize,guard,autodetect} ~/.local/bin/
mkdir -p ~/.config/meeting-recorder && cp env.example ~/.config/meeting-recorder/env
```

Bind `meeting-record toggle` to a key. For a status bar, run `meeting-record status-json` every second. It prints `{"text","tooltip","class"}` (class `idle`, `active` or `processing`). The text shows the recording time, and a progress % while a recording is processed.

Auto-start for calls:

```sh
cp meeting-autodetect.service ~/.config/systemd/user/
systemctl --user enable --now meeting-autodetect
```

### GPU transcription

Without these files, transcription falls back to the CPU. That's about 7x slower and uses all cores.

```sh
git clone https://github.com/ggml-org/whisper.cpp ~/.local/src/whisper.cpp && cd ~/.local/src/whisper.cpp
cmake -B build -DGGML_VULKAN=1 -DCMAKE_BUILD_TYPE=Release && cmake --build build -j --target whisper-cli
```

The build needs Vulkan headers, SPIR-V headers, `shaderc` and `cmake` (Arch: `vulkan-headers spirv-headers shaderc cmake`). Then download 2 models:

- `~/.local/share/whisper/ggml-large-v3-turbo-q5_0.bin` from [ggerganov/whisper.cpp](https://huggingface.co/ggerganov/whisper.cpp)
- `~/.local/share/kb-whisper/kb-whisper-large-q5_0.bin` from [KBLab/kb-whisper-large](https://huggingface.co/KBLab/kb-whisper-large) (`ggml-model-q5_0.bin`)

Benchmark on Intel Arc: 5 min of audio in 35 s at about 0.4 of a core. The CPU fallback did 44 min in 645 s on 8 cores.

## Configuration

All scripts read `~/.config/meeting-recorder/env`. See [env.example](env.example) for every setting. The main ones:

- `MEETING_DIR`: where notes go (default `~/Documents/meetings`). Audio, transcripts and logs go to `$MEETING_DIR/raw/`.
- `MEETING_ME`: the speaker label for your voice (default `Me`).
- `MEETING_SUMMARIZE`: a command that replaces `meeting-summarize`.

### Your own summary command

`meeting-process` calls `$MEETING_SUMMARIZE TRANSCRIPT START SOURCE`:

- `TRANSCRIPT`: the speaker-labelled transcript in `$MEETING_DIR/raw/`.
- `START`: the local start time, `YYYY-MM-DD-HHMMSS`.
- `SOURCE`: what started the recording, e.g. `Google Meet: Weekly sync`. Empty for a manual start.

Exit 0 when the note is done. The last line on stdout goes into the desktop notification. Stderr goes to `raw/<start>.summary.log`. Copy `meeting-summarize` to start: change the prompt, or write the note to Notion or a git repo instead.

## Speaker labels

Recordings are stereo: left is your mic, right is the call audio. `diarize.py` groups the voices on each channel. It labels each transcript line with `$MEETING_ME`, `S1`, `S2` and so on, or `?`. The first line of the transcript lists the voices. The summary prompt maps labels to names from the calendar event and the transcript.

- On a call, the louder channel decides. The call channel never carries your voice.
- In a room, every voice is on the mic. A voiceprint finds you: `uv run diarize.py enroll` (read aloud for 45 s). It is stored in `~/.local/share/meeting-diarize/voiceprint.npy`. Store only your own voiceprint: voiceprints are biometric data.
- Tune with `MEETING_CLUSTER_THRESHOLD` (lower gives more voices, and a split voice is easier to fix than 2 merged ones) and `MEETING_VOICEPRINT_MIN`.
- Cost: about 12 s on 8 CPU threads per minute of audio. It runs in parallel with whisper, so an hour-long meeting takes a few more minutes.

## Auto-stop and auto-start

A recording stops after 3 minutes with no audio. Silence is a one-second RMS below -42 dBFS on the mic and system mix. A quiet room is about -51. `meeting-process` discards recordings shorter than 2 minutes.

`meeting-autodetect` counts a call when Chromium, Chrome, Slack or Tuple holds the mic. For the browser it also needs a "Meet - ..." window or browser audio output, so dictation doesn't start a recording. A browser window on claude.ai never starts one (Claude voice mode). Recording starts after 10 s and stops 60 s after the mic is released. If you stop a recording by hand, it doesn't start again until that call ends.

## Phone calls

Put the phone on speaker next to the laptop and run `meeting-record`. Auto-stop ends the recording.

## License

[MIT](LICENSE)

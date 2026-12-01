# AGENTS.md — contributor/agent guide for this project

Read this before changing anything. All facts below describe the code in this
repository as it is; they were verified by live runs, not by assumption.

## What this project is

A local (offline) speech-to-text tool that transcribes audio and video files
into timestamped JSON and readable Markdown. Target use case: transcribing
lesson/lecture recordings so the output can later be fed to an LLM for
summaries and quiz questions (that LLM stage is a separate future task and is
out of scope here).

Entry points, one kernel:

- `stt.py` — the kernel and CLI. All transcription logic lives here.
- `gui.py` — a PyQt6 thin client. It never imports the model; it runs
  `python stt.py <file> --language <lang>` as a child `QProcess` and parses
  its stdout. Keep this separation: the kernel must stay usable headless, the
  GUI must stay a wrapper, not a second implementation.
- `install.sh` / `run.sh` (Linux, macOS) and `install.bat` / `run.bat`
  (Windows) — end-user setup and GUI launcher scripts. install.* creates a
  `.venv` next to itself, auto-picks the PyTorch build (CUDA wheels from
  `download.pytorch.org/whl/cu126` when an NVIDIA GPU is detected, CPU wheels
  otherwise; macOS is always CPU; `--cpu` / `--cuda` force a choice), then
  installs BOTH `requirements.txt` and `requirements-gui.txt` and verifies
  that imports work and ffmpeg is on PATH. run.* just launches
  `.venv/.../python gui.py` with a friendly message when `.venv` is missing.
  Same convention as the code: comments English, printed messages Russian.
  Keep the four scripts in sync with each other and with the README install
  section — any change to the wheel index, the Python minimum, or the
  requirements files must be reflected in all of them. `install.sh` was
  verified end-to-end on Linux (CPU path); the .bat files are reviewed
  but not executed in CI — test them on a real Windows machine.

## Architecture and verified behavior

### Recognition path (stt.py)

- The ASR model is loaded with `transformers.AutoModel.from_pretrained(
  "ai-sage/GigaAM-Multilingual-v2", trust_remote_code=True)`.
- `model_download.py` pins the verified model/code revision and seven required
  assets. Missing files are downloaded before offline model construction.
  Its scoped Hub 0.36 tqdm adapter reports real HTTP/Xet byte updates; keep
  the dependency bound and tests in sync when upgrading the Hub.
- Long recordings are handled by the model's built-in `transcribe_longform`
  call. It performs VAD segmentation internally (its own VAD weights ship in
  the model repository), splits audio into chunks of up to 30 seconds, and
  transcribes them in batches. There is no manual chunking code in this repo
  and none is needed.
- No Hugging Face token, registration, or `pyannote` is required. Do not add
  `pyannote`, HF-token handling, or external VAD code — the current path was
  verified to work anonymously.
- The model returns two text "heads": `e2e` (formatted: punctuation, capital
  letters) and `raw` (unpunctuated). Both are stored per segment (`text`,
  `raw_text`).
- Optional per-word timestamps (`--words`) are supported by the model; the CLI
  maps them into a `words` array per segment.
- Device selection: `--device auto|cpu|cuda`; `auto` picks CUDA when
  `torch.cuda.is_available()` else CPU. FP16 encoder is enabled only on GPU.
- Audio preparation (resampling to 16 kHz mono) is done inside the model's
  `load_audio` via ffmpeg subprocess. Any container/format that ffmpeg can
  decode is accepted, video included (audio track only).

### Output layout (important, do not break)

Results never sit next to the source file directly. For an input
`lecture.mp4`, the tool creates a sibling directory:

```
lecture.mp4.stt/
  lecture.mp4.json    # primary, machine-readable, feeds the future LLM stage
  lecture.mp4.md      # human-readable: paragraphs of ~2 min with [HH:MM:SS]
```

Rationale (verified by live tests):

- A directory cannot have the exact same name as the source file on the same
  filesystem — hence the `.stt` suffix on the directory.
- Files keep the source's extension in their name (`lecture.mp4.json`) so
  they stay self-describing when copied elsewhere.
- Same stem with different extensions (`lecture.mp4` vs `lecture.mkv`) gets
  separate directories — no collisions, verified.

`sanitize_name()` handles Windows edge cases: reserved device names
(`CON`, `NUL`, `COM1`, …), trailing dots/spaces, and overly long names
(>180 bytes). Do not remove this "just because it passes on Linux".

### JSON schema

`schema_version` is currently `"1.0"`. Top-level blocks: service info
(`schema_version`, `created`), `source` (name, duration), `processing`
(model, language, device, segmentation), `segments` (start, end, text,
optional raw_text, optional words). If you change the segment structure,
bump `schema_version` — downstream consumers (the LLM stage) depend on it.

### GUI (gui.py)

- Runs `stt.py` as a `QProcess`; UI stays responsive, and Cancel can hard-kill
  the child (this also frees GPU memory cleanly). Partial results are not
  preserved on cancel — this is a known, documented limitation, not a bug.
- Before VAD returns, inference progress is indeterminate. `stt.py` temporarily
  instruments the pinned model's `_segment_audio_file` and per-batch `_decode` to emit
  `inference_total` and `inference_progress` events per completed batch. GUI ETA
  progress percent uses processed speech duration / total detected speech duration;
  ETA uses a rolling window of observed wall-time / processed-audio throughput,
  seeded with actual elapsed time on the first completed batch;
  never use fixed CPU/GPU speed factors. Byte-based download progress is separate.
  Successful process completion sets the final bar to 100%.
- `cancelled` flag: a user-cancelled run exits with a nonzero code; the GUI
  must not show the error dialog in that case (this was a real bug once).
- GUI consumes `--events`: versioned JSON Lines (`v: 1`) on stdout.
  Events include `stage`, `source`, `device`, `download_progress`, `log`, `warning`, `error`,
  and `completed` (with separate JSON/Markdown paths). Third-party output
  and tracebacks go to stderr. CLI text is no longer a GUI protocol.
- Download percentages describe the current file only. Technical stderr is
  retained in the expandable details panel and error-dialog tail; known
  nonfatal Hub warnings are explained once in the main log.
- While running, everything is disabled except Cancel.

## Conventions

- Code comments and docstrings are in English. User-facing strings — CLI
  stdout messages, GUI labels, dialog texts — are in Russian on purpose
  (the tool's audience is Russian-speaking).
- The kernel prints Russian messages for interactive CLI use. GUI and future
  wrappers should consume the versioned `--events` protocol, not parse text.
- CLI flags: `--language` (default `ru`), `--device`, `--words`,
  `--group-sec` (Markdown paragraph length, default 120 s), `--no-raw`, `--events`.
- `requirements.txt` (kernel) vs `requirements-gui.txt` (adds PyQt6). Install
  torch separately — CUDA builds come from the pytorch wheel index, CPU builds
  from PyPI. Keep kernel dependencies minimal; do not add heavyweight
  packages into the kernel.

## Deliberate non-features (do not add unless asked)

- Resume/checkpointing of interrupted runs.
- Batch/queue processing, background service, HTTP API, web UI.
- Diarization, multiple simultaneous models.
- Config file/TOML — flags only.

The codebase is intentionally small. Complexity has a cost here; each of the
items above was consciously deferred. If a task seems to require one of them,
flag it in discussion instead of silently implementing it.

## Testing without real recordings

- `example/lecture_example.wav` is a checked-in test recording; the sibling
  `example/lecture_example.wav.stt/` holds the verified reference output
  (JSON + MD). A correct run must reproduce the same transcript text.
- Synthetic speech for new tests can be produced with e.g. `espeak-ng -v ru`.
- GUI tests can run headless: `QT_QPA_PLATFORM=offscreen`. Note
  `QMessageBox` calls block forever in offscreen mode — smoke tests must
  avoid paths that open dialogs, or the dialog-bearing paths must be
  reachable only through real user interaction.

## Environment requirements

Python 3.10+ (3.11/3.12 recommended), ffmpeg + ffprobe on PATH, ~1.6 GB of
disk for model weights (cached in the HF cache after first download),
~6 GB free RAM for CPU inference. GPU is optional (NVIDIA, CUDA torch
builds); the tool falls back to CPU automatically.

## Definition of done for changes

1. `python stt.py example/lecture_example.wav` still reproduces the
   reference transcript.
2. `python -m py_compile stt.py gui.py` passes.
3. Any event-protocol change is paired with the GUI consumer update.
4. Output layout and JSON schema are unchanged (or `schema_version` bumped
   and README updated).
5. README.md is updated together with the behavior it describes.

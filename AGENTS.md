# AGENTS.md

Repository notes. Everything below was verified by running the code, not by
reading the model's documentation.

**Language:** all agent notes and documentation in this repository — this
file, plans, reviews, handoff notes — must be written in English, regardless
of the language of the request or conversation. This does not apply to the
application's user-facing text or the README, which remain Russian.

**Commits:** after each implemented feature, create a commit. Do not push;
the user pushes to the remote manually.

**Plans:** plan files live in the project root, named
`PLAN-<topic>.md`. Write a
plan file before starting a multi-step task; do not ask where to put it.

Does not bring paths from the local environment into the project.

Don’t change the plan. If a plan has been written out, do not alter its 
points while you are carrying out the tasks.

## What this is

Offline transcription of audio and video to JSON + Markdown. The main use case
is lectures, so the text can later be fed to an LLM (that stage is not part of
this repository).

- `stt.py` — CLI entry point and the recognition workflow.
- `gui.py` — PyQt6, a thin wrapper. Runs `python stt.py <file> --events`
  as a `QProcess` and reads events. It does not import the model and must not.
- `ui/` — PyQt pages and the child-process event runner; must not import model
  or inference dependencies.
- `models/` — the backend registry (`registry.py`) plus the pinned backends
  (`gigaam.py`, `whisper.py`), the download adapters and the progress
  adapters. The registry is the only place that names a concrete model:
  `BACKENDS` is ordered with the default first, `DEFAULT_MODEL` is
  `gigaam.NAME`, and `get_model` / `known_models` / `available_models`
  answer from the local cache without the network.
- `core/` — shared errors, messages, reporting, and transcription exports.
- `install.sh` / `install.bat` — create `.venv`, choose the PyTorch build
  (CUDA wheels from `download.pytorch.org` if NVIDIA is present; CPU
  otherwise; `--cpu` / `--cuda` force it), install both requirements files,
  and verify imports and ffmpeg. `run.sh` / `run.bat` just launch the GUI.
  Both pairs also print `nvidia_path.py` onto the loader path
  (`LD_LIBRARY_PATH`, `PATH`) before Python starts, because CTranslate2
  opens `libcublas.so.12` by soname and the loader ignores that variable
  once the process is up. Keep all four scripts consistent with the README.
- `example/lecture_example.wav` and `example/expected/` — reference run.
  The transcription text must match after changes.

## Recognition

`stt.transcribe()` dispatches through the spec that `models.registry`
provides: `--model` names a backend (`DEFAULT_MODEL` is gigaam),
`require_available_model()` rejects anything whose pinned files are not in
the local cache with the `model_unavailable` code, and the spec supplies
`resolve_device`, `is_out_of_memory`, `load` and `transcribe_with_progress`.
The GigaAM spec delegates those callables back into `stt.py`, which keeps the
`patch("stt.*")` seams the test suite relies on.

**GigaAM (default).** The model is loaded with
`transformers.AutoModel.from_pretrained(
"ai-sage/GigaAM-Multilingual-v2", trust_remote_code=True)`. The revision and
the seven required files are pinned in `model_download.py`; the model is then
constructed with `local_files_only=True`, so no network is needed by then.

Long recordings go through `transcribe_longform`: VAD and splitting into
chunks of up to 30 seconds happen inside the model, in batches. There is no
custom chunking in this repository, and none is needed. An HF token and
pyannote are not required; the path was verified anonymously.

There are two heads: `e2e` (with punctuation) and `raw` (without). Both are
written into the segment as `text` and `raw_text`. `--words` adds word-level
timestamps.

**Whisper (`--model whisper`).** `models/whisper.py` wraps faster-whisper's
`WhisperModel` over `dropbox-dash/faster-whisper-large-v3-turbo` (a third-party
conversion, MIT), pinned to revision
`0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf` and five files. `load()` builds it
from the local snapshot only: int8 on CPU, float16 on CUDA. The weights are
fetched exclusively by `--fetch-model whisper` — nothing is ever downloaded
implicitly.

It has a single head: segments carry `text` and never `raw_text`, so
`--no-raw` is a no-op for it. Its language table is faster-whisper's full set
(100 languages) plus `auto` (`auto` is mapped to `language=None`, the
pipeline detects the language once). Long recordings go through
faster-whisper's `BatchedInferencePipeline`: VAD, chunks of at most 30
seconds, decoded in batches — the same shape as GigaAM's
`transcribe_longform`, so segments run up to 30 s long. Do not go back to a
single `model.transcribe()` call: it builds the log-Mel spectrum of the whole
file in one pass (~42 MB per minute of audio, ~12.5 GB at five hours) and the
OOM killer takes the process. Measured batched peak: ~1.8 GB after the model
loads plus ~0.22 MB per second of audio (~5.7 GB at five hours);
`stt.require_memory` refuses a run that cannot fit before it starts, using
per-backend estimates (`required_memory_bytes`). OOM diagnosis:
`journalctl -k | grep -i "out of memory"` (a SIGKILLed child surfaces in the
GUI as `process_killed`). `av<19` in `requirements.txt` is mandatory: PyAV 19 removed
`metadata_errors` from `av.open` while faster-whisper 1.2.1 still passes it.

**Discovery.** `--list-models` emits a `models` event listing every backend
whose files are already local together with its language table, then exits
without transcribing. The GUI runs it in a second child process at startup
and shows a model selector only when more than one model is usable.

Device: `--device auto|cpu|cuda`; fp16 is enabled only on GPU.

The GigaAM model's `load_audio` converts audio to 16 kHz mono via ffmpeg, so
anything ffmpeg can read is accepted, including video (audio track).

## Output

For `lecture.mp4`, a directory `lecture.mp4.stt/` appears next to it, with
`lecture.mp4.json` and `lecture.mp4.md` inside. The directory has a suffix
because a directory cannot have the same name as a file. The extension is
kept in the output filename so the result stays clear after copying.
`sanitize_name()` fixes names for Windows: reserved names, trailing dot or
space, length. Do not remove it.

`schema_version` is `1.0`. Top level: metadata (`schema_version`, `created`),
`source`, `processing`, `segments`. If the segment structure changes, bump
the version: the JSON is read by a future LLM stage.

## GUI

Events are JSON Lines with `"v": 1` on stdout; unrelated output and tracebacks
go to stderr. Event list: `stage`, `source`, `device`, `download_progress`,
`log`, `warning`, `error`, `inference_total`, `inference_progress`,
`completed`, `models`. The GUI does not parse CLI text; that approach was removed.
New `error` events include a stable `code` and user-facing `message`; `warning`
events may include a stable `code` (including `no_speech`). Code additions are
backward-compatible: the GUI accepts legacy events without a code and ignores
unknown event codes for recovery decisions. Error messages are for display only;
GUI outcomes and recovery actions must use codes, never message or stderr wording.
`process_start_failed` and `process_failed` are GUI-local outcomes and do not
originate from the CLI.

Cancellation kills the whole process (which also frees GPU memory). Partial
results are not saved — a limitation, not a bug. On cancellation the return
code is non-zero, and no error dialog must be shown.

There is no progress until VAD finishes. While running, `stt.py` patches the
model's `_segment_audio_file` and `_decode` and computes `inference_total` /
`inference_progress` from completed batches. The percentage is based on the
duration of speech already processed; ETA is based on a sliding window of
wall-clock time per audio second. No fixed CPU/GPU coefficients. Download
progress is tracked separately, by bytes of the current file.

## Tests

Run tests with: python -m unittest discover tests

GUI tests run headless: QT_QPA_PLATFORM=offscreen (set in test_gui.py).QMessageBox hangs forever offscreen, so tests must not reach code paths thatshow dialogs — design tests to stop before any dialog could appear.

Work in RED → GREEN → REFACTOR cycles. One small behavior per cycle — not onetest suite per feature.

RED — Write ONE test for the next behavior. Run the test command and confirmit fails for the right reason: an assertion failure, not an import error,typo, or broken setup. Report the actual failing output before writing anyimplementation.
GREEN — Write the minimal code that makes it pass. Run the test command andshow it passing. No extra functionality beyond what the test demands.
REFACTOR — Clean up duplication and naming while tests stay green.
Non-negotiable:

Never write implementation code before its test exists and has been observedfailing.
Never edit, weaken, skip, or delete an existing test to make the suite pass.If a test looks wrong, stop and ask — do not "fix" it silently.
Bug fix: first write a test that reproduces the bug and fails, then fix it.
Test observable behavior through the public interface, not internals. Notautological assertions, no mocking the unit under test, no tests written tomatch the implementation you already wrote.
Untested legacy code: add characterization tests around the change beforetouching it.
Test-first is not required for: docs, formatting, dependency bumps, config,throwaway spikes. For anything else, if TDD seems impractical, ask beforeskipping — never decide silently.

Done means: the new behavior is covered, the full suite is green (run the testcommand against the entire suite, not just the new test), and you have reportedthe actual test output.

## Environment

Python 3.10+, ffmpeg and ffprobe on PATH, ~1.5 GB for the GigaAM weights and
~1.6 GB more for the optional Whisper model (both in the HF cache), ~6 GB of
free RAM for CPU. GPU is optional; on CUDA the `nvidia-*` pip packages must be
reachable through `LD_LIBRARY_PATH` / `PATH`, which `run.sh` and `run.bat` set.

## Deliberately absent

Resuming interrupted runs, batch processing, a service or HTTP API,
diarization, configs. All of these were discussed and
deferred; if a task runs into one of them, it is better to say so than to add
it silently.

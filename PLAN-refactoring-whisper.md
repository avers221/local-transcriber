# Plan: Whisper long-recording refactoring

Status: approved by the user, not yet implemented.

## Problem

A 5-hour English-voiced MKV crashes right after the `Анализ записи
завершён. Начинаем распознавание.` message. Confirmed root cause: the
Linux OOM killer SIGKILLs `stt.py` (twice: 20:15:51 pid 40048, 20:21:59
pid 45834; ~8 GB anon RSS + ~4.5 GB zram swap, `Free swap = 4kB`).

Cause: `faster_whisper/feature_extractor.py:198-230` computes the
log-Mel STFT over the **entire file in one pass** — measured ~42 MB per
minute of audio (230/423/845 MB at 5/10/20 min), ~12.5 GB for 5 hours.
`MemoryError` reproduced under a 1.5 GB cap at
`feature_extractor.py:171`.

Three related defects found during the diagnosis:

1. `--language auto` crashes with `ValueError: 'auto' is not a valid
   language code` (`faster_whisper/tokenizer.py:29`) — 'auto' is passed
   straight into the tokenizer.
2. The GUI shows the generic `process_failed` for a SIGKILLed child
   (measured: PyQt6 delivers `finished(exitCode=9,
   exitStatus=CrashExit)`); `gui.py:_on_finished` ignores `exitStatus`.
3. There is no pre-flight RAM check, so an over-long recording freezes
   the whole machine instead of failing fast with a clear message.

## Decision

Make Whisper use the same architecture GigaAM already uses: VAD →
chunks of at most 30 seconds → batches, so memory does not grow with
recording length.

GigaAM does this inside `transcribe_longform`
(`models/gigaam_progress.py`): VAD and ≤30 s splitting happen inside
the model, in batches, with progress via the patched
`_segment_audio_file` / `_decode`. faster-whisper ships the equivalent
itself: `BatchedInferencePipeline` (VAD → ≤30 s chunks → batches →
timestamps restored to the original scale). We adopt it instead of
writing custom chunking.

Validated by measurement (spikes outside the repository, artifacts in
`/tmp/opencode/ue5_check/`):

| | Old (one call) | Batched (GigaAM-style) |
|---|---|---|
| Memory, 5 h file | 12.5 GB → OOM-killed | 5.75 GB, completed |
| Speed, 30-min clip | 31.5 s | 12.9 s (2.4× faster) |
| `--language auto` | ValueError crash | works (`en`, p=1.00) |
| Word timestamps | yes | yes (verified) |
| Quality vs current path | — | 98.8% word match |
| Segments | 5–15 s | up to 30 s |
| CPU (int8) | works | works (verified) |

Full 5-hour run under an 8 GB cap: 622 segments, 131 s transcription,
total 176 s, auto-detected `en` (p=1.00).

Rejected alternative: smaller segments via `without_timestamps=False`
(avg 4 s) — 3.3× slower (101.6 s vs 12.9 s) and worse text (96.3% vs
98.8%). Segment structure in JSON is unchanged; only granularity grows.

Honest limitation: no text context between chunks — the same trade-off
GigaAM already makes.

## Declared deviations

- `PLAN.md` listed `BatchedInferencePipeline` under "Deliberately not
  in scope". The user explicitly requested reworking the Whisper path
  the GigaAM way, which supersedes that item. `PLAN.md` itself is not
  edited.
- `tests/test_whisper.py::WhisperProgressTests` encodes the old
  contract (a single `model.transcribe` call). It will be rewritten to
  the pipeline contract — same observable behaviors, different
  collaborator. Declared up front as a contract change, not a
  weakening (same rule as `PLAN.md` step 11).

## TDD cycles

Test command: `python -m unittest discover tests` (GUI headless:
`QT_QPA_PLATFORM=offscreen`). One behavior per cycle: RED → GREEN →
REFACTOR, report actual failing/passing output, commit after each
feature.

### Cycle 1 — adapter over the batched path (`models/whisper.py`)

- RED: fake-pipeline tests for `--language auto` mapping to
  `language=None`; detection result threaded into later windows;
  `word_timestamps` / language pass-through; `inference_total` and
  `inference_progress` keep their contract (monotonic, reach the total
  on the last segment).
- GREEN: swap the single `model.transcribe(...)` call for
  `BatchedInferencePipeline`.
- Commit.

### Cycle 2 — GUI: "process killed by system"

- RED: `finished(9, CrashExit)` with no error event → new stable code
  `process_killed` and a message along the lines of "процесс убит
  системой, вероятно не хватило RAM; смотрите `journalctl -k`" instead
  of the generic `process_failed`.
- GREEN: thread `exitStatus` through
  `ui/transcription_runner.py::finished` (currently `pyqtSignal(int,
  bool)`) into `gui.py:_on_finished`; add the code/message to
  `core/errors.py` / `core/messages.py`.
- Commit.

### Cycle 3 — pre-flight RAM check

- RED: after `probe_duration`, estimate the peak (measured ≈ 1.8 GB
  base + 0.22 MB per second of audio) and compare with MemAvailable;
  insufficient memory → a clear error code before transcription starts,
  instead of freezing the machine.
- GREEN: Linux via `/proc/meminfo`, Windows via ctypes.
- Commit.

### Cycle 4 — documentation

- AGENTS.md: the Whisper section ("CTranslate2 does its own chunking —
  no custom chunking here" is replaced by the batched-path
  description), memory profile, OOM diagnosis via `journalctl -k`.
- Commit.

### Cycle 5 — verification

- Full suite green (entire suite, not just new tests).
- Real end-to-end CLI run of `stt.py` on the user's 5-hour file
  (windowed path already validated by spike; this run exercises the
  shipped adapter).

## Environment notes

- Source file: `/run/media/paul/New Volume/с диска/data/Unreal Engine 5
  Beginner Tutorial - UE5 Starter Course/...mkv` (5:00:00, vp9+aac).
- Machine: 16 GB RAM, 8 GB zram swap, RTX 4070 12 GB, 12 cores;
  faster-whisper 1.2.1, ctranslate2 4.9.2, Python 3.14 venv.
- After the fix, Whisper RAM ≈ decoded waveform (~230 MB/h) + bounded
  per-chunk features, instead of ~42 MB/min of the whole file.
- OOM diagnosis: `journalctl -k | grep -i "out of memory"`.

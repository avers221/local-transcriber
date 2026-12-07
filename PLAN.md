# Plan: Whisper as an optional second model

## Goal

Add Whisper as an opt-in alternative to GigaAM. GigaAM stays the default and
the only model present on a fresh install: the reference run
(`example/lecture_example.wav`) and the regression test keep passing
unchanged. The core code (`stt.py`, `core/`, `gui.py`, `ui/`) never mentions
Whisper by name — it works with a generic model registry and only sees
Whisper if its weights are present locally.

Use case (agreed with the user): Whisper covers video languages that GigaAM
does not support; GigaAM stays the model for the rest. The choice of model
is manual — automatic routing by language is out of scope.

Whisper must have VAD: silence is skipped before recognition, so long
pauses in lectures neither waste time nor trigger hallucinated text. The
chosen stack is `faster-whisper`, whose integrated Silero VAD provides this
out of the box.

## Verified facts

- Model repo: `dropbox-dash/faster-whisper-large-v3-turbo` (community
  CTranslate2 conversion of `openai/whisper-large-v3-turbo`), pinned
  revision `0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf`, MIT, ~1.6 GB,
  3.2M downloads, revision unchanged since 2025-11-05.
- Files pinned for offline use (exactly what faster-whisper loads):
  `config.json`, `model.bin`, `preprocessor_config.json`, `tokenizer.json`,
  `vocabulary.json`.
- faster-whisper ships Silero VAD v6 bundled in the package
  (`faster_whisper/assets/silero_vad_v6.onnx`, runs via `onnxruntime`) —
  `transcribe(..., vad_filter=True)` needs no extra download and works
  offline.
- `word_timestamps=True` is mature in faster-whisper; segments arrive as a
  generator, which is the natural progress source; `info.language` gives
  auto-detection.
- Audio decoding for the Whisper path uses PyAV (bundled with
  faster-whisper); system ffmpeg remains required for GigaAM and ffprobe.
- New dependencies: `faster-whisper` (pulls `ctranslate2`, `onnxruntime`,
  `av`) — a requirements edit, no TDD required by repo rules.
- GPU with CTranslate2 needs cuBLAS + cuDNN 9 (CUDA 12); CPU (int8) needs
  nothing extra. Torch CUDA wheels already ship those NVIDIA libraries —
  exposing them to CTranslate2 (PATH / LD_LIBRARY_PATH) is installer work.
- The JSON schema does not change (`schema_version` stays `1.0`): Whisper
  has one head, `stt.py` already has the single-head branch, `raw_text` is
  simply absent; `processing.segmentation` becomes a per-model value passed
  as a parameter (old GigaAM string stays the default).
- The event protocol changes only additively: one new event kind `models`
  (added to the GUI whitelist; unknown events are ignored by design).
- Language lists are data carried by each backend: GigaAM keeps the current
  22 codes, Whisper brings its own full table (~99 languages plus `auto`).
  Selecting Whisper replaces the combo contents with that entire table. The
  GUI rebuilds the language combo from the selected model's list; there is
  no language validation logic anywhere in the code.
- `prepare_model(report, files=...)` is already parameterised over the file
  list; download progress machinery is reused as is.

## Decisions

1. Weights are fetched only by an explicit command:
   `python stt.py --fetch-model whisper`. Nothing is downloaded silently or
   automatically; the GUI never triggers Whisper downloads.
2. Availability = local probe: pinned files found in the HF cache via
   `local_files_only=True`, no network. After the weights are deleted from
   the cache the model disappears from the UI by itself.
3. Generic registry: `available_models()` returns GigaAM always, plus any
   backend whose probe passes. `--model` choices come from the registry;
   `--model <name>` for a present-but-unfetched model raises a generic
   stable error code `model_unavailable` (model name + fetch hint), not a
   Whisper-specific code.
4. GUI learns about models only through the child process:
   `stt.py --list-models --events` emits `{"v":1,"event":"models",...}`.
   Two or more models → selector appears, default GigaAM; exactly one → no
   selector at all (silently hidden, no hint).
5. Per-model language lists arrive in the `models` event; the language combo
   is fully rebuilt from the selected model's list (GigaAM: the current 22
   codes; Whisper: its entire table of ~99 languages plus `auto`). No
   language validation errors in the CLI.
6. Transcription only — Whisper's translate mode is out of scope.
7. VAD is always on for Whisper (`vad_filter=True`, default Silero
   parameters). Tuning VAD thresholds is out of scope.
8. Device/compute mapping: `--device cpu` → `compute_type="int8"`,
   `--device cuda` → `compute_type="float16"`; OOM maps to the existing
   `gpu_out_of_memory` code.
9. `--words` uses `word_timestamps=True` and is verified on
   `example/lecture_example.wav`; if unstable, stop and discuss.

## Implementation steps (each is one RED -> GREEN -> REFACTOR cycle)

Full suite after every cycle: `python -m unittest discover tests`.
GUI tests headless (`QT_QPA_PLATFORM=offscreen`, set in `tests/test_gui.py`).
One small behaviour per cycle; no implementation before its test exists and
has been observed failing.

1. **Registry.** Test: without Whisper assets `available_models()` returns
   only GigaAM; with a faked probe pass it returns both. GigaAM constants
   remain importable as aliases (tests import them).
2. **`--model` flag.** Test: choices come from the registry, default is
   `gigaam`, an available-but-unfetched model exits with `model_unavailable`.
   Then add the argparse argument.
3. **`--fetch-model`.** Test: fetches the spec's files through
   `prepare_model` with progress (faked cache/network); unknown name → error.
4. **Whisper spec.** Test: repo id, revision and the five files are pinned;
   the language table is Whisper's full set (all of its languages plus
   `auto`).
5. **Export threading.** Test: `run()` with `--model whisper` writes the
   Whisper id, revision and `segmentation` into the JSON; existing schema
   tests stay green (parameter default = old GigaAM string).
6. **Offline load + device mapping.** Test: the model is built from the
   local snapshot directory populated by `prepare_model`, with no network
   attempt; cpu → int8, cuda → float16; load errors keep their codes
   (mirror `ModelLoadingTests`).
7. **Progress adapter (`models/whisper.py`).** Decode audio once (PyAV via
   faster-whisper), run the VAD pre-pass (`get_speech_timestamps`) to get
   totals: `inference_total` = speech chunks / speech seconds; then iterate
   the segment generator with `vad_filter=True`, emitting
   `inference_progress` per segment (monotonic, ETA-compatible with
   `InferenceEta`). No monkey-patching is needed — the generator is the
   hook. Tests on a fake model: event values, ordering, no-speech case.
8. **Dispatch in `transcribe()`.** Test: `--model whisper` yields segments
   without `raw_text` (single-head branch), text matches the fake output.
9. **`--words` for Whisper.** Implement with `word_timestamps=True`; manual
   check on the example file; report the actual output. Decide on facts if
   unstable.
10. **`models` event + GUI selector.** Test: the event is recognised and
    validated by the runner; the selector appears for two models and is
    hidden for one; the language combo is rebuilt from the model's list when
    the selection changes.
11. **QProcess argv.** Test: exact argv now includes `--model <value>`. This
    updates the existing exact-argv assertion in `tests/test_gui.py`
    (the claim stays exact, `--model gigaam` is added) — flagged in advance,
    this is a contract change, not a weakening.
12. **Dependencies + GPU packaging.** `requirements.txt` gains
    `faster-whisper`; on CUDA installs the run/install scripts expose the
    NVIDIA libraries (cuBLAS/cuDNN 9) to CTranslate2 — covered by the
    existing installer test suites (`test_install.py`,
    `test_torch_install.py`), extended for the new branch.
13. **Docs.** README (Russian): model selection, `--fetch-model`,
    per-model languages, VAD note. `AGENTS.md` (English): "multiple models"
    moves out of *Deliberately absent* into the pipeline description;
    registry, discovery and the faster-whisper backend are documented.
    Commit after each step; never push.

## Risks

- Weights come from a community conversion, not from OpenAI/Systran: MIT
  licensed, 3.2M downloads, revision pinned and stable — acceptable, but it
  is a third-party repository; the pinned revision protects the run.
- CTranslate2 GPU packaging (cuBLAS/cuDNN 9, PATH/LD_LIBRARY_PATH) is the
  most environment-sensitive part — cycle 12 exists for it; CPU (the
  primary scenario) is unaffected.
- Wheel availability of `ctranslate2` / `av` for the supported Python
  versions must be confirmed at the first install (cycle 3/6 will surface
  it immediately).
- Progress starts after the VAD pre-pass and the first emitted segment —
  consistent with the current "no progress until the first batch" UX.
- VAD defaults are conservative (silence under 2 s is kept); threshold
  tuning is deliberately out of scope.

## Deliberately not in scope

Automatic model selection by language, Whisper translate mode, batched
inference (`BatchedInferencePipeline`), VAD parameter tuning, resuming
interrupted runs, batch processing, diarisation, additional Whisper sizes,
any JSON schema change, GUI-side download of Whisper.

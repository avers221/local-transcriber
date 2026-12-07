# Structured Error Codes: Task Plan

## Goal

Replace GUI decisions based on error-message wording with stable machine-readable
codes produced by the CLI. Keep Russian user-facing messages in a shared catalog,
preserve original technical diagnostics, and leave the transcription workflow and
output files unchanged.

## Scope and constraints

- Change CLI error reporting, relevant internal exception boundaries, event
  validation, and GUI error handling as one coordinated feature.
- Include the `no_speech` warning, whose wording currently controls GUI behavior.
- Do not split GUI pages, introduce MVC/MVVM, or refactor unrelated run state.
- Keep the GUI free of model, PyTorch, and Transformers imports.
- Preserve cancellation behavior: no error dialog or failure outcome on cancellation.
- Keep tracebacks and third-party diagnostics on stderr in event mode.
- Do not change exported transcription JSON or its `schema_version`.
- Create a commit after implementation and verification; do not push.

## 1. Define the shared diagnostic contract

- [ ] Add `stt_app/errors.py` without Qt or model dependencies.
- [ ] Define stable error-code constants and an `ERROR_MESSAGES` dictionary mapping
      codes to Russian user-facing messages. Use constants at producers and
      consumers to avoid duplicated string literals.
- [ ] Add a small `AppError` exception carrying a code and, where needed, safe
      formatting context such as an input path. Preserve underlying exceptions
      with exception chaining rather than embedding tracebacks in user messages.
- [ ] Define a separate warning catalog/code for `no_speech`.
- [ ] Cover at least these error categories:
      `input_not_found`, `invalid_input_type`, `media_tools_missing`,
      `no_audio_stream`, `audio_read_failed`, `gpu_out_of_memory`,
      `model_download_failed`, `output_permission_denied`, and `unexpected_error`.
- [ ] Define GUI-local codes/messages for failure to start the child and child
      failure without a structured error event. These must not require CLI output.
- [ ] Specify unknown-code behavior: display the supplied message but do not offer
      code-specific recovery actions.

## 2. Produce codes at the source of each failure

- [ ] Replace expected input-validation `SystemExit` failures in `stt.py` with
      coded application errors.
- [ ] Refactor `probe_duration()` so missing executables, missing audio streams,
      and unreadable media remain distinguishable before generic wrapping occurs.
- [ ] Handle missing ffmpeg on the audio-decoding path as well as missing ffprobe
      on the probing path, using exception types or explicit availability checks,
      not exception-message matching.
- [ ] In `stt_app/model_download.py`, wrap download failures with
      `model_download_failed`, preserving the original cause and relevant file
      context. Do not claim every download failure is a network failure.
- [ ] Catch typed CUDA out-of-memory exceptions around model loading/inference
      inside the CLI-side code. Do not classify generic CPU OOM as GPU OOM.
- [ ] Map `PermissionError` to `output_permission_denied` only at the output-writing
      boundary. Permission failures in the model cache must not be described as
      failures to save transcription results.
- [ ] In the CLI exception boundary, emit `error` events with `code` and a catalog
      message; use `unexpected_error` for unclassified failures and retain technical
      details on stderr.
- [ ] Emit the empty-transcription warning with `code: "no_speech"`.
- [ ] Preserve nonzero exit status on failure and readable non-event CLI output.
- [ ] Keep argument-parser errors outside this feature unless changing their
      reporting becomes necessary for the GUI's supported invocation.

## 3. Extend and validate event payloads

- [ ] Add a string `code` to newly emitted `error` and `warning` events; retain
      `message` for human-readable output.
- [ ] Keep event protocol `v: 1` as an additive extension. Accept legacy events
      without a code as generic diagnostics, without parsing their wording.
- [ ] Update `TranscriptionRunner` validation to reject a present, invalid `code`
      (for example, a non-string or empty string), while accepting unknown nonempty
      codes for forward compatibility.
- [ ] Preserve existing handling of malformed payloads, unsupported protocol
      versions, fragmented streams, and unknown event names.

## 4. Consume codes in the GUI

- [ ] Store the structured error code and message independently of the bounded
      diagnostic log; reset both between runs.
- [ ] Handle `error` explicitly in `_on_event()` and continue recording its message
      for diagnostics.
- [ ] Replace `_friendly_error()` and message-substring checks in `_show_error()`
      with code-based behavior.
- [ ] Show CPU retry only for `gpu_out_of_memory` and download retry only for
      `model_download_failed`.
- [ ] Detect absence of speech using `no_speech`; unrelated warnings must not
      clear an already detected no-speech outcome.
- [ ] On nonzero exit or missing completion, use the stored structured error when
      available; otherwise use a generic child-failure message without analyzing
      stderr or log text.
- [ ] Handle `failed_to_start` locally, stop the timer, and restore controls.
- [ ] Keep cancellation higher priority than stored error events.
- [ ] Preserve the existing success criterion: zero exit status plus a completed
      event. Do not show final failure UI before process cleanup is complete.
- [ ] Retain explanatory parsing of nonfatal third-party download warnings only
      as presentation; it must not select outcomes or recovery actions.

## 5. Add and update tests

- [ ] Test catalog coverage and `AppError` behavior in a lightweight unit test.
- [ ] Extend `tests/test_stt.py` for coded input/probe failures, typed GPU OOM,
      generic failures, event output, non-event output, and exit status.
- [ ] Extend `tests/test_model_download.py` for the coded wrapper and preserved
      original cause.
- [ ] Test output permission mapping and confirm cache permission errors are not
      mislabeled as output permission errors.
- [ ] Extend runner tests in `tests/test_gui.py` for valid, missing, malformed,
      and unknown codes.
- [ ] Replace GUI tests that supply diagnostic substrings with structured events.
- [ ] Verify changing a message while keeping its code leaves recovery behavior
      unchanged; error-looking stderr without a code must not trigger recovery.
- [ ] Verify a structured error remains available after more than 100 subsequent
      diagnostic lines.
- [ ] Verify `no_speech` survives subsequent unrelated warnings.
- [ ] Verify failed startup stops the timer, repeat runs clear prior errors, and
      cancellation never becomes an error outcome.
- [ ] Mock modal dialogs in validation tests so headless tests cannot hang.
- [ ] Use mocked model/library failures and small fake child scripts; do not
      require model downloads or GPU hardware for diagnostic tests.

## 6. Verify and deliver

- [ ] Run `python -m unittest discover tests` in the project environment.
- [ ] Check that existing transcription/export regression coverage still passes
      and reference transcription text is unchanged.
- [ ] Review changes for remaining GUI control-flow checks against human-readable
      error or warning messages.
- [ ] Update the event-contract notes in `AGENTS.md` to document codes, compatibility,
      and the distinction between CLI and GUI-local failures.
- [ ] Review the diff for unrelated changes and create one implementation commit.
- [ ] Report verification results and any environment-dependent skipped checks;
      do not push.

## Acceptance criteria

- Editing a Russian error message cannot change GUI recovery actions.
- Known failures receive codes at typed or context-specific exception boundaries,
  not by searching exception strings.
- GUI outcomes and actions never depend on stderr wording or log retention.
- Unknown errors remain diagnosable and do not offer misleading recovery actions.
- CLI failures, failed child startup, cancellation, success, and no-speech success
  remain distinguishable and covered by tests.

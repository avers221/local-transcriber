# Project Improvement Plan

## Goal

Improve reliability, usability, and maintainability without turning this small
local transcription tool into a general-purpose platform.

This document consolidates the architecture, testing, installation, and UX/UI
recommendations from the project review. It is a proposed backlog, not a record
of implemented changes. Items that require a product or technical decision are
identified explicitly.

## Review Baseline

- Reviewed the CLI, GUI, internal modules, tests, installation and launch scripts,
  README, and relevant parts of the pinned model implementation.
- All 39 existing tests passed during the review.
- `pip check` reported no broken requirements in the reviewed environment.
- A full transcription run was not performed during the review.
- Confirmed that generated, seekable Matroska and WebM files can expose container
  duration without the audio-stream duration fields required by the current
  probe implementation.
- Reproduced an incomplete ETA result for a non-default warmup configuration
  when inference elapsed time is absent from events.

## Architectural Guardrails

Preserve the existing strengths:

- Local transcription with one pinned model.
- The model's built-in VAD and long-form segmentation; no application-level
  chunking or replacement VAD.
- A thin GUI that runs the CLI in a separate process and does not import the
  model or inference libraries.
- Versioned JSON Lines events between the CLI and GUI, with diagnostics on
  stderr rather than parsing human-readable CLI output.
- Separate model asset preparation followed by offline model construction.
- Isolated adapters for GigaAM and Hugging Face internal progress interfaces.
- JSON as the primary machine-readable output and Markdown as readable output.
- Existing output naming conventions and Windows filename safeguards.
- Cancellation that ends the worker without treating user cancellation as an
  error; no promise of partial transcription recovery.

Avoid a rewrite, a GUI framework migration, unnecessary dependencies, or broad
abstractions. Keep changes compatible with repository guidance in `AGENTS.md`.

## 1. Core Reliability

### 1.1 Support valid media with missing stream-duration metadata

**Location:** `stt.py`, `probe_duration()`; `tests/test_stt.py`.

The current probe requires `duration` or `duration_ts` on the selected audio
stream. Valid MKV and WebM inputs may lack both, despite being decodable.

- [x] Distinguish a missing audio stream from missing duration metadata.
- [x] Use audio packet timestamps as a fallback for unavailable audio-stream duration.
- [x] Do not unconditionally substitute video/container duration: it can differ
      from the audio duration.
- [x] Revisit the test that currently requires rejection when only container
      duration is available.
- [x] Add real FFmpeg-based Matroska/WebM tests rather than relying only on mocked
      probe responses.

**Decision:** use an additional `ffprobe` audio-packet pass when stream duration
is unavailable. This keeps the existing duration metadata contract and avoids
using a potentially longer video/container duration. The fallback has a bounded
120-second timeout.

**Acceptance criteria:** valid MKV/WebM audio is not rejected solely because
stream-duration metadata is absent; files without audio still receive a clear
error; duration is not silently taken from a longer video track.

### 1.2 Protect existing results during saving

**Location:** the saving portion of `run()` in `stt.py`.

The current implementation truncates final files before writing. An interrupted
write or disk error can damage an earlier result or leave mismatched outputs.

- [x] Build both output representations before replacing existing results.
- [x] Write temporary files in the destination directory.
- [x] Replace final files using `os.replace()` after successful temporary writes.
- [x] Handle temporary-file cleanup on failure.
- [x] Emit `completed` only after both outputs have been saved successfully.
- [x] Define and document the existing-result overwrite policy for CLI and GUI.

**Decision:** silently replace existing results, preserving existing CLI behavior.
The GUI will use the same policy and should communicate output errors without
asking for overwrite confirmation.

**Limitation:** replacing each file atomically is not a transaction across two
files. Do not claim that this eliminates every mixed-generation result case.

**Acceptance criteria:** a failure while preparing or writing temporary outputs
does not truncate existing final files; save errors never produce a success event.

### 1.3 Validate events at the process boundary

**Location:** `stt_app/transcription_runner.py`; event consumers in `gui.py`.

Checking only that input is a dictionary with `v == 1` allows incomplete events
to reach handlers that index mandatory fields.

- [x] Validate the protocol version and event kind.
- [x] Validate required fields and basic value types for known event kinds.
- [x] Define handling of unknown event kinds explicitly.
- [x] Route malformed events to diagnostics without raising in Qt handlers.
- [x] Keep validation lightweight; do not add a schema framework solely for this.

**Decision:** reject malformed known v1 events into diagnostics and ignore
unknown v1 event kinds for forward compatibility. Reject unsupported protocol
versions as malformed input.

**Acceptance criteria:** incomplete `completed`, `stage`, download, and inference
events do not crash GUI handlers; valid existing events remain compatible.

### 1.4 Reject invalid options early

- [x] Require a positive `--group-sec` value before inference starts.
- [x] Parse and validate installer arguments before creating a virtual environment
      or updating pip.
- [x] Cover invalid values and arguments with tests.

## 2. Focused Refactoring and Cleanup

### 2.1 Separate export responsibilities from CLI orchestration

**Locations:** `stt.py`; proposed `stt_app/export.py`.

- [x] Move JSON and Markdown generation into a cohesive export module.
- [x] Move output path and filename rules with the export responsibilities.
- [x] Keep `sanitize_name()` behavior, including Windows reserved names,
      trailing characters, stable shortening, and length safeguards.
- [x] Place safe output writing alongside export code.
- [x] Extract conversion of model segment objects into plain dictionaries into
      a separately testable function.
- [x] Leave argument parsing and workflow orchestration in `stt.py`.
- [ ] Update tests to import helpers from their owning modules rather than
      relying on incidental re-exports.

Do not split every helper into a separate module or introduce a class hierarchy.

### 2.2 Make the ETA result contract consistent

**Location:** `stt_app/reporting.py`, `InferenceEta`.

- [x] Construct a common result containing all expected fields in every branch.
- [x] Compute readiness and ETA without repeatedly assembling nearly identical
      dictionaries.
- [x] Ensure warmup results include processed and total audio durations.
- [x] Remove unused stored state such as `total`, `total_audio_sec`, and
      `started_at` if it remains unnecessary after refactoring.
- [x] Correct the sample annotation to reflect floating-point audio durations.
- [x] Preserve observed-throughput estimation rather than introducing fixed
      CPU/GPU speed coefficients.

### 2.3 Simplify GUI state and handlers

**Location:** `gui.py`.

- [ ] Extract per-run initialization into `_reset_run_state()`.
- [x] Split the event handler into focused download, inference, stage,
      and completion handlers.
- [x] Remove stored device state if it is not displayed or otherwise used.
- [x] Avoid persistent `recognize_started` state; stage handling resets inference
      tracking at the recognizing transition.
- [x] Keep the process runner responsible for process lifetime and stream decoding.

Do not introduce a full MVC layer, an event bus, or a generic state-machine
framework for this window.

### 2.4 Bound diagnostic widget memory

- [x] Set reasonable `setMaximumBlockCount()` limits on both log widgets.
- [x] Retain the bounded diagnostic tail needed for error reporting.
- [x] Treat persistent full-log files as a separate decision, not an automatic
      logging subsystem expansion.

## 3. UX/UI Redesign

### 3.0 Agreed technology and design decisions

These decisions are settled for this improvement cycle, not open framework
selection questions. Implementation details may be adjusted to fit the existing
code, but changing the UI stack requires a separate discussion.

#### Framework and process architecture

- **Retain PyQt6 and Qt Widgets.** The planned interactions can all be implemented
  with the framework already used by the application.
- Do not migrate to Qt Quick/QML, Electron, a browser frontend, or another GUI
  toolkit. Animated, heavily custom interfaces are not a requirement here.
- Do not add a third-party widget suite or theme package for the initial redesign.
- Keep inference in the CLI subprocess, connected through `QProcess` and the
  versioned event protocol. A UI redesign must not move model loading into the
  window, the Qt event loop, or a GUI worker thread.
- Extend CLI argument forwarding for GUI settings where necessary; keep workflow
  and inference logic out of presentation code.

#### Visual direction

- Build a restrained desktop interface, not a web dashboard or an elaborate
  custom-painted skin.
- Use standard widgets, a system-aware palette, and a small amount of targeted
  Qt Style Sheets (QSS) for hierarchy and component treatment.
- Use consistent spacing, initially based on an 8/16/24 logical-pixel rhythm;
  adjust through layouts and size policies rather than fixed screen coordinates.
- Make the task title, selected recording, current stage, and next action more
  prominent than model names, filenames of model assets, or diagnostic messages.
- Keep one primary action per presentation state. Secondary actions must remain
  discoverable without competing visually with the main action.
- Use icons only as supporting cues. Status and important actions must remain
  understandable from text without depending on icon recognition or color.
- Follow the available system light/dark appearance, and verify contrast on each
  target platform. Qt does not guarantee identical theme behavior across OSes.
- Avoid fixed foreground/background combinations that break selection, disabled
  controls, focus indicators, or dark themes.
- Do not add a theme-selection preference or persistence/config subsystem merely
  to support this redesign.
- Keep application labels and messages Russian. English labels in this plan's
  wireframes describe meaning, not a localization change.

#### Qt implementation mapping

| Requirement | Preferred existing Qt facilities |
| --- | --- |
| Ready, processing, and result content | `QStackedWidget` where useful, with shared window controls kept outside pages |
| File drop area | A small widget with `setAcceptDrops()`, `dragEnterEvent()`, and `dropEvent()` |
| File and result cards | `QFrame`, `QLabel`, standard layouts, and size policies |
| Stage, elapsed time, and progress | `QLabel`, `QProgressBar`, and the existing timer/event stream |
| Collapsible advanced settings/details | `QToolButton` controlling a standard container widget |
| Language and device settings | `QComboBox` |
| Diagnostic copying | `QApplication.clipboard()` |
| Opening output files and directories | Existing `QDesktopServices` integration |
| Appearance | System palette, standard icons where suitable, limited QSS |
| Resizing and high-DPI behavior | Qt 6 scaling support, layouts, and size policies |

These are implementation preferences, not a mandate to wrap every Qt widget in
a new application class. Extract small components only when they clarify layout,
behavior, or testing. Presentation states do not require a generic state-machine
framework, a full MVC architecture, or a new event bus.

#### Plan versus a custom agent skill

For this cycle, keep concrete design decisions, work items, and acceptance
criteria in this plan. Keep permanent repository constraints in `AGENTS.md`.
Do not create a custom UX/UI skill now or duplicate these documents into one.

If UI refactoring later becomes a recurring workflow, consider a project skill at
`.opencode/skills/pyqt-ux-refactor/SKILL.md`. It should reference this plan and the
repository rules and describe a repeatable process: inspect the existing screen,
identify states, change one coherent slice, verify events and cancellation, run
tests, and check themes/scaling/keyboard access. It would complement the plan,
not replace the backlog or introduce new product requirements.

### Design objective

Users should understand the application without reading a technical log:

1. Select a recording.
2. Understand what is happening.
3. Open the resulting text.

### 3.1 Organize the screen around three states

#### Ready

- [x] Show file selection, essential settings, and one primary Transcribe action.
- [x] Avoid filling the initial screen with disabled result buttons.

#### Processing

- [x] Show the selected file, current stage, progress, elapsed time, and ETA when
      available.
- [x] Keep cancellation available and make its effect clear.
- [x] Disable settings that cannot change during a run.
- [x] Keep technical details collapsible rather than central.

#### Finished

- [x] Show a clear success or no-speech outcome.
- [x] Display processing time when available; source duration remains a follow-up.
- [x] Offer result actions and an obvious way to transcribe another recording.

These are presentation states, not a requirement for a state-machine framework.

#### Reference layout: ready

```text
+--------------------------------------------------------------+
| Transcribe a recording                                       |
| Audio and video are processed on this computer                |
|                                                              |
| +----------------------------------------------------------+ |
| | Drop an audio or video file here                          | |
| |                    [ Choose file ]                       | |
| +----------------------------------------------------------+ |
|                                                              |
| Language: [ Russian v ]    Device: [ Automatic v ]             |
| > Advanced settings                                          |
|                                                              |
|                                             [ Transcribe ]   |
+--------------------------------------------------------------+
```

After selection, replace the large drop area with a compact card containing the
filename, directory, and Choose another file action. Do not add a queue or imply
that several files can be processed together.

#### Reference layout: processing

```text
+--------------------------------------------------------------+
| lecture.mp4                                                  |
|                                                              |
| Finding speech in the recording                              |
| Identifying fragments to transcribe.                          |
| A percentage is not available during this stage.              |
|                                                              |
| [ Indeterminate progress indicator                         ] |
| Elapsed: 1 min 24 sec                            [ Cancel ]   |
|                                                              |
| > Details                                                    |
+--------------------------------------------------------------+
```

When measurable inference begins, replace the explanatory text and progress
mode, not the whole window:

```text
Transcribing speech                                        42%
[====================.................................       ]
Speech processed: 18 of 43 minutes
Approximately 3 minutes remaining | Elapsed: 2 minutes
```

The percentages and durations above are illustrative, not speed estimates or
fixed timing coefficients. If only an early coarse ETA is available, label it
as approximate rather than promising a precise finish time.

During downloads, use the same primary status area for preparation, explaining
the one-time download and privacy guarantees. Keep per-file byte progress honest;
do not invent an aggregate total or mix download and inference percentages.

### 3.2 Improve file selection

- [x] Add drag-and-drop for a single audio/video file.
- [x] Provide a visible drop area and a Choose file button.
- [x] Show a compact selected-file card with name and directory.
- [x] Show the filename prominently and the directory as secondary information.
- [x] Provide a Choose another file action through the file picker.
- [x] Preserve manual path entry without making it the main interaction.
- [x] Wrap long paths so they do not dominate a single horizontal row.

### 3.3 Explain stages and progress clearly

Display meaningful stages:

1. Checking the file.
2. Downloading model assets, only if needed.
3. Loading the model into memory.
4. Finding speech with VAD.
5. Transcribing speech.
6. Saving results.

- [x] Show a prominent stage title with a brief explanation.
- [x] Use an indeterminate indicator when measurable progress is unavailable.
- [x] Do not invent an overall percentage across unrelated stages.
- [x] Label inference progress as processed speech duration, not total recording
      position.
- [x] Make stage changes explicit when the progress indicator changes meaning.
- [x] Show elapsed time and approximate remaining time without implying precision.
- [x] Replace the absence-of-messages warning with neutral wording: computation
      can legitimately continue without new events.

### 3.4 Present first-run downloads as expected preparation

- [x] Show the model-download explanation only when assets are actually missing.
- [x] Explain that the model remains in the local cache and the recording is not uploaded.
- [x] Explain that approximately 1.6 GB is downloaded once and cached.
- [x] Explain that subsequent use can work offline with a complete cache.
- [x] Reassure users that their recording is not uploaded.
- [x] Make filenames and file indices secondary technical information.
- [x] Show progress only for the current file and only show a percentage if its total is known;
      otherwise retain honestly labeled per-file progress.

### 3.5 Move logs into collapsible details

- [x] Make current status, required action, and results the main content.
- [x] Move routine and technical messages into a collapsible Details section.
- [x] Expand relevant details automatically after an error.
- [x] Add Copy diagnostics.
- [x] Surface no-speech warning outside the log.

### 3.6 Make readable text the primary result

- [x] Use Open text as the primary result action, opening the Markdown output.
- [x] Keep Markdown as the output format and provide JSON as an alternative.
- [x] Offer Open folder as a secondary action and JSON as an alternative format.
- [x] Provide Transcribe another recording.
- [x] Distinguish a successful transcription from a completed run with no speech.

Example structure, with final UI labels localized consistently with the app:

```text
Transcription ready
Recording: 49 seconds | Processing time: 12 seconds

[ Open text ]  [ Open folder ]
Other formats: JSON

[ Transcribe another recording ]
```

### 3.7 Make errors actionable

- [x] Provide specific explanations for GPU out-of-memory, failed downloads,
      missing audio tracks, missing FFmpeg, and output permission/write errors.
- [x] Offer explicit Retry on CPU and Retry download actions.
- [x] Offer Choose another file and Details actions.
- [x] Preserve technical diagnostics without presenting a traceback as the main
      user-facing explanation.
- [x] Do not silently switch devices or repeat expensive inference without consent.
- [x] Preserve cancellation behavior: user cancellation is not an error dialog.

### 3.8 Expose useful settings without clutter

Essential settings:

- [x] Recording language.
- [x] Processing device: Automatic, CPU, or NVIDIA GPU.

Collapsible advanced settings:

- [x] Word-level timestamps.
- [x] Markdown paragraph duration.
- [x] Raw-text retention.

Language selection:

- [x] Offer the languages listed in the pinned model configuration.
- [x] Keep Russian easy to select and preserve sensible defaults.
- [x] Explain that explicitly choosing a known language is preferable to automatic
      detection for a single-language recording.

### 3.9 Polish layout and accessibility

- [ ] Use consistent spacing and clear visual hierarchy.
- [ ] Keep one prominent primary action per screen state.
- [ ] Emphasize the transcription task rather than the model's technical name.
- [ ] Move model identification into secondary details or About information.
- [ ] Respect system light/dark themes; avoid incompatible hardcoded colors.
- [ ] Pair status colors with text rather than relying on color alone.
- [ ] Check keyboard navigation and focus behavior.
- [ ] Check display scaling at 125–200% and long filenames/paths.

### 3.10 UI verification and completion criteria

Automated behavior tests and visual checks serve different purposes. Passing
offscreen Qt tests does not establish that a screen looks correct or works with
every platform's theme and display scaling.

- [x] Verify ready, selected-file, processing, successful-result, no-speech,
      cancelled, and error presentations. Error/cancellation variants do not
      require introducing additional top-level pages if a shared layout suffices.
- [x] Confirm that ordinary operation does not require opening Details.
- [x] Confirm that the primary action and current stage can be identified at a
      glance and that result actions are not shown as an initial wall of disabled
      controls.
- [x] Confirm that repeated runs clear stale progress, errors, result paths, and
      device-specific retry state.
- [x] Verify that every exposed setting reaches the CLI with the expected value.
- [ ] Verify keyboard access, sensible tab order, visible focus, and cancellation.
- [ ] Check resizing, long filenames/paths, system light/dark appearance, readable
      disabled states, and scaling at 125%, 150%, and 200% where available.
- [ ] Check target-platform appearance on Windows, Linux, and macOS where available;
      record untested platforms explicitly rather than claiming coverage.
- [x] Run headless GUI tests with dialogs mocked; do not let modal dialogs hang
      the automated suite.
- [x] Confirm that no model/inference imports or new UI dependencies were added
      to accomplish presentation changes.

## 4. Installation and Reproducibility

### 4.1 Make CPU/CUDA selection reliable

**Locations:** `install.sh`, `install.bat`.

Changing the pip index does not by itself guarantee replacement of an already
installed distribution that satisfies the requested package names.

- [x] Inspect the installed PyTorch build before deciding what to install.
- [x] Ensure an explicit CPU/CUDA selection actually changes the build when needed.
- [x] Verify the resulting installation rather than only reporting import success.
- [x] Do not report unconditional success for an explicit CUDA request when CUDA
      remains unavailable; provide an actionable explanation.
- [x] Keep Windows and Unix behavior aligned through a shared Python installer helper.

### 4.2 Define a reproducible tested environment

- [x] Document the locally verified Python/PyTorch versions without claiming a
      cross-platform support matrix.
- [ ] Add appropriate constraints for a reproducible supported environment.
- [x] Keep dependency updates deliberate and covered by tests.
- [ ] Recheck the internal progress adapters when updating the model revision or
      Hugging Face Hub interface.

Do not freeze every dependency indiscriminately or assume one lock configuration
will suit every OS and PyTorch build.

### 4.3 Keep scripts and documentation synchronized

- [x] Keep `README.md` synchronized with UI/output changes. Installer and launcher
      scripts remain unchanged because setup behavior did not change.
- [x] Document overwrite behavior, new settings, and relevant limitations.
- [x] Keep the plan's English documentation separate from the application's
      existing Russian user-facing messaging conventions.

### 4.4 Record the model revision in output metadata

- [x] Include the exact model revision alongside the model identifier.
- [x] Review output-schema compatibility and repository versioning rules: add
      processing metadata while keeping the segment structure unchanged and the
      existing schema version at 1.0.
- [x] Update format tests; checked-in expected output remains transcript-focused.
- [x] Preserve segment structure without a version bump.

## 5. Test Improvements

The progress infrastructure is currently better covered than the final artifacts.
Prioritize the file-to-results workflow.

### 5.1 Fast workflow and export tests

- [x] Exercise `run()` with mocked transcription and real temporary output files.
- [x] Verify directory creation, JSON structure, Markdown content, and completion
      events.
- [x] Cover empty results, `--words`, `--no-raw`, timestamps, and paragraph grouping.
- [x] Cover existing outputs, temporary-write failures, replacement failures, and
      failure while saving the second output.
- [x] Verify that errors do not emit completion or prematurely destroy old outputs.
- [x] Test positive-value validation for paragraph duration.

### 5.2 Protocol and ETA tests

- [x] Cover missing fields, wrong field types, unsupported versions, and the chosen
      unknown-event policy.
- [x] Verify that malformed events produce diagnostics without GUI crashes.
- [x] Test all ETA return paths for a consistent set of fields.
- [x] Cover warmup, duplicate updates, and observed-throughput behavior.
- [x] Move pure ETA tests from `tests/test_gui.py` into reporting tests so they do
      not require Qt.
- [x] Fix the slow-batch test to use monotonically increasing timestamps rather
      than time values that move backward.

### 5.3 Media integration tests

- [x] Generate small media fixtures with FFmpeg, including WAV and real MKV/WebM.
- [x] Verify real probe behavior, including missing stream-duration metadata.
- [x] Verify rejection of files without audio.
- [x] Cover a video/audio duration mismatch for the chosen fallback policy.

### 5.4 Installer tests

- [ ] Preserve the existing early FFmpeg failure coverage.
- [x] Cover invalid arguments before environment changes.
- [x] Test CPU/CUDA selection, existing-installation handling, and verification
      behavior using isolated/fake commands rather than installing large packages.

### 5.5 GUI tests

- [x] Cover ready, processing, finished, no-speech, and error presentations.
- [x] Cover retry actions and reset behavior between runs.
- [x] Preserve process streaming, cancellation, and close-window cleanup tests.
- [x] Mock message dialogs in headless tests so error paths cannot hang the suite.
- [x] Cover file selection/drop validation and essential settings propagation.

### 5.6 Optional model regression check

- [ ] Add a separate opt-in run on `example/lecture_example.wav`.
- [ ] Compare transcription text with `example/expected/` rather than comparing
      volatile metadata such as creation time.
- [ ] Keep this check out of the default fast unit-test suite.

## 6. Explicitly Deferred Scope

Do not add these without a separate request and design discussion:

- Batch processing or a task queue.
- Resume/checkpoint support for interrupted inference.
- Multiple models or a model plugin architecture.
- Speaker diarization.
- A service or HTTP API.
- A configuration subsystem.
- Application-level VAD or audio chunking.
- Task history.
- An embedded transcript editor.

An in-app text preview can be reconsidered later if opening an external text file
proves inconvenient. It is not part of the initial UX redesign.

## 7. Decisions to Resolve Before Implementation

1. How should unknown protocol event kinds be handled while validating known ones?
2. Which advanced settings are genuinely useful to the GUI audience?
3. What tested Python/PyTorch combinations and constraints should be supported?
4. How should model-revision metadata be introduced under the output-schema policy?

## 8. Suggested Delivery Order

### Phase 1 — Reliable input and output

1. [x] Fix missing-duration handling for MKV/WebM.
2. [x] Define overwrite behavior and implement safer output writing.
3. [x] Add end-to-end orchestration tests with mocked inference and export tests.
4. [x] Validate `--group-sec` before expensive work and validate installer
   arguments before environment changes.

### Phase 2 — Simpler internal contracts

1. Make ETA results consistent and clean up unused state.
2. Validate process events.
3. Extract export responsibilities from `stt.py`.
4. Simplify GUI reset and event handling.
5. Bound log widget memory.

### Phase 3 — Main UX redesign

1. Follow the agreed PyQt6 Widgets stack and visual direction in section 3.0;
   implement a coherent ready/processing/result layout before visual polish.
2. Add a selected-file card and drag-and-drop.
3. Clarify stage/progress and first-run download messaging.
4. Collapse technical logs and add diagnostic copying.
5. Improve result actions and actionable error presentations.
6. Verify the UI behavior and reset paths against section 3.10; preserve the CLI
   subprocess boundary and avoid adding UI libraries or a custom agent skill.

### Phase 4 — Settings and reproducibility

1. Add GUI device selection and selected advanced settings.
2. Expand supported language choices.
3. Make PyTorch build selection/switching reliable.
4. Define the tested dependency environment and constraints.
5. Add model-revision metadata with an explicit schema compatibility decision.
6. Synchronize scripts, README, and output examples.

### Phase 5 — Final polish and regression checks

1. Check themes, spacing, keyboard access, scaling, and long paths.
2. Complete GUI and installer coverage for the new behavior.
3. Add the optional model regression check.
4. Run the full fast test suite and the opt-in reference transcription check before
   considering the improvement cycle complete.

## Overall Success Criteria

- Valid supported recordings are accepted without unnecessary metadata-related
  rejection.
- Save failures are clearly reported and do not truncate old results during
  temporary output preparation.
- Invalid process messages cannot crash GUI event handlers.
- Users can identify the current stage and next action without reading logs.
- Readable transcription is the primary completion action.
- Explicit device/build choices behave predictably.
- Existing transcription text remains consistent with the reference example.
- The application remains a focused, local, single-file transcription tool.

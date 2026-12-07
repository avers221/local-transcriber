# GUI Refactor: Task Plan

## Goal

Make `gui.py` easier to understand and change by separating page construction
and page-specific presentation from process orchestration. Preserve the current
Russian UI, CLI invocation, event protocol, cancellation semantics, and
transcription outputs. This is a structural refactor, not a redesign.

## Current structure and pain points

- `TranscriptionRunner` already owns `QProcess`, stream buffering, and event
  validation; keep that responsibility there.
- `MainWindow` still builds all three pages, owns diagnostics widgets, tracks run
  state, interprets events, formats progress, chooses outcomes, and handles
  file/open/retry actions.
- Page-specific controls are exposed as many `MainWindow` attributes. Tests
  depend on these implementation details, so extracting widgets will require
  moving assertions to the relevant page's public behavior rather than adding
  compatibility aliases indefinitely.
- File selection currently uses a `QLineEdit` that is not added to a layout, but
  tests and launch paths use it to set a source. Characterize this behavior and
  decide whether the intended UI is a visible editable path or a selected-file
  model before changing it. Do not silently remove typed-path support.
- Run state is stored in many scalar attributes and reset manually. Extracting
  state may help, but should be a separate, justified step rather than bundled
  with page extraction.

## Constraints

- Keep the GUI free of model, PyTorch, and Transformers imports.
- Keep `TranscriptionRunner` as the process/protocol boundary.
- Do not change event meanings, CLI options, file formats, output schema, or
  user-visible behavior as part of the refactor.
- Keep event-code decisions introduced by the structured-error change intact;
  never reintroduce message-text parsing for outcomes or recovery actions.
- Preserve cancellation behavior: child process is terminated, no partial
  result is reported as success, and cancellation is not shown as an error.
- Do not add MVC/MVVM, a general-purpose framework, or abstractions without a
  concrete current use.
- Keep all plans and repository notes in English. Do not add local environment
  paths to project files.
- For implementation, follow RED → GREEN → REFACTOR one behavior at a time.
  Never write production code before observing the corresponding test fail.
  Do not change or remove existing tests without first asking the user.
- Commit after the implemented feature is complete and verified; do not push.

## Proposed target shape

Keep `gui.py` as the application entry point and window coordinator. Extract
small `QWidget` components under `stt_app/` only when their public interface is
clear:

- `ReadyPage`: selected-file presentation, language/device/options controls,
  browse/drop interactions; emits a start request and file-selection actions.
- `ProcessingPage`: stage text, progress, elapsed time, and cancel action; offers
  methods to display stage/download/inference progress.
- `ResultPage`: success/no-speech/error presentation and open/retry/new-run
  actions; accepts structured result data and emits user actions.
- `DiagnosticsPanel` (optional, only if it stays cohesive): user log, technical
  log, copy action, and details toggle.

The coordinator should connect page signals to existing workflow actions,
forward validated runner events to the appropriate page, maintain the current
run lifecycle, and switch the active page. Pages should not know about
`TranscriptionRunner`, CLI arguments, model internals, or one another.

Do not create all four components automatically. Start with the page that gives
the clearest boundary; keep diagnostics in the window if extracting them does
not reduce coupling.

## Work sequence

### 1. Characterize behavior before moving code

- [x] Review existing `tests/test_gui.py` and map coverage to file selection,
      settings, progress, completion, errors/retries, diagnostics, cancellation,
      process startup/teardown, and repeat runs.
- [x] Add coverage for the visible Browse-button contract: the mocked file
      dialog result becomes the selected source. This test was added during final
      cleanup rather than before the ReadyPage extraction; it records a sequencing
      deviation, not a claim that characterization preceded that move.
- [x] Characterize how users set a path: drag/drop and browse are the visible UI
      paths; `file_edit` was not in any layout, so it was a hidden test/programmatic
      holder, not typed user entry. Replaced that holder with ReadyPage's explicit
      `selected_source` API.
- [x] Record the current page transitions and the mapping from event codes to
      visible messages/actions.

### 2. Extract `ReadyPage`

- [x] Add a contract test for `ReadyPage.selected_source`; observed it fail with
      `AssertionError: False is not true` before the extraction.
- [x] Move ready-page widget construction and file/settings presentation into
      `stt_app/ready_page.py` (or a similarly named module).
- [x] Expose a small interface: `selected_source`, an `options` accessor, and a
      start signal. Browse and drop handling stay within the page; validation and
      drag/drop behavior are preserved.
- [x] Connect the page interface from `MainWindow`; keep process startup and
      argument construction in the coordinator for this step.
- [x] Move tests that inspect ready-page behavior to its public interface where
      appropriate; retain window-level tests for integration and page flow.
- [x] Run focused GUI tests and the full suite before proceeding.

### 3. Extract `ProcessingPage`

- [x] Add a failing test for processing stage presentation through the intended
      page interface; observed the assertion fail because `show_stage` was absent.
- [x] Move processing widgets and rendering methods into
      `stt_app/processing_page.py`.
- [x] Keep `InferenceEta`, download formatting, and duration formatting in their
      existing shared reporting module; avoid duplicating calculations.
- [x] Move timer display and progress updates behind explicit page methods while
      keeping timer lifecycle ownership clear in `MainWindow`.
- [x] Cover indeterminate progress, per-file download bytes, inference percent
      and ETA, elapsed time, waiting notice behavior, and cancel signal.
- [x] Run focused GUI tests and the full suite.

### 4. Extract `ResultPage`

- [x] Add a failing success-presentation contract test; observed the assertion
      fail because `show_success` was absent.
- [x] Move result controls, result/error rendering, and their signals into
      `stt_app/result_page.py`.
- [x] Pass explicit result data (paths, duration, elapsed time, no-speech state,
      error code/message) to the page. Continue to choose recovery actions by
      error code, never by message wording.
- [x] Keep filesystem opening and retry orchestration in `MainWindow`; the page
      emits actions rather than starting a run itself.
- [x] Cover success, no-speech, unknown error code, GPU retry, download retry,
      disabled output actions on failure, and new-run action.
- [x] Run focused GUI tests and the full suite.

### 5. Simplify coordinator and run lifecycle

- [x] Remove page-construction methods and page-specific widget manipulation
      from `MainWindow`; retain only wiring, event routing, lifecycle, and
      application-level actions.
- [x] Consolidate start/finish/cancel/start-failure transitions only where tests
      demonstrate duplicated or inconsistent lifecycle handling.
- [x] Consider replacing manually reset scalar state with a small `RunState`
      dataclass. Not adopted: state is consumed by distinct event, presentation,
      and lifecycle handlers, and grouping it now would only add indirection
      without clarifying a new invariant.
- [x] Ensure each run resets its own error code/message, output paths, progress
      data, and warning state, without stale UI values appearing in a new run.
- [x] Preserve cleanup ordering: stop timer, restore controls, handle
      cancellation, then decide success/failure after child completion.

### 6. Diagnostics and final cleanup (optional)

- [x] Review diagnostics cohesion; logs, technical lines, copy behavior, and
      duplicate-warning tracking formed a cohesive panel and were extracted.
- [x] Preserve bounded logs and remove duplicate copied technical lines. Added
      a test first; observed a failure because the duplicate count was 2, not 1.
- [x] Remove obsolete imports, methods, and test access to former window
      internals. Do not retain proxy attributes solely to preserve test shape.
- [x] Review names, signal signatures, module boundaries, and comments for
      consistency with nearby code.

## Verification and delivery

- [x] For behavior tests added during the active work, report the observed RED
      failure before implementation and then the focused GREEN result. The Browse
      characterization test is a documented sequencing exception from ReadyPage.
- [x] After each extraction milestone, run `python -m unittest discover tests`.
- [x] Run the final full suite: `python -m unittest discover tests`.
- [x] Run `git diff --check` and review for unrelated behavior or files.
- [x] Verify no GUI module imports the model or inference dependencies.
- [x] Verify no changes to CLI event semantics, output JSON/Markdown, or
      `schema_version`.
- [x] Create commits for completed refactor milestones; do not push.
- [x] Report the actual test output and any checks not run.

## Acceptance criteria

- `MainWindow` is a coordinator, not the owner of all page layouts and
  presentation details.
- Each extracted page has a small explicit interface and can be tested without
  reaching through dozens of `MainWindow` attributes.
- Existing file-selection, processing, diagnostics, result, retry, cancellation,
  and repeat-run behavior is preserved.
- Error and warning outcomes continue to use stable codes, not message text.
- The complete test suite passes, with no unrelated CLI or transcription-output
  changes.

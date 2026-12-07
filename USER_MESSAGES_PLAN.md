# User-Facing Message Catalogs: Implementation Plan

## Goal

Make message catalogs the single source of truth for canonical Russian text
shown or emitted by the GUI and CLI. Runtime code and tests must look up
canonical wording by stable keys instead of repeating Russian formulations.
Changing a catalog entry must not require searching runtime code or tests for
copies of that wording.

## Scope and constraints

- Cover user-facing text in `gui.py`, `stt.py`, and the runtime modules that
  supply or render their messages: `ready_page.py`, `processing_page.py`,
  `result_page.py`, `diagnostics_panel.py`, `reporting.py`, `model_download.py`,
  `gigaam_progress.py`, and `huggingface_progress.py`.
- Keep `stt_app/errors.py` as the sole source of canonical error and warning
  messages. Do not duplicate its entries in a general message catalog.
- Add a plain-Python message catalog module (proposed: `stt_app/messages.py`)
  with separate, clearly named dictionaries for GUI copy, CLI copy, stage
  presentation, progress/reporting templates, and other non-error messages as
  needed. Avoid importing Qt, PyTorch, Transformers, or model code from it.
- All user-facing labels, placeholders, tooltips, file filters, language/device
  labels, statuses, progress strings, stage titles/descriptions, CLI help and
  informational output, and formatted user-facing download warnings are in
  scope. A Russian literal must not remain embedded in those runtime call
  sites.
- A distinct user-facing formulation may have its own catalog entry. The
  requirement is one canonical definition per formulation, not forcing
  different messages to share an inexact string.
- Keep stable event names, error codes, warning codes, and stage identifiers as
  machine-readable keys. GUI control flow and recovery decisions must never
  depend on catalog text or event-message wording.
- Preserve CLI options and behavior, JSONL protocol version and payload
  semantics, transcription output JSON/Markdown content and schema, and
  existing error/warning behavior.
- Do not move exported Markdown template text from `stt_app/export.py`, README
  copy, installer messages, or test-only synthetic text into these catalogs;
  those are separate output/documentation surfaces. Error wording remains in
  `errors.py` as noted above.
- Do not overwrite or amend existing plans while implementing this plan.
- Create a commit for the completed feature; do not push.

## 1. Inventory and define catalog boundaries

- [x] Review every Russian literal in the scoped runtime modules and classify
      it as GUI copy, stage/event copy, CLI/help copy, progress/reporting copy,
      existing error/warning copy, or technical diagnostic.
- [x] Add `stt_app/messages.py` with stable symbolic keys and typed/grouped
      catalogs. Prefer named constants for keys used by multiple modules where
      that avoids duplicated key strings.
- [x] Put each canonical non-error user-facing formulation in exactly one
      catalog value. For dynamic text, store the complete format template in
      the catalog and pass dynamic values as formatting arguments.
- [x] Keep `ERROR_MESSAGES` and `WARNING_MESSAGES` in `stt_app/errors.py` as
      their existing sole source. Tests and runtime callers must refer to
      those dictionaries by error/warning code.
- [x] Define stage presentation by stable stage key, not by matching or
      interpreting the human-readable `message`. Keep event-message copy and
      GUI title/description entries distinct only where they are genuinely
      different user-facing formulations.
- [x] Preserve language option codes and device identifiers as machine values;
      localize only their visible labels through the catalog.

## 2. Characterize catalog-backed behavior before migration

- [x] For each small behavior group, add or update one public-boundary test
      before changing its implementation, run it, and record an assertion
      failure for the intended reason.
- [x] For existing canonical-message tests, first make expected values refer
      to catalog entries or catalog templates. Do not copy a canonical Russian
      formulation into a test assertion, expected string, or event fixture.
- [x] Do not add tests whose purpose is to assert that a catalog module exists,
      enumerate its keys, or validate each catalog field. The catalog is the
      source referenced by behavior tests, not a separately tested schema.
- [x] For tests of behavior independence from wording, use explicitly
      synthetic, non-canonical messages as inputs; assert the result by code,
      stage, or observable action. Such test data must not masquerade as the
      canonical user-facing copy.
- [x] Keep tests that validate formatting behavior data-driven: expected text
      is produced by formatting the relevant catalog template with the test
      values, rather than restating the template in the test.
- [x] Do not weaken, skip, or delete existing tests. If a test's intended
      contract is unclear or appears incorrect, stop and ask rather than
      silently changing its meaning.

## 3. Migrate GUI messages

- [x] Replace embedded user-facing text in `gui.py` with catalog lookups,
      including window/header text, invalid-selection dialogs, preparation and
      cancellation copy, status text, and messages assembled around download
      warnings.
- [x] Replace embedded text in `stt_app/ready_page.py`, including file filter,
      language/device labels, selection and drag/drop prompts, options,
      tooltips, status messages, and browse-dialog title.
- [x] Replace embedded text in `stt_app/processing_page.py`, including stage
      defaults, progress formats, elapsed time, ETA/wait notices, and
      recognition/download labels.
- [x] Replace embedded text and formatted summaries in
      `stt_app/result_page.py` with catalog lookups while continuing to select
      outcomes and recovery actions by codes/state.
- [x] Replace embedded text in `stt_app/diagnostics_panel.py`, including
      details/copy labels, placeholders, and copy confirmation.
- [x] Preserve `DiagnosticsPanel` bounded-log and copy behavior. Catalog
      migration must not introduce duplicated copied lines or change which
      diagnostics are retained.

## 4. Migrate CLI, events, and progress/reporting messages

- [x] Replace non-error user-facing strings in `stt.py`, including argparse
      description/help, validation text, stage/log/source/completion messages,
      and formatted elapsed/speed output.
- [x] Preserve argparse option names, destinations, defaults, and exit behavior.
      Keep parser-generated framework wording outside the catalog unless this
      application explicitly supplies that wording.
- [x] Replace stage and download-status strings in
      `stt_app/model_download.py`; use stable stage keys and catalog templates.
- [x] Replace user-facing compatibility messages and progress labels in
      `stt_app/gigaam_progress.py` and `stt_app/huggingface_progress.py`.
      Preserve technical exception details and their stderr/diagnostic routing.
- [x] Replace user-facing warning explanations, duration units, and download
      progress templates in `stt_app/reporting.py`, without moving existing
      error/warning catalog entries or changing their codes.
- [x] Keep event `message` fields for display and diagnostics only. Do not
      change event names, codes, stage values, event version, or make GUI
      decisions based on message text.

## 5. Update tests to enforce the single source of truth

- [x] Update `tests/test_gui.py` so canonical UI text expectations use the
      matching catalog entry/template. Keep behavioral assertions on codes,
      selected pages, enabled actions, and signals independent of wording.
- [x] Update `tests/test_stt.py` so canonical CLI output and event-message
      expectations use catalog entries/templates; retain assertions on event
      types, codes, stage identifiers, exit status, and payload shape.
- [x] Update `tests/test_reporting.py`, `tests/test_model_download.py`, and
      `tests/test_errors.py` so canonical messages are checked against their
      authoritative catalog entry (`messages.py` or `errors.py`) rather than a
      duplicated formulation.
- [x] Review other tests for canonical strings arising from the scoped
      runtime, including fixtures passed into GUI/event consumers. Replace
      those copies with catalog lookups. Keep unrelated installer, export, and
      synthetic technical-diagnostic tests outside this catalog migration.
- [x] Keep existing public behavior tests, replacing hard-coded canonical
      expected wording with direct catalog references. Do not add redundant
      dictionary-content tests; tests should verify observable behavior against
      catalog values.
- [x] Ensure code-based recovery tests continue to send the same stable code
      with different synthetic wording and assert identical recovery behavior.

## 6. Audit completeness and verify

- [x] Search all scoped runtime files for Russian literals. For every remaining
      match, document why it is a machine value, technical diagnostic, error
      catalog entry, or an explicitly excluded output surface; migrate any
      remaining canonical UI/CLI text.
- [x] Search tests for copied canonical Russian strings from the scoped runtime
      and existing error/warning catalogs. Replace every such expected value or
      canonical fixture with the authoritative dictionary lookup.
- [x] Review catalog keys and formatting placeholders during code review and
      confirm each canonical formulation has one authoritative value; no
      separate catalog-schema test is required.
- [x] Verify `gui.py` and the GUI-side `stt_app` modules still do not import
      PyTorch, Transformers, or model code.
- [x] Run focused tests for each changed behavior group and report the actual
      RED failure before implementation and GREEN result after implementation.
- [x] Run the full suite: `python -m unittest discover tests`.
- [x] Run `git diff --check` and review the complete diff for unrelated changes
      and preserved CLI/event/output contracts.
- [ ] Create a commit for the completed feature, do not push, and report the
      commit plus actual verification output and any checks not run.

## Acceptance criteria

- Changing a canonical Russian formulation requires editing its catalog entry
  only; no runtime call site or test expected string has to be edited to match.
- Canonical Russian user-facing text in the scoped GUI/CLI runtime is not
  duplicated outside its authoritative catalog (existing errors and warnings
  remain authoritative in `errors.py`).
- Tests verify rendered/output messages by referring to catalogs and verify
  behavior by stable codes, stages, and observable outcomes—not by parsing
  human-readable wording.
- Changing a message while retaining its code/stage does not alter outcome,
  recovery behavior, or protocol interpretation.
- Existing event, CLI, transcription, and exported-output contracts remain
  unchanged, and the full test suite passes.

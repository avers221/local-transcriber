# Package Structure Cleanup Plan

## Goal

Remove the catch-all `stt_app` package by moving its existing modules into
top-level packages with clear responsibilities. Keep the change structural:
preserve CLI and GUI behavior, the event protocol, transcription output, and
user-visible text. Do not split files into new subpackages or introduce new
architectural layers.

## Proposed target structure

```text
stt.py
gui.py

ui/
    __init__.py
    ready_page.py
    processing_page.py
    result_page.py
    diagnostics_panel.py
    transcription_runner.py

models/
    __init__.py
    model_download.py
    huggingface_progress.py
    gigaam_progress.py

core/
    __init__.py
    errors.py
    messages.py
    reporting.py
    export.py
```

`gui.py` remains the GUI entry point and window coordinator. `stt.py` remains
the CLI entry point and recognition workflow.

## Module move map

| Current module | Destination | Responsibility |
| --- | --- | --- |
| `stt_app/ready_page.py` | `ui/ready_page.py` | File selection and run options |
| `stt_app/processing_page.py` | `ui/processing_page.py` | Processing progress presentation |
| `stt_app/result_page.py` | `ui/result_page.py` | Result and error presentation |
| `stt_app/diagnostics_panel.py` | `ui/diagnostics_panel.py` | GUI diagnostics presentation |
| `stt_app/transcription_runner.py` | `ui/transcription_runner.py` | Qt child-process and event boundary |
| `stt_app/model_download.py` | `models/model_download.py` | Pinned model asset preparation |
| `stt_app/huggingface_progress.py` | `models/huggingface_progress.py` | Hugging Face download progress adapter |
| `stt_app/gigaam_progress.py` | `models/gigaam_progress.py` | GigaAM inference progress adapter |
| `stt_app/errors.py` | `core/errors.py` | Stable error codes and messages |
| `stt_app/messages.py` | `core/messages.py` | Shared non-error message catalogs |
| `stt_app/reporting.py` | `core/reporting.py` | Event reporting and shared formatting |
| `stt_app/export.py` | `core/export.py` | JSON and Markdown output construction |

After the moves and import updates, remove `stt_app/__init__.py` and ensure no
tracked files remain under `stt_app/`.

## Package boundaries

- `ui/` contains Qt pages and the `QProcess` runner. It must not import model,
  PyTorch, or Transformers code.
- `models/` contains model download and progress integration. It must not
  contain Qt widgets or GUI presentation.
- `core/` contains the shared application contracts and output helpers listed
  above; it is not a general-purpose location for unrelated modules.
- Do not create or populate `stt_api/`, `utils/`, or `repositories/` as part of
  this change. The current application has no API or repository layer, and
  generic utility buckets would recreate the catch-all problem.
- Do not split the contents of existing modules, redesign `stt.py` or `gui.py`,
  or introduce MVC/MVVM, service layers, or abstractions without a concrete
  requirement.

## Implementation sequence

1. Review all imports, relative imports, test imports, `patch(...)` targets,
   documentation references, and launch scripts that refer to `stt_app`.
2. Preserve existing behavior tests; do not weaken, skip, or delete them. Where
   a public-boundary characterization test is needed for a move, add one test
   for the next small behavior, run it, and confirm the intended assertion
   failure before changing production code.
3. Move the GUI modules to `ui/` and update their internal imports and callers.
   Run the focused GUI tests and the full test suite.
4. Move the model integration modules to `models/` and update their imports.
   Run the focused model-download and CLI tests, then the full test suite.
5. Move the shared modules to `core/` and update imports in application code
   and tests. Update test patch targets to the modules' new public locations
   without changing what the tests verify.
6. Search the repository for stale `stt_app` imports/references and confirm
   none remain in active code. Review package boundaries, including that the
   GUI-side modules do not import PyTorch, Transformers, or model code.
7. Verify the full test suite, the optional reference-audio model regression
   when its model/environment is available, and `git diff --check`.
8. Review the diff for unintended behavior or output changes. Commit the
   completed refactor; do not push.

## Constraints and acceptance criteria

- Keep `stt.py` and `gui.py` as working entry points.
- Preserve CLI options, event names and payload meanings, error-code behavior,
  cancellation semantics, JSON schema, Markdown output, and canonical message
  text.
- Keep all repository plans and agent notes in English; do not add local
  environment paths to project files.
- Do not modify the existing `GUI_REFACTOR_PLAN.md`, `ERROR_CODES_PLAN.md`, or
  `USER_MESSAGES_PLAN.md` as part of this task.
- No production behavior changes are included in the refactor.
- The full test suite passes, no active code imports from `stt_app`, GUI modules
  remain free of inference dependencies, and the change is committed without
  pushing.

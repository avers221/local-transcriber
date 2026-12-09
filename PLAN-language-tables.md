# Plan: Unify language tables and model-specific strings

Status: approved by the user, not yet implemented.

## Problem

Language labels are stored inconsistently:

- GigaAM: `LANGUAGE_KEYS` in `core/messages.py` maps codes to
  `GUI_MESSAGES` keys (`language_ru`, ...), labels resolved from the
  canonical message pool.
- Whisper: 100 Russian labels are hardcoded as `(code, label)` tuples
  directly in `models/whisper.py` (lines 28–130).

Two related strings claim to be shared but are GigaAM/Whisper-specific:

1. `CLI_MESSAGES["description"]` says "Транскрибация аудио/видео через
   GigaAM-Multilingual-v2" — a CLI-wide description naming one model.
2. The `LANGUAGE_KEYS` comment says "The language codes GigaAM speaks",
   yet the GUI rebuilds its combo from the per-model `LANGUAGES`
   tables delivered via the `models` event, so the comment no longer
   describes what the tuple is used for.

## Decision (agreed with the user)

Move Whisper's tuple **as a tuple** into `core/messages.py`, next to
`LANGUAGE_KEYS`, under the name `WHISPER_LANGUAGES`. Explicitly agreed:

- **Separate tables per model stay separate.** GigaAM keeps
  `(code, GUI_MESSAGES-key)` form, Whisper keeps `(code, label)` form.
  The duplicated language codes across the two tables are correct and
  are not to be unified or deduplicated.
- **Never merge the two tuples.** No shared structure, no dict
  conversion — only relocation under a descriptive name.
- `models/whisper.py` keeps exposing `LANGUAGES` (as
  `LANGUAGES = WHISPER_LANGUAGES`), because `stt.list_models` and the
  tests address every backend uniformly through `backend.LANGUAGES`.

`GUI_MESSAGES["download_privacy"]` ("около 1,6 ГБ") stays untouched —
user's explicit instruction.

## TDD cycles

Test command: `python -m unittest discover tests` (GUI headless:
`QT_QPA_PLATFORM=offscreen`). Commit after each cycle.

### Cycle 1 — relocate the tuple (refactor, no behavior change)

- `core/messages.py`: insert the `WHISPER_LANGUAGES` tuple unchanged
  after `LANGUAGE_KEYS` (placement is forced: the tuple's first entry
  references `GUI_MESSAGES["language_auto"]`, which is defined above),
  with a one-line comment naming the model it belongs to; mirror the
  comment on `LANGUAGE_KEYS` (GigaAM's table).
- `models/whisper.py`: delete the inline tuple, import
  `WHISPER_LANGUAGES`, re-expose `LANGUAGES = WHISPER_LANGUAGES`.
- No new RED test: behavior is byte-identical, so the guard is the
  existing coverage (`test_whisper.py::test_language_table_is_whisper_
  full_set_plus_auto` asserts the full code list, order and non-empty
  labels; `test_gui.py` combo tests assert what the GUI shows; the
  `models` event test compares `whisper.LANGUAGES`). These must pass
  before and after without edits. Additionally diff the table against
  a snapshot taken before the move.
- Commit.

### Cycle 2 — de-model the CLI description (RED → GREEN)

- RED: test on `stt.build_parser().description` — expect the new
  wording; fails on the current "…через GigaAM-Multilingual-v2".
- GREEN: `CLI_MESSAGES["description"]` → "Транскрибация аудио/видео в
  JSON и Markdown".
- Commit (may be combined with cycle 3).

### Cycle 3 — fix the `LANGUAGE_KEYS` comment (docs, no test)

- Rewrite the comment to state the truth: the tuple is GigaAM's table,
  and the GUI rebuilds its language combo from the per-model
  `LANGUAGES` tables delivered by the `models` event.
- Commit.

## Deliberately untouched

- `GUI_MESSAGES["download_privacy"]` — user's explicit instruction to
  keep the "около 1,6 ГБ" wording.
- Per-model table shapes and the duplicated codes — user's explicit
  instruction: separate lists per model are correct.
- `gigaam_incompatible` — already in `core/messages.py`; it is the
  convention this plan follows.

## Verification

- Full suite green (currently 181 tests) after every cycle, with no
  edits to existing tests in cycle 1.
- Snapshot diff of the Whisper table before/after the move.
- Smoke: `python stt.py --help` shows the new description;
  `python stt.py --list-models --events` still lists both models with
  complete language tables.

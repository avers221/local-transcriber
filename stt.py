#!/usr/bin/env python3
"""Transcribe an audio/video file into <source>.stt/<source>.json and .md.

Recognition is dispatched through the model registry: each backend supplies
device resolution, loading, progress reporting and its own out-of-memory
test, so this module stays model-agnostic. Long recordings are segmented by
the backend's own VAD. The --events mode prints JSON Lines for the GUI
instead of human-readable text.
"""

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
import traceback
from contextlib import redirect_stdout
from fractions import Fraction
from pathlib import Path

from core.reporting import Reporter, format_duration
from core.errors import (
    AppError, AUDIO_READ_FAILED, ERROR_MESSAGES, GPU_OUT_OF_MEMORY,
    INPUT_NOT_FOUND, INPUT_REQUIRED, INSUFFICIENT_MEMORY,
    INVALID_INPUT_TYPE, MEDIA_TOOLS_MISSING,
    MODEL_UNAVAILABLE, NO_AUDIO_STREAM, NO_SPEECH, OUTPUT_PERMISSION_DENIED,
    UNEXPECTED_ERROR, WARNING_MESSAGES,
)
from core.memory import available_bytes
from models.model_download import MODEL_ID, MODEL_REVISION, prepare_model
from models.gigaam_progress import transcribe_with_progress
from models.registry import (DEFAULT_MODEL, available_models, get_model,
                             known_models)
from core.export import (build_json, build_markdown, fmt_ts, output_paths_for,
                         sanitize_name, save_outputs, segments_to_dicts)
from core.messages import CLI_MESSAGES


def probe_duration(path: Path) -> float:
    """Audio track duration in seconds, via ffprobe.

    Some containers (notably Matroska/WebM) omit per-stream duration. In that
    case inspect packet timestamps from the selected audio stream rather than
    using the container duration, which may describe a longer video stream.
    """
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "a:0",
        "-show_entries", "stream=duration,duration_ts,time_base",
        "-of", "json",
        str(path),
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, check=True,
                             timeout=30).stdout
        probe = json.loads(out)
        streams = probe.get("streams", [])
        if not streams:
            raise AppError(NO_AUDIO_STREAM)

        stream = streams[0]
        duration = stream.get("duration")
        try:
            duration = float(duration)
        except (TypeError, ValueError):
            duration = None
        if duration is None or not math.isfinite(duration) or duration <= 0:
            duration_ts, time_base = stream.get("duration_ts"), stream.get("time_base")
            if duration_ts is not None and time_base:
                duration = float(int(duration_ts) * Fraction(time_base))
        if duration is None or not math.isfinite(duration) or duration <= 0:
            duration = _probe_audio_packet_duration(path)
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("Invalid audio duration")
        return duration
    except AppError:
        raise
    except FileNotFoundError as exc:
        raise AppError(MEDIA_TOOLS_MISSING) from exc
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as exc:
        raise AppError(AUDIO_READ_FAILED) from exc


def _probe_audio_packet_duration(path: Path) -> float:
    """Derive audio duration from packet timestamps, without decoding media."""
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "a:0",
        "-show_packets",
        "-show_entries", "packet=pts_time,duration_time",
        "-of", "csv=p=0",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True,
                            timeout=120)
    first_timestamp = None
    last_end = None
    for line in result.stdout.splitlines():
        fields = line.split(",")
        if len(fields) < 2:
            continue
        try:
            timestamp, packet_duration = map(float, fields[:2])
        except ValueError:
            continue
        if not math.isfinite(timestamp) or not math.isfinite(packet_duration):
            continue
        first_timestamp = (timestamp if first_timestamp is None
                           else min(first_timestamp, timestamp))
        packet_end = timestamp + max(0.0, packet_duration)
        last_end = packet_end if last_end is None else max(last_end, packet_end)
    if first_timestamp is None or last_end is None or last_end <= first_timestamp:
        raise ValueError("Audio packet duration is unavailable")
    return last_end - first_timestamp


# recognition

def load_model(factory, report: Reporter, **kwargs):
    """Download assets separately; model construction must stay offline."""
    prepare_model(report)
    report.emit("stage", CLI_MESSAGES["load_model_stage"],
                stage="model_loading")
    return factory.from_pretrained(MODEL_ID, revision=MODEL_REVISION,
                                   code_revision=MODEL_REVISION,
                                   local_files_only=True, **kwargs).eval()


def _is_gpu_out_of_memory(exc, device: str, spec) -> bool:
    """Backend OOM on the GPU only; CPU exhaustion keeps its own error."""
    return device == "cuda" and spec.is_out_of_memory(exc)


def require_memory(spec, duration: float) -> None:
    """Refuse a run that cannot fit into RAM instead of freezing the machine.

    Each backend estimates its own peak from measured numbers. When the
    platform has no free-memory probe (or the spec supplies no estimate),
    the check is skipped rather than blocking a run that might work.
    """
    available = available_bytes()
    estimate = getattr(spec, "required_memory_bytes", None)
    if available is None or estimate is None:
        return
    required = estimate(duration)
    if required > available:
        raise AppError(INSUFFICIENT_MEMORY,
                       required=f"{required / 1024 ** 3:.1f}",
                       available=f"{available / 1024 ** 3:.1f}")


def transcribe(path: Path, language: str, device: str, fp16: bool,
                words: bool, duration: float, report: Reporter,
                spec=None) -> tuple:
    """Runs the selected model; returns (e2e segments, raw segments, device).

    Everything backend-specific goes through ``spec``: device resolution,
    loading, the progress-reporting transcriber and the OOM test. GigaAM
    delegates back to this module so the existing ``patch("stt.*")`` seams
    keep working.
    """
    if spec is None:
        spec = get_model(DEFAULT_MODEL)

    device = spec.resolve_device(device)
    report.emit("device", CLI_MESSAGES["device"].format(device=device), device=device)
    if device == "cpu" and fp16:
        fp16 = False

    t0 = time.monotonic()
    try:
        model = spec.load(report, device=device, fp16=fp16)
    except Exception as exc:
        if _is_gpu_out_of_memory(exc, device, spec):
            raise AppError(GPU_OUT_OF_MEMORY) from exc
        raise
    report.emit("log", CLI_MESSAGES["model_loaded"].format(
        duration=format_duration(time.monotonic() - t0)))

    report.emit("stage", CLI_MESSAGES["recognizing_stage"],
                stage="recognizing")
    t0 = time.monotonic()
    try:
        result = spec.transcribe_with_progress(model, path, language, words, report)
    except FileNotFoundError as exc:
        if shutil.which("ffmpeg") is None:
            raise AppError(MEDIA_TOOLS_MISSING) from exc
        raise AppError(AUDIO_READ_FAILED) from exc
    except Exception as exc:
        if _is_gpu_out_of_memory(exc, device, spec):
            raise AppError(GPU_OUT_OF_MEMORY) from exc
        raise
    elapsed = time.monotonic() - t0

    # A two-head model returns a dict {"e2e": ..., "raw": ...}
    if isinstance(result, dict):
        e2e = result["e2e"].segments
        raw = result["raw"].segments if "raw" in result else []
    else:  # single head
        e2e, raw = result.segments, []

    if elapsed:
        speed = duration / elapsed if duration else 0
        report.emit("log", CLI_MESSAGES["transcription_done"].format(
            duration=format_duration(elapsed), speed=speed))
    return e2e, raw, device


def require_available_model(name: str):
    """--model must name a registered backend whose assets are already local.

    Returns the backend for immediate use. The error code is deliberately
    generic: the CLI reports an unusable model, not a diagnosis of one
    particular backend.
    """
    backend = get_model(name)
    if backend is None or not backend.is_available():
        raise AppError(MODEL_UNAVAILABLE, name=name)
    return backend


def fetch_model(name: str, report: Reporter) -> None:
    """Download the pinned assets of one registered model (explicit opt-in).

    This is the only entry point that may fetch model files: nothing is ever
    downloaded implicitly, and the GUI never calls it.
    """
    backend = get_model(name)
    if backend is None:
        raise AppError(MODEL_UNAVAILABLE, name=name)
    prepare_model(report, files=backend.MODEL_FILES, repo_id=backend.MODEL_ID,
                  revision=backend.MODEL_REVISION)


def list_models(report: Reporter) -> None:
    """Describe the usable models so the GUI can build its selector.

    Only models whose assets are present locally are listed; the GUI must
    never learn about a model it cannot run.
    """
    entries = [
        {"name": backend.NAME,
         "languages": [list(pair) for pair in backend.LANGUAGES]}
        for backend in available_models()
    ]
    report.emit("models", CLI_MESSAGES["models_listed"].format(
        names=", ".join(entry["name"] for entry in entries)), models=entries)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=CLI_MESSAGES["description"])
    ap.add_argument("input", type=Path, nargs="?",
                    help=CLI_MESSAGES["input_help"])
    ap.add_argument("--language", default="ru",
                    help=CLI_MESSAGES["language_help"])
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    choices=[model.NAME for model in known_models()],
                    help=CLI_MESSAGES["model_help"])
    ap.add_argument("--fetch-model", dest="fetch_model",
                    choices=[model.NAME for model in known_models()],
                    help=CLI_MESSAGES["fetch_model_help"])
    ap.add_argument("--list-models", dest="list_models", action="store_true",
                    help=CLI_MESSAGES["list_models_help"])
    ap.add_argument("--device", default="auto",
                    choices=["auto", "cpu", "cuda"],
                    help=CLI_MESSAGES["device_help"])
    ap.add_argument("--words", action="store_true",
                    help=CLI_MESSAGES["words_help"])
    ap.add_argument("--group-sec", type=int, default=120,
                    help=CLI_MESSAGES["group_sec_help"])
    ap.add_argument("--no-raw", action="store_true",
                     help=CLI_MESSAGES["no_raw_help"])
    ap.add_argument("--events", action="store_true",
                    help=CLI_MESSAGES["events_help"])
    return ap


def main() -> None:
    ap = build_parser()
    args = ap.parse_args()
    if args.group_sec <= 0:
        ap.error(CLI_MESSAGES["invalid_group_sec"])
    report = Reporter(args.events)
    # Third-party prints must never corrupt the machine-readable stream.
    try:
        with redirect_stdout(sys.stderr if args.events else sys.stdout):
            # Callers that build args by hand may omit optional flags.
            fetch = getattr(args, "fetch_model", None)
            if fetch:
                fetch_model(fetch, report)
                return
            if getattr(args, "list_models", False):
                list_models(report)
                return
            backend = require_available_model(
                getattr(args, "model", DEFAULT_MODEL))
            run(args, report, spec=backend)
    except (Exception, SystemExit) as exc:
        code = exc.code if isinstance(exc, AppError) else UNEXPECTED_ERROR
        if isinstance(exc, AppError):
            message = str(exc)
        elif isinstance(exc, SystemExit):
            message = str(exc) or ERROR_MESSAGES[UNEXPECTED_ERROR]
        else:
            message = ERROR_MESSAGES[UNEXPECTED_ERROR]
        report.emit("error", message, code=code)
        if isinstance(exc, Exception):
            traceback.print_exc(file=sys.stderr)
        raise SystemExit(1)


def run(args, report: Reporter, spec=None) -> None:
    if args.input is None:
        # Service flags such as --fetch-model return before reaching this.
        raise AppError(INPUT_REQUIRED)
    if spec is None:
        # Direct callers (and hand-built args) resolve without an asset check.
        name = getattr(args, "model", DEFAULT_MODEL)
        spec = get_model(name)
        if spec is None:
            raise AppError(MODEL_UNAVAILABLE, name=name)
    started_at = time.monotonic()
    report.emit("stage", CLI_MESSAGES["preparing"], stage="preparing")

    src = args.input.resolve()
    if not src.is_file():
        raise AppError(INPUT_NOT_FOUND, path=str(src))
    if src.suffix.lower() in (".json", ".md"):
        raise AppError(INVALID_INPUT_TYPE)

    duration = probe_duration(src)
    report.emit("source", CLI_MESSAGES["source"].format(
                    name=src.name, duration=fmt_ts(duration)),
                duration_sec=duration)
    require_memory(spec, duration)
    report.emit("stage", CLI_MESSAGES["initializing"], stage="initializing")

    e2e, raw, device = transcribe(src, args.language, args.device,
                                  fp16=True, words=args.words, duration=duration,
                                  report=report, spec=spec)

    segments = segments_to_dicts(e2e, raw, include_words=args.words,
                                 include_raw=not args.no_raw)

    if not segments:
        report.emit("warning", WARNING_MESSAGES[NO_SPEECH], code=NO_SPEECH)

    report.emit("stage", CLI_MESSAGES["saving"], stage="saving")

    json_path, md_path = output_paths_for(src)
    json_content = json.dumps(
        build_json(src, duration, spec.MODEL_ID, args.language, device,
                   segments, model_revision=spec.MODEL_REVISION,
                   segmentation=spec.SEGMENTATION),
        ensure_ascii=False, indent=2)
    markdown_content = build_markdown(src, duration, spec.MODEL_ID, segments,
                                     args.group_sec)
    try:
        save_outputs(json_path, md_path, json_content, markdown_content)
    except PermissionError as exc:
        raise AppError(OUTPUT_PERMISSION_DENIED) from exc

    elapsed = time.monotonic() - started_at
    report.emit("log", CLI_MESSAGES["total_time"].format(
        duration=format_duration(elapsed)))
    report.emit("completed", CLI_MESSAGES["completed"].format(
                    json_path=json_path, md_path=md_path),
                json_path=str(json_path), md_path=str(md_path), elapsed_sec=elapsed)


if __name__ == "__main__":
    main()

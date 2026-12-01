#!/usr/bin/env python3
"""
stt.py — transcribe audio/video files with GigaAM-Multilingual-v2.

Minimal stage-1 implementation of the Speech-to-Text project:
  input:  any audio/video file that ffmpeg can decode
  output:  a result directory named after the source file, containing
           <name.ext>.json (primary) and <name.ext>.md (human-readable)

Long recordings are handled by the model's built-in transcribe_longform:
VAD segmentation into <=30 s chunks is done by the model itself,
no pyannote and no Hugging Face token are required.

Examples:
  python stt.py lecture.mp4
  python stt.py audio.wav --language ru
  python stt.py video.mkv --device cuda --words

The GUI consumes versioned JSON Lines from --events, not CLI text.
"""

import argparse
import importlib
import json
import subprocess
import sys
import time
import traceback
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

from reporting import Reporter, format_duration
from model_download import MODEL_ID, MODEL_REVISION, prepare_model

SCHEMA_VERSION = "1.0"


# ------------------------------------------------------------------ helpers --

def fmt_ts(seconds: float) -> str:
    """Seconds -> "HH:MM:SS" string."""
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def probe_duration(path: Path) -> float:
    """Audio track duration in seconds, via ffprobe."""
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "a:0",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, check=True,
                             timeout=30).stdout
        return float(out.strip().splitlines()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        raise SystemExit(
            f"Ошибка: не удалось прочитать аудио в '{path}'. "
            "Проверьте, что файл существует, содержит аудиодорожку "
            "и что ffmpeg/ffprobe установлены."
        )


def output_dir_for(src: Path) -> Path:
    """Result directory: sibling of the source file, named as the full
    source file name plus a '.stt' suffix: lecture.mp4.stt/...
    The suffix exists because a directory cannot share the exact name of
    the source file 'lecture.mp4' — that would be one and the same path."""
    return src.parent / f"{sanitize_name(src.name)}.stt"


def output_paths_for(src: Path) -> tuple:
    """JSON and Markdown paths inside the result directory.
    File names keep the source's extension: lecture.mp4.json, lecture.mp4.md"""
    out_dir = output_dir_for(src)
    base = sanitize_name(src.name)
    return out_dir / f"{base}.json", out_dir / f"{base}.md"


# Windows reserved device names (cannot be used as file/directory names)
_WIN_RESERVED = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def sanitize_name(name: str) -> str:
    """The source file name is already valid on the filesystem it came from,
    so it is normally returned as-is. Only edge cases are handled:
    Windows reserved names (CON, NUL, COM1... — problematic even with an
    extension), a trailing dot or space, and excessive length."""
    stem = name.rstrip(". ")
    if not stem:
        return "_unnamed_"
    base = stem.split(".")[0].upper()
    if base in _WIN_RESERVED:
        stem = f"_{stem}"
    if len(stem.encode("utf-8")) > 180:  # headroom below the 255-byte path limit
        stem = f"{stem[:170]}~{abs(hash(stem)) % 100000}"
    return stem


# ------------------------------------------------------------------ export --

def build_json(source: Path, duration: float, model_id: str, language: str,
               device: str, segments: list) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": {
            "name": source.name,
            "duration_sec": round(duration, 3),
        },
        "processing": {
            "model": model_id,
            "language": language,
            "device": device,
            "segmentation": "vad (built into the model's transcribe_longform)",
        },
        "segments": segments,
    }


def build_markdown(source: Path, duration: float, model_id: str,
                   segments: list, group_sec: int) -> str:
    """Human-readable Markdown: paragraphs of roughly group_sec seconds,
    each starting with a timestamp label."""
    lines = [
        f"# Транскрипция: {source.name}",
        "",
        f"- Длительность: {fmt_ts(duration)}",
        f"- Модель: {model_id}",
        "",
        "---",
        "",
    ]
    para: list = []
    para_start = None
    for seg in segments:
        if not seg["text"].strip():
            continue
        if para_start is None:
            para_start = seg["start"]
        para.append(seg["text"].strip())
        if seg["end"] - para_start >= group_sec:
            lines.append(f"**[{fmt_ts(para_start)}]** {' '.join(para)}")
            lines.append("")
            para, para_start = [], None
    if para:
        lines.append(f"**[{fmt_ts(para_start)}]** {' '.join(para)}")
        lines.append("")
    return "\n".join(lines)


# ------------------------------------------------------------ recognition ----

def load_model(factory, report: Reporter, **kwargs):
    """Download assets separately; model construction must stay offline."""
    prepare_model(report)
    report.emit("stage", "Файлы модели готовы. Загрузка модели в память…",
                stage="model_loading")
    return factory.from_pretrained(MODEL_ID, revision=MODEL_REVISION,
                                   code_revision=MODEL_REVISION,
                                   local_files_only=True, **kwargs).eval()


def transcribe_with_progress(model, path: Path, language: str,
                             words: bool, report: Reporter):
    """Instrument the pinned longform implementation with per-batch events."""
    target = getattr(model, "model", model)
    module = importlib.import_module(type(target).__module__)
    original_segmenter = module._segment_audio_file
    progress = {"total_segments": None, "total_audio_sec": None,
                "processed_segments": 0, "processed_audio_sec": 0.0,
                "batches": 0, "inference_started_at": None}

    def segment_and_report(*args, **kwargs):
        segments, boundaries = original_segmenter(*args, **kwargs)
        total_audio_sec = sum(float(segment.numel()) / 16000 for segment in segments)
        progress["total_segments"] = len(segments)
        progress["total_audio_sec"] = total_audio_sec
        progress["inference_started_at"] = time.monotonic()
        report.emit("inference_total",
                    f"VAD завершён: найдено речевых фрагментов — {len(segments)}.",
                    total_segments=len(segments), total_audio_sec=total_audio_sec)
        return segments, boundaries

    def after_batch(encoded, _encoded_lengths, wav_lens, *_args, **_kwargs):
        if progress["total_segments"] is None:
            return
        try:
            batch_segments = int(encoded.shape[0])
            batch_audio_sec = float(wav_lens.sum().item()) / 16000
        except (AttributeError, IndexError, TypeError, ValueError):
            return
        progress["processed_segments"] += batch_segments
        progress["processed_audio_sec"] += batch_audio_sec
        progress["batches"] += 1
        report.emit(
            "inference_progress", "Обработан пакет речевых фрагментов.",
            processed_segments=progress["processed_segments"],
            total_segments=progress["total_segments"],
            processed_audio_sec=progress["processed_audio_sec"],
            total_audio_sec=progress["total_audio_sec"],
            batches=progress["batches"],
            inference_elapsed_sec=(time.monotonic() - progress["inference_started_at"]
                                   if progress["inference_started_at"] is not None else 0),
        )

    module._segment_audio_file = segment_and_report
    original_decode = target._decode

    def decode_and_report(encoded, encoded_lengths, wav_lens, *args, **kwargs):
        result = original_decode(encoded, encoded_lengths, wav_lens, *args, **kwargs)
        after_batch(encoded, encoded_lengths, wav_lens)
        return result

    target._decode = decode_and_report
    try:
        return model.transcribe_longform(str(path), language=language,
                                         word_timestamps=words)
    finally:
        target._decode = original_decode
        module._segment_audio_file = original_segmenter


def transcribe(path: Path, language: str, device: str, fp16: bool,
                words: bool, duration: float, report: Reporter) -> tuple:
    """Runs the model; returns (e2e segments, raw segments, device)."""
    import torch
    from transformers import AutoModel

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    report.emit("device", f"Устройство: {device}", device=device)
    if device == "cpu" and fp16:
        fp16 = False

    t0 = time.monotonic()
    model = load_model(
        AutoModel, report,
        trust_remote_code=True,
        device=device,
        fp16_encoder=fp16,
    )
    report.emit("log", f"Модель загружена за {format_duration(time.monotonic() - t0)}")

    report.emit("stage", "Распознавание (VAD и разбиение выполняются моделью)...",
                stage="recognizing")
    t0 = time.monotonic()
    result = transcribe_with_progress(model, path, language, words, report)
    elapsed = time.monotonic() - t0

    # A two-head model returns a dict {"e2e": ..., "raw": ...}
    if isinstance(result, dict):
        e2e = result["e2e"].segments
        raw = result["raw"].segments if "raw" in result else []
    else:  # single head
        e2e, raw = result.segments, []

    if elapsed:
        speed = duration / elapsed if duration else 0
        report.emit("log", f"Распознавание выполнено за {format_duration(elapsed)} "
                    f"({speed:.1f}x реального времени)")
    return e2e, raw, device


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Транскрибация аудио/видео через GigaAM-Multilingual-v2")
    ap.add_argument("input", type=Path, help="аудио- или видеофайл")
    ap.add_argument("--language", default="ru",
                    help="язык записи: ru, en, ... или auto (по умолчанию ru; "
                         "для лекций лучше указывать язык явно)")
    ap.add_argument("--device", default="auto",
                    choices=["auto", "cpu", "cuda"],
                    help="устройство вычислений (по умолчанию auto)")
    ap.add_argument("--words", action="store_true",
                    help="добавить пословные временные метки в JSON")
    ap.add_argument("--group-sec", type=int, default=120,
                    help="длительность абзаца в Markdown, секунд (по умолчанию 120)")
    ap.add_argument("--no-raw", action="store_true",
                     help="не сохранять необработанный текст (raw) в JSON")
    ap.add_argument("--events", action="store_true",
                    help="события JSON Lines в stdout; диагностика в stderr")
    args = ap.parse_args()
    report = Reporter(args.events)
    # Third-party prints must never corrupt the machine-readable stream.
    try:
        with redirect_stdout(sys.stderr if args.events else sys.stdout):
            run(args, report)
    except (Exception, SystemExit) as exc:
        report.emit("error", str(exc) or type(exc).__name__)
        if isinstance(exc, Exception):
            traceback.print_exc(file=sys.stderr)
        raise SystemExit(1)


def run(args, report: Reporter) -> None:
    started_at = time.monotonic()
    report.emit("stage", "Подготовка: проверка аудиофайла…", stage="preparing")

    src = args.input.resolve()
    if not src.is_file():
        raise SystemExit(f"Ошибка: файл '{src}' не найден.")
    if src.suffix.lower() in (".json", ".md"):
        raise SystemExit("Ошибка: на вход нужен аудио- или видеофайл, не JSON/MD.")

    duration = probe_duration(src)
    report.emit("source", f"Файл: {src.name}, длительность {fmt_ts(duration)}",
                duration_sec=duration)
    report.emit("stage", "Подготовка библиотек распознавания…", stage="initializing")

    e2e, raw, device = transcribe(src, args.language, args.device,
                                  fp16=True, words=args.words, duration=duration,
                                  report=report)

    segments = []
    for i, seg in enumerate(e2e):
        item = {
            "start": round(float(seg.start), 3),
            "end": round(float(seg.end), 3),
            "text": seg.text,
        }
        if args.words and seg.words:
            item["words"] = [
                {"start": round(float(w.start), 3),
                 "end": round(float(w.end), 3),
                 "text": w.text}
                for w in seg.words
            ]
        if not args.no_raw and i < len(raw):
            item["raw_text"] = raw[i].text
        segments.append(item)

    if not segments:
        report.emit("warning", "Предупреждение: речь в записи не найдена (или весь файл — тишина).")

    report.emit("stage", "Сохранение результатов…", stage="saving")

    json_path, md_path = output_paths_for(src)
    out_dir = json_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(build_json(src, duration, MODEL_ID, args.language,
                             device, segments), f, ensure_ascii=False, indent=2)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(build_markdown(src, duration, MODEL_ID, segments,
                               args.group_sec))

    elapsed = time.monotonic() - started_at
    report.emit("log", f"Общее время выполнения: {format_duration(elapsed)}")
    report.emit("completed", f"Результат: {json_path} и {md_path}",
                json_path=str(json_path), md_path=str(md_path), elapsed_sec=elapsed)


if __name__ == "__main__":
    main()

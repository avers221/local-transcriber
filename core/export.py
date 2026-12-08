"""Build and safely write JSON and Markdown transcription outputs."""

import json
import os
import tempfile
import zlib
from datetime import datetime, timezone
from pathlib import Path

from models.gigaam import MODEL_REVISION, SEGMENTATION as DEFAULT_SEGMENTATION

SCHEMA_VERSION = "1.0"

# Windows reserved device names (cannot be used as file/directory names).
_WIN_RESERVED = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def fmt_ts(seconds: float) -> str:
    """Format seconds as an HH:MM:SS timestamp."""
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def sanitize_name(name: str) -> str:
    """Keep source names portable to Windows and within a safe length."""
    stem = name.rstrip(". ")
    if not stem:
        return "_unnamed_"
    base = stem.split(".")[0].upper()
    if base in _WIN_RESERVED:
        stem = f"_{stem}"
    data = stem.encode("utf-8")
    if len(data) > 180:
        digest = f"{zlib.crc32(data):08x}"
        stem = data[:170].decode("utf-8", "ignore") + f"~{digest}"
    return stem


def output_dir_for(source: Path) -> Path:
    """Return the sibling result directory for a source file."""
    return source.parent / f"{sanitize_name(source.name)}.stt"


def output_paths_for(source: Path) -> tuple[Path, Path]:
    """Return JSON and Markdown paths while retaining the source extension."""
    output_dir = output_dir_for(source)
    base = sanitize_name(source.name)
    return output_dir / f"{base}.json", output_dir / f"{base}.md"


def segments_to_dicts(e2e_segments, raw_segments, include_words: bool,
                      include_raw: bool) -> list[dict]:
    """Convert model segment objects to the stable JSON segment structure."""
    segments = []
    for index, segment in enumerate(e2e_segments):
        item = {
            "start": round(float(segment.start), 3),
            "end": round(float(segment.end), 3),
            # faster-whisper pads segments with a leading space; the JSON is
            # read by a later stage, so both text fields arrive trimmed.
            "text": segment.text.strip(),
        }
        words = getattr(segment, "words", None)
        if include_words and words:
            item["words"] = [
                {"start": round(float(word.start), 3),
                 "end": round(float(word.end), 3),
                 # GigaAM words carry ``text``, faster-whisper ones ``word``.
                 "text": getattr(word, "text", None) or word.word}
                for word in words
            ]
        if include_raw and index < len(raw_segments):
            item["raw_text"] = raw_segments[index].text.strip()
        segments.append(item)
    return segments


def build_json(source: Path, duration: float, model_id: str, language: str,
               device: str, segments: list, model_revision: str = MODEL_REVISION,
               segmentation: str = DEFAULT_SEGMENTATION) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": {"name": source.name, "duration_sec": round(duration, 3)},
        "processing": {
            "model": model_id,
            "model_revision": model_revision,
            "language": language,
            "device": device,
            "segmentation": segmentation,
        },
        "segments": segments,
    }


def build_markdown(source: Path, duration: float, model_id: str,
                   segments: list, group_sec: int) -> str:
    """Build readable Markdown, grouping segments into approximate paragraphs."""
    if group_sec <= 0:
        raise ValueError("group_sec must be a positive integer")
    lines = [
        f"# Транскрипция: {source.name}",
        "",
        f"- Длительность: {fmt_ts(duration)}",
        f"- Модель: {model_id}",
        "",
        "---",
        "",
    ]
    paragraph = []
    paragraph_start = None
    for segment in segments:
        if not segment["text"].strip():
            continue
        if paragraph_start is None:
            paragraph_start = segment["start"]
        paragraph.append(segment["text"].strip())
        if segment["end"] - paragraph_start >= group_sec:
            lines.append(f"**[{fmt_ts(paragraph_start)}]** {' '.join(paragraph)}")
            lines.append("")
            paragraph, paragraph_start = [], None
    if paragraph:
        lines.append(f"**[{fmt_ts(paragraph_start)}]** {' '.join(paragraph)}")
        lines.append("")
    return "\n".join(lines)


def _write_temp_file(destination: Path, content: str) -> Path:
    """Write UTF-8 content beside its destination and return the temp path."""
    fd, name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp",
                                dir=destination.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return temporary


def save_outputs(json_path: Path, markdown_path: Path,
                 json_content: str, markdown_content: str) -> None:
    """Stage both files before replacing existing results.

    Existing outputs are silently replaced, matching the CLI's established
    behavior. Each replacement is atomic on filesystems that support
    ``os.replace``; replacing the pair is not a cross-file transaction.
    """
    json_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_paths = []
    try:
        temporary_paths.append(_write_temp_file(json_path, json_content))
        temporary_paths.append(_write_temp_file(markdown_path, markdown_content))
        os.replace(temporary_paths[0], json_path)
        temporary_paths.pop(0)
        os.replace(temporary_paths[0], markdown_path)
        temporary_paths.pop(0)
    finally:
        for temporary in temporary_paths:
            temporary.unlink(missing_ok=True)

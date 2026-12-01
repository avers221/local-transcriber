"""Progress instrumentation for the pinned GigaAM long-form implementation.

This adapter intentionally depends on model internals. Keep that dependency
isolated here and covered by tests when the pinned model revision changes.
"""

import importlib
import time


def transcribe_with_progress(model, path, language, words, report):
    """Run ``transcribe_longform`` and report completed inference batches."""
    target = getattr(model, "model", model)
    module = importlib.import_module(type(target).__module__)
    try:
        original_segmenter = module._segment_audio_file
        original_decode = target._decode
    except AttributeError as exc:
        raise RuntimeError(
            "Установленная версия GigaAM несовместима с адаптером прогресса. "
            "Проверьте закреплённую ревизию модели и зависимости."
        ) from exc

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

    def after_batch(encoded, _encoded_lengths, wav_lens):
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

    def decode_and_report(encoded, encoded_lengths, wav_lens, *args, **kwargs):
        result = original_decode(encoded, encoded_lengths, wav_lens, *args, **kwargs)
        after_batch(encoded, encoded_lengths, wav_lens)
        return result

    decode_hook_installed = False
    try:
        module._segment_audio_file = segment_and_report
        target._decode = decode_and_report
        decode_hook_installed = True
        return model.transcribe_longform(str(path), language=language,
                                         word_timestamps=words)
    finally:
        try:
            module._segment_audio_file = original_segmenter
        finally:
            if decode_hook_installed:
                target._decode = original_decode

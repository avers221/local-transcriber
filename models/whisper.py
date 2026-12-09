"""Whisper backend: pinned spec, offline probe, loading and progress.

The weights are a third-party conversion of ``openai/whisper-large-v3-turbo``
(MIT); the pinned revision keeps every run reproducible. Dispatch from
``stt.transcribe`` is added here by a later step.
"""

import time
from pathlib import Path

from core.errors import AppError, GPU_OUT_OF_MEMORY
from core.messages import CLI_MESSAGES, GUI_MESSAGES, PROGRESS_MESSAGES

SAMPLE_RATE = 16000

NAME = "whisper"
MODEL_ID = "dropbox-dash/faster-whisper-large-v3-turbo"
MODEL_REVISION = "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf"
# Exactly the five files faster-whisper loads at inference time.
MODEL_FILES = (
    "config.json", "model.bin", "preprocessor_config.json",
    "tokenizer.json", "vocabulary.json",
)
# Recorded in the JSON so a later reader knows how segments were produced.
SEGMENTATION = "vad (silero v6 bundled with faster-whisper, vad_filter=True)"

# "auto" first: for a table this long the top entry is the reachable default.
LANGUAGES = (
    ("auto", GUI_MESSAGES["language_auto"]),
    ("af", "Африкаанс"),
    ("am", "Амхарский"),
    ("ar", "Арабский"),
    ("as", "Ассамский"),
    ("az", "Азербайджанский"),
    ("ba", "Башкирский"),
    ("be", "Белорусский"),
    ("bg", "Болгарский"),
    ("bn", "Бенгальский"),
    ("bo", "Тибетский"),
    ("br", "Бретонский"),
    ("bs", "Боснийский"),
    ("ca", "Каталанский"),
    ("cs", "Чешский"),
    ("cy", "Валлийский"),
    ("da", "Датский"),
    ("de", "Немецкий"),
    ("el", "Греческий"),
    ("en", "Английский"),
    ("es", "Испанский"),
    ("et", "Эстонский"),
    ("eu", "Баскский"),
    ("fa", "Персидский"),
    ("fi", "Финский"),
    ("fo", "Фарерский"),
    ("fr", "Французский"),
    ("gl", "Галисийский"),
    ("gu", "Гуджарати"),
    ("ha", "Хауса"),
    ("haw", "Гавайский"),
    ("he", "Иврит"),
    ("hi", "Хинди"),
    ("hr", "Хорватский"),
    ("ht", "Гаитянский креольский"),
    ("hu", "Венгерский"),
    ("hy", "Армянский"),
    ("id", "Индонезийский"),
    ("is", "Исландский"),
    ("it", "Итальянский"),
    ("ja", "Японский"),
    ("jw", "Яванский"),
    ("ka", "Грузинский"),
    ("kk", "Казахский"),
    ("km", "Кхмерский"),
    ("kn", "Каннада"),
    ("ko", "Корейский"),
    ("la", "Латинский"),
    ("lb", "Люксембургский"),
    ("ln", "Лингала"),
    ("lo", "Лаосский"),
    ("lt", "Литовский"),
    ("lv", "Латышский"),
    ("mg", "Малагасийский"),
    ("mi", "Маори"),
    ("mk", "Македонский"),
    ("ml", "Малаялам"),
    ("mn", "Монгольский"),
    ("mr", "Маратхи"),
    ("ms", "Малайский"),
    ("mt", "Мальтийский"),
    ("my", "Бирманский"),
    ("ne", "Непальский"),
    ("nl", "Нидерландский"),
    ("nn", "Нюнорск"),
    ("no", "Норвежский"),
    ("oc", "Окситанский"),
    ("pa", "Панджаби"),
    ("pl", "Польский"),
    ("ps", "Пушту"),
    ("pt", "Португальский"),
    ("ro", "Румынский"),
    ("ru", "Русский"),
    ("sa", "Санскрит"),
    ("sd", "Синдхи"),
    ("si", "Сингальский"),
    ("sk", "Словацкий"),
    ("sl", "Словенский"),
    ("sn", "Шона"),
    ("so", "Сомалийский"),
    ("sq", "Албанский"),
    ("sr", "Сербский"),
    ("su", "Сунданский"),
    ("sv", "Шведский"),
    ("sw", "Суахили"),
    ("ta", "Тамильский"),
    ("te", "Телугу"),
    ("tg", "Таджикский"),
    ("th", "Тайский"),
    ("tk", "Туркменский"),
    ("tl", "Тагальский"),
    ("tr", "Турецкий"),
    ("tt", "Татарский"),
    ("uk", "Украинский"),
    ("ur", "Урду"),
    ("uz", "Узбекский"),
    ("vi", "Вьетнамский"),
    ("yi", "Идиш"),
    ("yo", "Йоруба"),
    ("zh", "Китайский"),
    ("yue", "Кантонский"),
)


def _cached(name: str) -> str:
    """Locate one pinned file in the local cache; never opens a connection."""
    from huggingface_hub import hf_hub_download

    return hf_hub_download(filename=name, repo_id=MODEL_ID,
                           revision=MODEL_REVISION, local_files_only=True)


def is_available() -> bool:
    """True when every pinned file already sits in the local HF cache.

    The probe is offline by construction: ``local_files_only=True`` means the
    Hub client never opens a connection, so a missing model simply stays
    unlisted instead of triggering a download.
    """
    from huggingface_hub.errors import LocalEntryNotFoundError

    for name in MODEL_FILES:
        try:
            _cached(name)
        except LocalEntryNotFoundError:
            return False
    return True


def snapshot_dir() -> Path:
    """The local snapshot directory that ``prepare_model`` populated.

    Resolving it through the Hub client with ``local_files_only=True`` means
    the path comes from the cache layout without ever touching the network.
    """
    return Path(_cached(MODEL_FILES[0])).parent


def resolve_device(device: str) -> str:
    """Turn ``auto`` into the hardware actually present.

    The CLI reports the concrete device, so the mapping has to happen before
    the model is built rather than inside CTranslate2.
    """
    if device != "auto":
        return device
    import ctranslate2
    return "cuda" if ctranslate2.get_cuda_device_count() else "cpu"


def compute_type_for(device: str) -> str:
    """int8 keeps CPU runs fast; float16 is what CUDA is fast at."""
    return "float16" if device == "cuda" else "int8"


def load(report, *, device: str, fp16: bool):
    """Build the model from the local snapshot, never from the network.

    ``fp16`` is GigaAM's switch; Whisper derives its compute type from the
    device instead, so the flag only exists to keep the backend interface
    uniform.
    """
    from faster_whisper import WhisperModel

    report.emit("stage", CLI_MESSAGES["load_model_stage"],
                stage="model_loading")
    device = resolve_device(device)
    try:
        return WhisperModel(str(snapshot_dir()), device=device,
                            compute_type=compute_type_for(device),
                            local_files_only=True)
    except (MemoryError, RuntimeError) as exc:
        # CTranslate2 has no OOM exception of its own: allocation failures
        # surface as MemoryError, CUDA ones as RuntimeError with the driver
        # message. Anything else keeps its own error.
        if device != "cuda" or not is_out_of_memory(exc):
            raise
        raise AppError(GPU_OUT_OF_MEMORY) from exc


def is_out_of_memory(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError):
        return True
    return isinstance(exc, RuntimeError) and "memory" in str(exc).lower()


# Measured on the batched pipeline: ~1.8 GB RSS after the model loads plus
# a peak of ~0.22 MB per second of audio (5.76 GB at five hours).
MEMORY_BASE_BYTES = int(1.8 * 1024 ** 3)
MEMORY_BYTES_PER_SEC = int(0.22 * 1024 ** 2)


def required_memory_bytes(duration_sec: float) -> int:
    """Peak RAM the batched pipeline needs for a recording this long."""
    return MEMORY_BASE_BYTES + int(MEMORY_BYTES_PER_SEC * duration_sec)


class TranscriptionResult:
    """Single-head result: Whisper has no separate raw-text head."""

    def __init__(self, segments: list):
        self.segments = segments


def transcribe_with_progress(model, path, language, words, report):
    """Decode once, take VAD totals, then report progress per segment.

    Inference goes through faster-whisper's ``BatchedInferencePipeline``:
    VAD inside the library, chunks of at most 30 seconds, decoded in
    batches — the same shape as GigaAM's ``transcribe_longform``. A single
    ``model.transcribe`` call would build the log-Mel spectrum of the whole
    file in one pass (~42 MB per minute of audio), which OOM-kills long
    recordings. Totals and counters are speech chunks — the unit GigaAM
    reports too — so segments that share a chunk cannot push the progress
    past its total and freeze the remaining updates.
    """
    from faster_whisper.audio import decode_audio
    from faster_whisper.transcribe import BatchedInferencePipeline
    from faster_whisper.vad import get_speech_timestamps

    audio = decode_audio(str(path))
    chunks = get_speech_timestamps(audio)
    total_segments = len(chunks)
    total_audio_sec = (sum(chunk["end"] - chunk["start"] for chunk in chunks)
                       / SAMPLE_RATE)
    report.emit("inference_total",
                PROGRESS_MESSAGES["vad_complete"].format(count=total_segments),
                total_segments=total_segments, total_audio_sec=total_audio_sec)

    # "auto" is a label for humans, not a language code; faster-whisper's
    # tokenizer raises ValueError on it. None means "detect the language",
    # which the pipeline does once, on the first window.
    if language == "auto":
        language = None
    started_at = time.monotonic()
    pending, _info = BatchedInferencePipeline(model).transcribe(
        audio, language=language, vad_filter=True, word_timestamps=words)

    # Progress is counted in speech chunks, the way GigaAM counts its own VAD
    # segments. Whisper can emit more segments than there are chunks, and a
    # raw segment counter would hit the total early and freeze every update.
    chunk_ends = [chunk["end"] / SAMPLE_RATE for chunk in chunks]
    segments = []
    covered = 0
    processed_audio_sec = 0.0
    for segment in pending:
        segments.append(segment)
        processed_audio_sec += segment.end - segment.start
        while covered < total_segments and chunk_ends[covered] <= segment.end:
            covered += 1
        report.emit(
            "inference_progress", PROGRESS_MESSAGES["batch_complete"],
            processed_segments=covered,
            total_segments=total_segments,
            processed_audio_sec=processed_audio_sec,
            total_audio_sec=total_audio_sec,
            inference_elapsed_sec=time.monotonic() - started_at,
        )
    return TranscriptionResult(segments)

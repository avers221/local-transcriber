"""Stable diagnostic codes and user-facing messages."""

INPUT_NOT_FOUND = "input_not_found"
INPUT_REQUIRED = "input_required"
INVALID_INPUT_TYPE = "invalid_input_type"
MEDIA_TOOLS_MISSING = "media_tools_missing"
NO_AUDIO_STREAM = "no_audio_stream"
AUDIO_READ_FAILED = "audio_read_failed"
GPU_OUT_OF_MEMORY = "gpu_out_of_memory"
MODEL_DOWNLOAD_FAILED = "model_download_failed"
MODEL_UNAVAILABLE = "model_unavailable"
OUTPUT_PERMISSION_DENIED = "output_permission_denied"
UNEXPECTED_ERROR = "unexpected_error"
PROCESS_START_FAILED = "process_start_failed"
PROCESS_FAILED = "process_failed"
PROCESS_KILLED = "process_killed"
INSUFFICIENT_MEMORY = "insufficient_memory"

NO_SPEECH = "no_speech"

ERROR_MESSAGES = {
    INPUT_NOT_FOUND: "Файл «{path}» не найден.",
    INPUT_REQUIRED: "Не указан входной файл: укажите аудио- или видеофайл.",
    INVALID_INPUT_TYPE: "На вход нужен аудио- или видеофайл, не JSON/MD.",
    MEDIA_TOOLS_MISSING: "Не найдены ffmpeg или ffprobe.",
    NO_AUDIO_STREAM: "В выбранном файле не найдена аудиодорожка.",
    AUDIO_READ_FAILED: "Не удалось прочитать аудио в выбранном файле.",
    GPU_OUT_OF_MEMORY: "Не хватило памяти видеокарты.",
    MODEL_DOWNLOAD_FAILED: "Не удалось скачать файл модели {filename}. Проверьте подключение и свободное место.",
    MODEL_UNAVAILABLE: "Модель {name} недоступна: её файлы не найдены в локальном кэше. Скачайте их командой «python stt.py --fetch-model {name}».",
    OUTPUT_PERMISSION_DENIED: "Нет доступа для сохранения результата.",
    UNEXPECTED_ERROR: "Процесс завершился с непредвиденной ошибкой.",
    PROCESS_START_FAILED: "Не удалось запустить процесс распознавания.",
    PROCESS_FAILED: "Процесс завершился с ошибкой без подробностей. Откройте «Подробности» для диагностики.",
    PROCESS_KILLED: "Процесс был убит системой — вероятно, не хватило оперативной памяти. Подробности смотрите в журнале ядра: «journalctl -k».",
    INSUFFICIENT_MEMORY: "Не хватает оперативной памяти: нужно примерно {required} ГБ, свободно {available} ГБ. Закройте лишние программы или разделите запись на части.",
}

WARNING_MESSAGES = {
    NO_SPEECH: "Речь в записи не найдена (или весь файл — тишина).",
}


class AppError(RuntimeError):
    """An expected application failure with a stable diagnostic code."""

    def __init__(self, code: str, message: str | None = None, **context):
        self.code = code
        self.context = context
        super().__init__(message or ERROR_MESSAGES[code].format(**context))

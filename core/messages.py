"""Canonical non-error user-facing messages."""

GUI_MESSAGES = {
    "window_title": "Транскрибация аудио и видео",
    "header_title": "Транскрибация записи",
    "header_subtitle": "Аудио и видео обрабатываются на этом компьютере.",
    "invalid_file_title": "Неверный файл",
    "select_media": "Выберите аудио- или видеофайл.",
    "prepare_recording_title": "Подготовка записи",
    "prepare_recording_description": "Проверяем файл и готовим модель.",
    "cancelled_title": "Обработка отменена",
    "cancelled_description": "Частичный результат не сохраняется. Можно выбрать другую запись.",
    "cancelled_summary": "Обработка отменена. Частичный результат не сохраняется.",
    "invalid_event": "Некорректное событие процесса: {line}",
    "download_privacy": (
        "При первой необходимости скачивается около 1,6 ГБ файлов модели, "
        "которые останутся в локальном кэше. При полном кэше можно работать "
        "без интернета. Аудиофайл никуда не отправляется. {progress}"),
    "inference_started": "Анализ записи завершён. Начинаем распознавание.",
    "stage_fallback_description": "Обработка продолжается.",
    "qprocess_error": "Ошибка процесса QProcess: {error}",
    "ready_status": "Выберите запись или перетащите её в окно.",
    "details": "Подробности",
    "details_with_diagnostics": "Подробности (есть диагностика)",
    "user_log_placeholder": "Сообщения о ходе обработки…",
    "technical_log_placeholder": "Техническая диагностика…",
    "copy_diagnostics": "Скопировать диагностику",
    "diagnostics_copied": "Диагностика скопирована в буфер обмена.",
    "drop_prompt": "Перетащите аудио- или видеофайл сюда",
    "drop_another_prompt": "Перетащите другой аудио- или видеофайл сюда",
    "browse": "Выбрать файл…",
    "browse_another": "Выбрать другой файл…",
    "language_tooltip": "Если язык записи известен, выберите его явно для лучшего результата.",
    "language_label": "Язык записи:",
    "device_label": "Устройство:",
    "model_label": "Модель:",
    "advanced_settings": "Дополнительные настройки",
    "word_timestamps": "Пословные временные метки",
    "raw_text": "Сохранять необработанный текст",
    "paragraph_duration_tooltip": "Длительность абзаца в Markdown, секунд",
    "paragraph_duration_label": "Абзац в Markdown, секунд:",
    "start": "Распознать",
    "file_selected": "Файл выбран. Проверьте язык и нажмите «Распознать».",
    "file_dialog_title": "Выбрать файл",
    "file_filter": (
        "Аудио и видео (*.mp4 *.mkv *.mov *.webm *.avi *.wav *.mp3 *.flac "
        "*.m4a *.ogg *.aac *.opus *.wma);;Все файлы (*)"),
    "language_auto": "Определить автоматически",
    "language_ru": "Русский",
    "language_en": "Английский",
    "language_kk": "Казахский",
    "language_ky": "Киргизский",
    "language_uz": "Узбекский",
    "language_be": "Белорусский",
    "language_fr": "Французский",
    "language_es": "Испанский",
    "language_ba": "Башкирский",
    "language_ka": "Грузинский",
    "language_hy": "Армянский",
    "language_ro": "Румынский",
    "language_tk": "Туркменский",
    "language_az": "Азербайджанский",
    "language_tg": "Таджикский",
    "language_de": "Немецкий",
    "language_it": "Итальянский",
    "language_nl": "Нидерландский",
    "language_pl": "Польский",
    "language_pt": "Португальский",
    "language_tt": "Татарский",
    "device_auto": "Автоматически",
    "device_cpu": "Процессор",
    "device_cuda": "Видеокарта NVIDIA",
}

# The language codes GigaAM speaks, keyed by the GUI_MESSAGES entry that
# labels them. Shared so the CLI can advertise the same list the GUI shows.
LANGUAGE_KEYS = (
    ("ru", "language_ru"), ("en", "language_en"), ("kk", "language_kk"),
    ("ky", "language_ky"), ("uz", "language_uz"), ("be", "language_be"),
    ("fr", "language_fr"), ("es", "language_es"), ("ba", "language_ba"),
    ("ka", "language_ka"), ("hy", "language_hy"), ("ro", "language_ro"),
    ("tk", "language_tk"), ("az", "language_az"), ("tg", "language_tg"),
    ("de", "language_de"), ("it", "language_it"), ("nl", "language_nl"),
    ("pl", "language_pl"), ("pt", "language_pt"), ("tt", "language_tt"),
    ("auto", "language_auto"),
)

STAGE_MESSAGES = {
    "preparing": ("Проверка записи", "Проверяем звуковую дорожку."),
    "initializing": ("Подготовка распознавания", "Готовим необходимые библиотеки."),
    "model_cache": ("Проверка локальной модели", "Ищем модель в локальном кэше."),
    "model_downloading": ("Подготовка модели", "Загружаем недостающие файлы модели."),
    "model_loading": ("Загрузка модели в память", "Модель загружена; это может занять некоторое время."),
    "recognizing": ("Поиск речи в записи", "Определяем речевые фрагменты. На этом этапе процент пока недоступен."),
    "saving": ("Сохранение результатов", "Записываем JSON и Markdown рядом с исходной записью."),
}

CLI_MESSAGES = {
    "load_model_stage": "Файлы модели готовы. Загрузка модели в память…",
    "device": "Устройство: {device}",
    "model_loaded": "Модель загружена за {duration}",
    "recognizing_stage": "Распознавание (VAD и разбиение выполняются моделью)...",
    "transcription_done": "Распознавание выполнено за {duration} ({speed:.1f}x реального времени)",
    "description": "Транскрибация аудио/видео через GigaAM-Multilingual-v2",
    "input_help": "аудио- или видеофайл",
    "language_help": "язык записи: ru, en, ... или auto (по умолчанию ru; для лекций лучше указывать язык явно)",
    "model_help": "модель распознавания (по умолчанию gigaam)",
    "fetch_model_help": "скачать закреплённые файлы модели и выйти (без распознавания)",
    "list_models_help": "перечислить доступные модели и выйти (без распознавания)",
    "models_listed": "Доступные модели: {names}",
    "device_help": "устройство вычислений (по умолчанию auto)",
    "words_help": "добавить пословные временные метки в JSON",
    "group_sec_help": "длительность абзаца в Markdown, секунд (по умолчанию 120)",
    "no_raw_help": "не сохранять необработанный текст (raw) в JSON",
    "events_help": "события JSON Lines в stdout; диагностика в stderr",
    "invalid_group_sec": "--group-sec должен быть положительным целым числом",
    "preparing": "Подготовка: проверка аудиофайла…",
    "source": "Файл: {name}, длительность {duration}",
    "initializing": "Подготовка библиотек распознавания…",
    "saving": "Сохранение результатов…",
    "total_time": "Общее время выполнения: {duration}",
    "completed": "Результат: {json_path} и {md_path}",
}

DOWNLOAD_MESSAGES = {
    "cache_check": "Проверка файлов модели в локальном кэше…",
    "downloading": "Скачивание недостающих файлов модели с Hugging Face… Ожидание соединения. Аудиофайл никуда не отправляется.",
    "file_progress": "Скачивание модели: {name} (файл {index} из {count}). Ожидание данных…",
    "file_downloaded": "Файл модели скачан: {name}",
    "downloaded": "Скачивание файлов модели завершено.",
    "progress": "Скачивание модели…",
}

PROGRESS_MESSAGES = {
    "gigaam_incompatible": "Установленная версия GigaAM несовместима с адаптером прогресса. Проверьте закреплённую ревизию модели и зависимости.",
    "hub_incompatible": "Установленная версия huggingface-hub несовместима с адаптером прогресса загрузки. Проверьте requirements.txt.",
    "vad_complete": "VAD завершён: найдено речевых фрагментов — {count}.",
    "batch_complete": "Обработан пакет речевых фрагментов.",
}

RESULT_MESSAGES = {
    "success_title": "Расшифровка готова",
    "open_text": "Открыть текст",
    "open_folder": "Открыть папку",
    "open_json": "Открыть JSON",
    "new_run": "Расшифровать другую запись",
    "retry_cpu": "Повторить на процессоре",
    "retry_download": "Повторить загрузку",
    "no_speech_title": "Речь не найдена",
    "no_speech_summary": "Результаты сохранены, но в записи не обнаружены речевые фрагменты.",
    "duration_summary": "Запись: {duration}. ",
    "elapsed_summary": "Обработка заняла {duration}. Текстовая версия сохранена в Markdown.",
    "error_title": "Не удалось завершить распознавание",
}

PROCESSING_MESSAGES = {
    "initial_stage": "Подготовка",
    "elapsed": "Прошло: {duration}",
    "cancel": "Отменить",
    "download_title": "Скачивание модели",
    "download_progress_format": "Скачивание текущего файла: %p%",
    "inference_progress_format": "Распознавание: %p%",
    "recognition_title": "Распознавание речи",
    "recognition_progress_format": "Распознавание речи: %p%",
    "recognition_done": "Распознавание завершено; сохраняем результаты.",
    "eta": "Осталось примерно {duration}.",
    "eta_warming": "Остаток уточнится после следующих пакетов.",
    "processed_audio": "{estimate}\nОбработано речи: {processed} из {total}.",
    "waiting": "Ожидаем данные сервера.",
}

REPORTING_MESSAGES = {
    "symlink_warning": (
        "Предупреждение, не ошибка: Windows не разрешает символические "
        "ссылки. Скачивание продолжится, но кэш может занимать больше места. "
        "При желании включите режим разработчика Windows; запуск "
        "от администратора не требуется."),
    "xet_warning": (
        "Предупреждение, не ошибка: hf-xet отсутствует, скачивание "
        "продолжится по HTTP. Для установки hf-xet повторите install.bat "
        "(Windows) или ./install.sh (Linux/macOS)."),
    "duration_hours": "{hours} ч {minutes} мин {seconds} с",
    "duration_minutes": "{minutes} мин {seconds} с",
    "duration_seconds": "{seconds} с",
    "download_progress": "Скачивание модели: {file} · {size:.1f} МБ",
    "download_total": " из {total:.1f} МБ",
    "download_rate": " · {rate:.1f} МБ/с",
    "download_eta": " · Осталось примерно {duration}",
}

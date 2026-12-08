"""Whisper backend: pinned spec for the community CTranslate2 conversion.

The weights are a third-party conversion of ``openai/whisper-large-v3-turbo``
(MIT); the pinned revision keeps every run reproducible. Loading and progress
instrumentation are added next to this spec by later steps.
"""

from core.messages import GUI_MESSAGES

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


def is_available() -> bool:
    """True when every pinned file already sits in the local HF cache.

    The probe is offline by construction: ``local_files_only=True`` means the
    Hub client never opens a connection, so a missing model simply stays
    unlisted instead of triggering a download.
    """
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    for name in MODEL_FILES:
        try:
            hf_hub_download(filename=name, repo_id=MODEL_ID,
                            revision=MODEL_REVISION, local_files_only=True)
        except LocalEntryNotFoundError:
            return False
    return True

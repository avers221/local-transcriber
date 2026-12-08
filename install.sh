#!/usr/bin/env bash
# install.sh — one-command setup for Linux and macOS.
#
# Creates a virtual environment (.venv) next to this script and installs
# every dependency for BOTH parts of the project:
#   - the stt.py kernel (requirements.txt)
#   - the gui.py GUI    (requirements-gui.txt, adds PyQt6)
#
# The PyTorch build is chosen automatically:
#   - NVIDIA GPU detected (Linux) -> CUDA build from download.pytorch.org
#   - otherwise / any macOS       -> CPU build
# Overrides: ./install.sh --cpu    ./install.sh --cuda
#
# Comments are in English; messages printed to the user are in Russian on
# purpose (the tool's audience is Russian-speaking).
# Safe to re-run: finished steps are skipped or repeated idempotently.

set -u
cd "$(dirname "$0")" || exit 1

die() {
    echo ""
    echo "Ошибка: $*"
    if [ -t 0 ]; then read -r -p "Нажмите Enter для выхода…" _; fi
    exit 1
}

# Reject unsupported options before probing tools or modifying the environment.
MODE=auto
case "${1:-}" in
    "") ;;
    --cpu) MODE=cpu ;;
    --cuda) MODE=cuda ;;
    *) die "неизвестный аргумент '$1' (доступны --cpu и --cuda)" ;;
esac

# ------------------------------------------------------------- ffmpeg -------

OS="$(uname -s)"
echo "== Проверка ffmpeg и ffprobe"
if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
    echo "  Нужны ffmpeg и ffprobe в PATH. Окружение пока не изменено."
    if [ "$OS" = Darwin ]; then
        echo "  Установите: brew install ffmpeg"
    else
        echo "  Debian/Ubuntu: sudo apt install ffmpeg"
        echo "  Fedora: установите FFmpeg из репозиториев вашего дистрибутива."
        echo "  Arch Linux: sudo pacman -S ffmpeg"
    fi
    die "установите FFmpeg самостоятельно и повторите установку."
fi
echo "  ffmpeg и ffprobe найдены — ОК."

# ---------------------------------------------------------------- Python ----

echo "== Поиск Python 3.10+"
PY=""
for cand in python3 python; do
    if command -v "$cand" >/dev/null 2>&1 \
       && "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
        PY="$cand"
        break
    fi
done
if [ -z "$PY" ]; then
    echo "  Python 3.10 или новее не найден."
    echo "  Установите его с https://www.python.org/downloads/"
    echo "  (Linux: пакет python3, macOS: brew install python или установщик с python.org),"
    echo "  затем запустите этот скрипт ещё раз."
    die "Python не найден"
fi
echo "  Найден: $PY"

# ------------------------------------------------------------------- venv ----

echo "== Виртуальное окружение"
if [ -x .venv/bin/python ]; then
    echo "  .venv уже существует — использую его."
else
    echo "  Создаю .venv (может занять минуту)…"
    "$PY" -m venv .venv || die "не удалось создать .venv — см. сообщения выше."
fi
VPY=.venv/bin/python

"$VPY" -m pip install --upgrade pip \
    || echo "  (не удалось обновить pip — продолжаю со старым)"

# ---------------------------------------------------------- torch build -----

echo "== Выбор сборки PyTorch"
if [ "$MODE" = auto ]; then
    if [ "$OS" = Darwin ]; then
        MODE=cpu
    elif command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
        MODE=cuda
    else
        MODE=cpu
    fi
fi
if [ "$OS" = Darwin ] && [ "$MODE" = cuda ]; then
    echo "  На macOS CUDA недоступна — ставлю CPU-сборку."
    MODE=cpu
fi
if [ "$MODE" = cuda ]; then
    echo "  Найдена видеокарта NVIDIA — ставлю сборку с CUDA (распознавание на GPU)."
else
    echo "  Видеокарты NVIDIA нет (или это macOS) — ставлю CPU-сборку."
fi

# ------------------------------------------------------------ install pytorch -

echo "== Проверка и установка сборки PyTorch (CPU ~0,2 ГБ; CUDA ~2,5 ГБ)"
"$VPY" install_torch.py "$MODE" "$OS" \
    || die "не удалось установить или проверить требуемую сборку PyTorch."

# On a CUDA build the cuBLAS/cuDNN runtime lives in the nvidia-* pip packages.
# CTranslate2 (Whisper on the GPU) opens them by soname, and the loader ignores
# LD_LIBRARY_PATH after Python starts — so expose the directories before the
# verification step and everything that follows in this shell.
NVIDIA_LIBS=$("$VPY" nvidia_path.py 2>/dev/null)
if [ -n "$NVIDIA_LIBS" ]; then
    export LD_LIBRARY_PATH="$NVIDIA_LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    echo "  CUDA-библиотеки добавлены в LD_LIBRARY_PATH."
fi

# ------------------------------------------- kernel + GUI requirements ------

echo "== Установка остальных зависимостей (ядро + графическая оболочка)"
"$VPY" -m pip install -r requirements.txt -r requirements-gui.txt \
    || die "не удалось установить зависимости. Проверьте интернет и запустите скрипт ещё раз."

# -------------------------------------------------------------- verify -------

echo "== Проверка установки"
"$VPY" - <<'EOF' || die "проверка не прошла — см. сообщения выше."
import torch, transformers, soundfile, sentencepiece, omegaconf, tqdm, hf_xet, huggingface_hub
import faster_whisper, ctranslate2
from PyQt6 import QtCore  # proves the Qt native libraries load
print(f"  torch {torch.__version__}, transformers {transformers.__version__} — ОК")
print(f"  CUDA доступна: {torch.cuda.is_available()}")
print(f"  faster-whisper {faster_whisper.__version__}, ctranslate2 {ctranslate2.__version__} — ОК")
print(f"  Hugging Face Hub {huggingface_hub.__version__}, hf-xet — ОК")
EOF

# ----------------------------------------------------------------- done ------

echo ""
echo "Готово! Установка завершена."
echo "Запуск графической оболочки:  ./run.sh"
echo "Модель (~1,6 ГБ) скачается автоматически при первом распознавании."

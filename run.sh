#!/usr/bin/env bash
# run.sh — launch the GUI (gui.py) on Linux/macOS using the .venv
# created by install.sh. Takes no arguments.

set -u
cd "$(dirname "$0")" || exit 1

VPY=.venv/bin/python
if [ ! -x "$VPY" ]; then
    echo "Ошибка: виртуальное окружение .venv не найдено."
    echo "Сначала выполните установку:  ./install.sh"
    if [ -t 0 ]; then read -r -p "Нажмите Enter для выхода…" _; fi
    exit 1
fi

# CTranslate2 opens libcublas.so.12 by soname and, on a CUDA install, those
# libraries ship inside the nvidia-* pip packages instead of the system.
# The loader ignores LD_LIBRARY_PATH after Python starts, so set it here,
# before the interpreter that runs the GUI (and its stt.py child) is spawned.
NVIDIA_LIBS=$("$VPY" nvidia_path.py 2>/dev/null)
if [ -n "$NVIDIA_LIBS" ]; then
    export LD_LIBRARY_PATH="$NVIDIA_LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

# Run the GUI; on a crash keep the window open so the error stays readable
# (useful when the script is launched by double-click).
"$VPY" gui.py
code=$?
if [ "$code" -ne 0 ]; then
    echo ""
    echo "Программа завершилась с ошибкой (код $code)."
    echo "Если выше есть 'ModuleNotFoundError' — выполните ./install.sh"
    if [ -t 0 ]; then read -r -p "Нажмите Enter для выхода…" _; fi
fi
exit "$code"

#!/usr/bin/env bash
# run.sh — launch the GUI (gui.py) on Linux/macOS using the .venv
# created by install.sh. Takes no arguments.
# Re-run install.sh to update hf-xet and the version-bounded Hub progress adapter.

set -u
cd "$(dirname "$0")" || exit 1

VPY=.venv/bin/python
if [ ! -x "$VPY" ]; then
    echo "Ошибка: виртуальное окружение .venv не найдено."
    echo "Сначала выполните установку:  ./install.sh"
    if [ -t 0 ]; then read -r -p "Нажмите Enter для выхода…" _; fi
    exit 1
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

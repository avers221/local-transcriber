@echo off
rem install.bat - one-command setup for Windows.
rem
rem Creates a .venv next to this script and installs every dependency for
rem BOTH parts of the project:
rem   - the stt.py kernel (requirements.txt)
rem   - the gui.py GUI    (requirements-gui.txt, adds PyQt6)
rem
rem The PyTorch build is chosen automatically:
rem   CUDA if an NVIDIA GPU is present, CPU otherwise.
rem Overrides:  install.bat --cpu    install.bat --cuda
rem
rem Safe to re-run: finished steps are skipped or repeated idempotently.

chcp 65001 >nul
setlocal EnableExtensions
cd /d "%~dp0"
set "MODE=auto"

rem ---- reject unsupported arguments before touching the environment -----------
if "%~1"=="" goto :args_ok
if /i "%~1"=="--cpu" set "MODE=cpu"
if /i "%~1"=="--cuda" set "MODE=cuda"
if not "%MODE%"=="auto" goto :args_ok
echo   Неизвестный аргумент: %~1  (доступны --cpu и --cuda)
pause
exit /b 1
:args_ok

rem ---- check FFmpeg before changing the environment -------------------------
where ffmpeg >nul 2>nul
if errorlevel 1 goto :no_ffmpeg
where ffprobe >nul 2>nul
if errorlevel 1 goto :no_ffmpeg
echo   ffmpeg и ffprobe найдены — ОК.

rem ---- locate Python 3.10+ -------------------------------------------------
set "PYCMD="
py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
if not errorlevel 1 set "PYCMD=py -3"
if defined PYCMD goto :py_found
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
if not errorlevel 1 set "PYCMD=python"
if defined PYCMD goto :py_found
echo   Python 3.10 или новее не найден.
echo   Установите его с https://www.python.org/downloads/
echo   и при установке отметьте галочку "Add python.exe to PATH",
echo   затем запустите этот скрипт ещё раз.
pause
exit /b 1
:py_found

rem ---- virtual environment --------------------------------------------------
set "VPY=.venv\Scripts\python.exe"
if exist "%VPY%" goto :venv_ok
echo   Создаю виртуальное окружение .venv (может занять минуту)…
%PYCMD% -m venv .venv
if errorlevel 1 goto :venv_fail
:venv_ok
echo   Обновляю pip…
"%VPY%" -m pip install --upgrade pip
if errorlevel 1 echo   Не удалось обновить pip — продолжаю со старым.

rem ---- choose the PyTorch build ---------------------------------------------
if not "%MODE%"=="auto" goto :mode_done
where nvidia-smi >nul 2>nul
if errorlevel 1 goto :pick_cpu
nvidia-smi -L >nul 2>nul
if errorlevel 1 goto :pick_cpu
set "MODE=cuda"
goto :mode_done
:pick_cpu
set "MODE=cpu"
:mode_done

rem ---- install PyTorch ------------------------------------------------------
echo   Проверяю и устанавливаю PyTorch (CPU ~0,2 ГБ; CUDA ~2,5 ГБ)…
"%VPY%" install_torch.py "%MODE%" Windows
if errorlevel 1 goto :pip_fail

rem ---- CUDA runtime for CTranslate2 ------------------------------------------
rem On a CUDA build the cuBLAS/cuDNN DLLs ship inside the nvidia-* pip
rem packages. CTranslate2 (Whisper on the GPU) opens them by name, so put
rem those directories on PATH before anything else runs.
set "NVIDIA_LIBS="
for /f "delims=" %%L in ('%VPY% nvidia_path.py 2^>nul') do set "NVIDIA_LIBS=%%L"
if defined NVIDIA_LIBS (
    set "PATH=%NVIDIA_LIBS%;%PATH%"
    echo   CUDA-библиотеки добавлены в PATH.
)

rem ---- kernel + GUI requirements --------------------------------------------
echo   Ставлю остальные зависимости (ядро + графическая оболочка)…
"%VPY%" -m pip install -r requirements.txt -r requirements-gui.txt
if errorlevel 1 goto :pip_fail

rem ---- verify ----------------------------------------------------------------
echo   Проверяю установку…
"%VPY%" -c "import torch, transformers, soundfile, sentencepiece, omegaconf, tqdm, hf_xet, huggingface_hub, faster_whisper, ctranslate2; from PyQt6 import QtCore; print('   torch', torch.__version__, '— ОК; CUDA доступна:', torch.cuda.is_available()); print('   faster-whisper', faster_whisper.__version__, ', ctranslate2', ctranslate2.__version__, '— ОК'); print('   Hugging Face Hub', huggingface_hub.__version__, ', hf-xet — ОК')"
if errorlevel 1 goto :verify_fail

:final
echo.
echo   Готово! Установка завершена.
echo   Запуск графической оболочки:  run.bat
echo   Модель (~1,6 ГБ) скачается автоматически при первом распознавании.
pause
exit /b 0

:no_ffmpeg
echo   Нужны ffmpeg и ffprobe в PATH. Окружение пока не изменено.
echo   Установите: winget install --id Gyan.FFmpeg -e
echo   Или скачайте сборку с ffmpeg.org и добавьте каталог bin в PATH.
echo   Откройте новый терминал и повторите install.bat.
pause
exit /b 1

:venv_fail
echo   Не удалось создать .venv — см. сообщения выше.
pause
exit /b 1

:pip_fail
echo   Не удалось установить зависимости — проверьте интернет
echo   и запустите install.bat ещё раз.
pause
exit /b 1

:verify_fail
echo   Проверка установки не прошла — см. сообщения выше.
echo   Запустите install.bat ещё раз; если не поможет, см. README, раздел 2.
pause
exit /b 1

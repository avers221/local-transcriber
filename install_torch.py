"""Install and verify the requested PyTorch build using the active Python."""

import json
import subprocess
import sys

CUDA_WHEEL = "https://download.pytorch.org/whl/cu126"
CPU_WHEEL = "https://download.pytorch.org/whl/cpu"
EXPECTED_CUDA = "12.6"


def _inspect_torch():
    code = (
        "import json, torch; "
        "print(json.dumps({'installed': True, 'cuda_version': torch.version.cuda, "
        "'cuda_available': torch.cuda.is_available()}))"
    )
    try:
        result = subprocess.run([sys.executable, "-c", code], check=False,
                                capture_output=True, text=True)
        if result.returncode != 0:
            if "No module named 'torch'" in result.stderr or \
                    'No module named "torch"' in result.stderr:
                return {"installed": False}
            return None
        return json.loads(result.stdout.strip())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _pip_command(mode, platform):
    command = [sys.executable, "-m", "pip", "install"]
    if mode == "cuda":
        command.extend(["--index-url", CUDA_WHEEL])
    elif platform not in ("Darwin", "darwin"):
        command.extend(["--index-url", CPU_WHEEL])
    return command


def ensure_torch(mode, platform):
    if mode not in ("cpu", "cuda"):
        raise ValueError("mode must be cpu or cuda")
    state = _inspect_torch()
    if state is None:
        raise RuntimeError("Не удалось проверить установленный PyTorch перед выбором сборки")
    if not state.get("installed", True):
        desired_matches = False
    else:
        desired_matches = (
        state["cuda_version"] is None if mode == "cpu"
        else state["cuda_version"] == EXPECTED_CUDA
        )
    if not desired_matches:
        command = _pip_command(mode, platform)
        if state.get("installed", True):
            command.append("--force-reinstall")
        command.extend(["torch", "torchaudio"])
        subprocess.run(command, check=True)

    verified = _inspect_torch()
    if not verified:
        raise RuntimeError("Не удалось импортировать и проверить установленный PyTorch")
    if mode == "cpu" and verified["cuda_version"] is not None:
        raise RuntimeError("Установленная сборка PyTorch не является CPU-сборкой")
    if mode == "cuda" and verified["cuda_version"] != EXPECTED_CUDA:
        raise RuntimeError("Установлена не запрошенная CUDA-сборка PyTorch 12.6")
    if mode == "cuda" and not verified["cuda_available"]:
        print("Предупреждение: установлена CUDA-сборка PyTorch, но GPU сейчас "
              "недоступен. Проверьте NVIDIA-драйвер и nvidia-smi; приложение "
              "сможет использовать CPU, если видеокарта недоступна.")
    return verified


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 2:
        raise SystemExit("Usage: install_torch.py cpu|cuda platform")
    try:
        ensure_torch(argv[0], argv[1])
    except (RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"Ошибка установки PyTorch: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()

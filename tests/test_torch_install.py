import io
import os
import tempfile
import unittest
import subprocess
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import call, patch

import install_torch
import nvidia_path


class TorchInstallTests(unittest.TestCase):
    def test_torch_import_failure_is_not_mistaken_for_missing_package(self):
        with patch.object(install_torch.subprocess, "run", return_value=
                          SimpleNamespace(returncode=1, stdout="", stderr="broken torch")):
            self.assertIsNone(install_torch._inspect_torch())

    def test_missing_torch_is_reported_as_fresh_environment(self):
        with patch.object(install_torch.subprocess, "run", return_value=
                          SimpleNamespace(returncode=0,
                                           stdout='{"installed": false}\n', stderr="")):
            self.assertEqual(install_torch._inspect_torch(), {"installed": False})

    def test_fresh_environment_installs_torch_without_force_reinstall(self):
        with patch.object(install_torch, "_inspect_torch", side_effect=[
                {"installed": False},
                {"installed": True, "cuda_version": None,
                 "cuda_available": False},
        ]), patch.object(install_torch.subprocess, "run") as run:
            install_torch.ensure_torch("cpu", "linux")
        self.assertNotIn("--force-reinstall", run.call_args.args[0])
        self.assertEqual(run.call_args.args[0][-2:], ["torch", "torchaudio"])

    def test_matching_cpu_install_is_reused(self):
        with patch.object(install_torch, "_inspect_torch", side_effect=[{
                "cuda_version": None, "cuda_available": False},
                {"cuda_version": None, "cuda_available": False}]) as inspect, \
                patch.object(install_torch.subprocess, "run") as run:
            install_torch.ensure_torch("cpu", "linux")
        self.assertEqual(inspect.call_count, 2)  # before and after verification
        run.assert_not_called()

    def test_switching_from_cuda_to_cpu_forces_reinstall_from_cpu_index(self):
        with patch.object(install_torch, "_inspect_torch", side_effect=[
                {"cuda_version": "12.6", "cuda_available": True},
                {"cuda_version": None, "cuda_available": False},
        ]), patch.object(install_torch.subprocess, "run") as run:
            install_torch.ensure_torch("cpu", "linux")
        command = run.call_args.args[0]
        self.assertIn("--force-reinstall", command)
        self.assertIn("https://download.pytorch.org/whl/cpu", command)
        self.assertEqual(command[command.index("https://download.pytorch.org/whl/cpu") + 1],
                         "--force-reinstall")
        self.assertEqual(command[-2:], ["torch", "torchaudio"])

    def test_cuda_reinstall_requires_exact_expected_runtime(self):
        with patch.object(install_torch, "_inspect_torch", side_effect=[
                {"cuda_version": "12.4", "cuda_available": True},
                {"cuda_version": "12.6", "cuda_available": True},
        ]), patch.object(install_torch.subprocess, "run") as run:
            install_torch.ensure_torch("cuda", "linux")
        command = run.call_args.args[0]
        self.assertIn("--force-reinstall", command)
        self.assertIn("https://download.pytorch.org/whl/cu126", command)

    def test_cuda_build_without_available_gpu_has_actionable_warning(self):
        with patch.object(install_torch, "_inspect_torch", return_value={
                "cuda_version": "12.6", "cuda_available": False}), \
                patch.object(install_torch.subprocess, "run"), \
                patch("builtins.print") as output:
            install_torch.ensure_torch("cuda", "windows")
        self.assertIn("драйвер", " ".join(str(c) for c in output.call_args_list).lower())
        self.assertIn("nvidia-smi", " ".join(str(c) for c in output.call_args_list))

    def test_verification_fails_if_requested_build_was_not_installed(self):
        with patch.object(install_torch, "_inspect_torch", side_effect=[
                {"cuda_version": "12.6", "cuda_available": True},
                {"cuda_version": "12.6", "cuda_available": True},
        ]), patch.object(install_torch.subprocess, "run"):
            with self.assertRaisesRegex(RuntimeError, "CPU-сборкой"):
                install_torch.ensure_torch("cpu", "linux")

    def test_platform_specific_pip_commands(self):
        cpu_windows = install_torch._pip_command("cpu", "windows")
        cpu_macos = install_torch._pip_command("cpu", "darwin")
        cuda_windows = install_torch._pip_command("cuda", "windows")
        self.assertIn("https://download.pytorch.org/whl/cpu", cpu_windows)
        self.assertNotIn("--index-url", cpu_macos)
        self.assertIn("https://download.pytorch.org/whl/cu126", cuda_windows)

    def test_force_reinstall_is_used_only_for_existing_mismatched_build(self):
        with patch.object(install_torch, "_inspect_torch", side_effect=[
                {"cuda_version": "12.6", "cuda_available": True},
                {"cuda_version": None, "cuda_available": False}]), \
                patch.object(install_torch.subprocess, "run") as run:
            install_torch.ensure_torch("cpu", "linux")
        self.assertIn("--force-reinstall", run.call_args.args[0])

    def test_inspection_failure_stops_before_running_pip(self):
        with patch.object(install_torch, "_inspect_torch", return_value=None), \
                patch.object(install_torch.subprocess, "run") as run:
            with self.assertRaisesRegex(RuntimeError, "проверить установленный PyTorch"):
                install_torch.ensure_torch("cpu", "linux")
        run.assert_not_called()

    def test_nvidia_selection_failure_is_reported_for_cuda_build(self):
        with patch.object(install_torch, "_inspect_torch", side_effect=[
                {"cuda_version": None, "cuda_available": False},
                {"cuda_version": None, "cuda_available": False}]), \
                patch.object(install_torch.subprocess, "run", side_effect=[
                    None,  # pip completed
                ]) as run:
            with self.assertRaisesRegex(RuntimeError, "CUDA-сборка"):
                install_torch.ensure_torch("cuda", "Linux")
        self.assertIn("--force-reinstall", run.call_args.args[0])


class NvidiaLibraryPathTests(unittest.TestCase):
    """CTranslate2 loads cuBLAS/cuDNN by soname; find them for the scripts."""

    @staticmethod
    def _site_packages(directory, *relative_dirs):
        root = Path(directory) / "site-packages"
        for relative in relative_dirs:
            (root / relative).mkdir(parents=True, exist_ok=True)
        return root

    def test_only_nvidia_library_directories_are_collected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self._site_packages(
                directory, "nvidia/cublas/lib", "nvidia/cudnn/lib",
                "nvidia/cuda_runtime/include", "torch/lib", "nvidia/nvtx/lib")
            found = nvidia_path.library_dirs(root)
            self.assertEqual([path.relative_to(root).as_posix() for path in found],
                             ["nvidia/cublas/lib", "nvidia/cudnn/lib",
                              "nvidia/nvtx/lib"])

    def test_environment_without_cuda_wheels_has_nothing_to_expose(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self._site_packages(directory, "torch/lib")
            self.assertEqual(nvidia_path.library_dirs(root), [])
            self.assertEqual(nvidia_path.loader_value(root), "")

    def test_missing_site_packages_directory_is_not_an_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "absent"
            self.assertEqual(nvidia_path.library_dirs(root), [])
            self.assertEqual(nvidia_path.loader_value(root), "")

    def test_loader_value_joins_with_the_platform_separator(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self._site_packages(directory, "nvidia/cublas/lib",
                                       "nvidia/cudnn/lib")
            expected = os.pathsep.join(
                [str(root / "nvidia/cublas/lib"), str(root / "nvidia/cudnn/lib")])
            self.assertEqual(nvidia_path.loader_value(root), expected)

    def test_main_prints_one_line_for_the_shell_to_capture(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self._site_packages(directory, "nvidia/cublas/lib")
            out = io.StringIO()
            with redirect_stdout(out):
                nvidia_path.main([str(root)])
            self.assertEqual(out.getvalue().splitlines(),
                             [str(root / "nvidia/cublas/lib")])

    def test_main_defaults_to_the_interpreters_own_site_packages(self):
        out = io.StringIO()
        with redirect_stdout(out):
            nvidia_path.main([])
        for entry in filter(None, out.getvalue().strip().split(os.pathsep)):
            path = Path(entry)
            self.assertTrue(path.is_dir(), entry)
            self.assertIn("nvidia", path.parts)

    def test_main_rejects_more_than_one_argument(self):
        with self.assertRaises(SystemExit):
            nvidia_path.main(["one", "two"])


if __name__ == "__main__":
    unittest.main()

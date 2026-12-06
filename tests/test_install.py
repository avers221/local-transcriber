"""Exercise the early FFmpeg failure without installing any packages."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


@unittest.skipUnless(os.name == "posix" and shutil.which("bash"), "Requires bash")
class InstallerTests(unittest.TestCase):
    def test_invalid_argument_stops_before_environment_changes(self):
        script = Path(__file__).resolve().parents[1] / "install.sh"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copyfile(script, root / "install.sh")
            commands = root / "bin"
            commands.mkdir()
            for command in ("dirname", "uname", "ffmpeg", "ffprobe", "python3"):
                (commands / command).symlink_to(shutil.which("true") if command not in
                    ("dirname", "uname", "python3") else shutil.which(command))
            env = {**os.environ, "PATH": str(commands)}
            result = subprocess.run([shutil.which("bash"), str(root / "install.sh"),
                                     "--unknown"], input="", capture_output=True,
                                    text=True, env=env, timeout=10)
            self.assertEqual(result.returncode, 1)
            self.assertIn("неизвестный аргумент", result.stdout)
            self.assertFalse((root / ".venv").exists())

    def test_missing_ffmpeg_or_ffprobe_stops_before_venv(self):
        script = Path(__file__).resolve().parents[1] / "install.sh"
        for have_ffmpeg in (False, True):
            with self.subTest(have_ffmpeg=have_ffmpeg), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                shutil.copyfile(script, root / "install.sh")
                commands = root / "bin"
                commands.mkdir()
                for command in ("dirname", "uname"):
                    (commands / command).symlink_to(shutil.which(command))
                if have_ffmpeg:
                    (commands / "ffmpeg").symlink_to(shutil.which("true"))
                env = {**os.environ, "PATH": str(commands)}
                result = subprocess.run([shutil.which("bash"), str(root / "install.sh")],
                                        input="", capture_output=True, text=True,
                                        env=env, timeout=10)
                self.assertEqual(result.returncode, 1)
                self.assertIn("Окружение пока не изменено", result.stdout)
                self.assertFalse((root / ".venv").exists())

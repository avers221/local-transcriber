"""Free-RAM probe for the pre-flight check before a long run."""

import sys
from pathlib import Path


def parse_meminfo(text: str) -> int | None:
    """MemAvailable from /proc/meminfo contents, in bytes."""
    for line in text.splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            try:
                return int(parts[1]) * 1024
            except (IndexError, ValueError):
                return None
    return None


def _from_proc(path: Path = Path("/proc/meminfo")) -> int | None:
    return parse_meminfo(path.read_text(encoding="ascii"))


def _from_windows() -> int | None:
    import ctypes

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return int(status.ullAvailPhys)


def available_bytes() -> int | None:
    """RAM a new process could use, or None when the platform has no probe.

    Linux answers from /proc/meminfo, Windows from GlobalMemoryStatusEx.
    On anything else the pre-flight check is skipped rather than blocking
    a run that might have worked.
    """
    try:
        return _from_proc()
    except (OSError, ValueError):
        pass
    if sys.platform == "win32":
        return _from_windows()
    return None

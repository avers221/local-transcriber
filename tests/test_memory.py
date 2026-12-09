"""Free-RAM probe used by the pre-flight check."""

import unittest
from unittest.mock import patch

from core.memory import available_bytes, parse_meminfo


class MeminfoTests(unittest.TestCase):
    def test_mem_available_is_read_from_proc_meminfo_text(self):
        text = ("MemTotal:       16384000 kB\n"
                "MemFree:         1024000 kB\n"
                "MemAvailable:    8388608 kB\n"
                "Buffers:          512000 kB\n")
        self.assertEqual(parse_meminfo(text), 8388608 * 1024)

    def test_missing_mem_available_yields_none_not_zero(self):
        text = "MemTotal:       16384000 kB\n"
        self.assertIsNone(parse_meminfo(text))

    def test_unreadable_proc_meminfo_falls_back_to_no_probe(self):
        with patch("core.memory._from_proc",
                   side_effect=FileNotFoundError("/proc/meminfo")):
            self.assertIsNone(available_bytes())


if __name__ == "__main__":
    unittest.main()

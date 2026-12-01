import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication
from gui import MainWindow


class GuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_log_expands(self):
        window = MainWindow()
        window.show()
        self.app.processEvents()
        before = window.log.height()
        window.resize(window.width(), window.height() + 200)
        self.app.processEvents()
        self.assertGreater(window.log.height(), before + 150)
        window.close()


if __name__ == "__main__":
    unittest.main()

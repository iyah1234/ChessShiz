from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from app.ui.main_window import MainWindow


def main() -> None:
    app = QApplication(sys.argv)
    app.setApplicationName("Chess App")
    window = MainWindow()
    window.resize(1200, 720)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

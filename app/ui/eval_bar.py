from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QWidget


class EvalBar(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._value = 0.5
        self._label = "0.00"
        self.setMinimumWidth(26)

    def set_value(self, value: float, label: str) -> None:
        self._value = max(0.0, min(1.0, value))
        normalized = label
        try:
            # Fix common mojibake where UTF-8 text was decoded as Latin-1.
            normalized = normalized.encode("latin-1").decode("utf-8")
        except UnicodeError:
            pass
        self._label = normalized.replace("\u2013", "-").replace("\u2212", "-")
        self.update()

    def paintEvent(self, _) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        bar_rect = self.rect().adjusted(6, 6, -6, -6)

        white_color = QColor(238, 238, 238)
        black_color = QColor(32, 32, 32)
        painter.fillRect(bar_rect, black_color)
        fill_height = int(bar_rect.height() * self._value)
        fill_rect = bar_rect.adjusted(0, bar_rect.height() - fill_height, 0, 0)
        painter.fillRect(fill_rect, white_color)

        painter.setPen(QPen(QColor(90, 90, 90)))
        painter.drawRect(bar_rect)

        painter.setPen(QColor(50, 120, 200))
        painter.drawText(bar_rect.adjusted(-6, 0, 6, 0), Qt.AlignCenter, self._label)

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QDoubleSpinBox,
    QWidget,
)

from app.chess.engine_manager import AnalysisMode, EngineSettings


class SettingsDialog(QDialog):
    def __init__(self, settings: EngineSettings, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Engine Settings")
        self.settings = settings

        self.path_edit = QLineEdit(settings.engine_path or "")
        browse_btn = QPushButton("Browse")
        browse_btn.clicked.connect(self._browse)

        path_layout = QHBoxLayout()
        path_layout.addWidget(self.path_edit, 1)
        path_layout.addWidget(browse_btn)

        self.thread_spin = QSpinBox()
        self.thread_spin.setRange(1, max(1, os.cpu_count() or 16))
        self.thread_spin.setValue(settings.threads)

        self.hash_spin = QSpinBox()
        self.hash_spin.setRange(16, 8192)
        self.hash_spin.setValue(settings.hash_size)
        self.hash_spin.setSingleStep(16)

        self.multipv_spin = QSpinBox()
        self.multipv_spin.setRange(3, 5)
        self.multipv_spin.setValue(max(3, settings.multipv))

        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Infinite", AnalysisMode.INFINITE)
        self.mode_combo.addItem("Limited", AnalysisMode.LIMITED)
        idx = self.mode_combo.findData(settings.analysis_mode)
        if idx >= 0:
            self.mode_combo.setCurrentIndex(idx)

        self.limited_time_spin = QDoubleSpinBox()
        self.limited_time_spin.setRange(0.1, 3.0)
        self.limited_time_spin.setSingleStep(0.1)
        self.limited_time_spin.setValue(settings.limited_time)

        self.infinite_time_spin = QDoubleSpinBox()
        self.infinite_time_spin.setRange(1.0, 30.0)
        self.infinite_time_spin.setSingleStep(0.5)
        self.infinite_time_spin.setValue(settings.infinite_time)

        form = QFormLayout()
        form.addRow("Stockfish path", path_layout)
        form.addRow("Threads", self.thread_spin)
        form.addRow("Hash (MB)", self.hash_spin)
        form.addRow("MultiPV", self.multipv_spin)
        form.addRow("Analysis mode", self.mode_combo)
        form.addRow("Limited time (s)", self.limited_time_spin)
        form.addRow("Infinite time (s)", self.infinite_time_spin)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QFormLayout(self)
        layout.addRow(form)
        layout.addRow(buttons)

    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select Stockfish binary", "", "All Files (*)")
        if path:
            self.path_edit.setText(path)

    def result_settings(self) -> EngineSettings:
        return EngineSettings(
            engine_path=self.path_edit.text() or None,
            threads=self.thread_spin.value(),
            hash_size=self.hash_spin.value(),
            multipv=self.multipv_spin.value(),
            analysis_mode=self.mode_combo.currentData(),
            limited_time=self.limited_time_spin.value(),
            infinite_time=self.infinite_time_spin.value(),
        )

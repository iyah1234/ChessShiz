from __future__ import annotations

from pathlib import Path
import time
from typing import Optional

import chess
from PySide6.QtCore import Qt, QTimer, QSettings
from PySide6.QtGui import QAction, QGuiApplication, QKeySequence
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QCheckBox,
    QPlainTextEdit,
    QDialog,
    QDialogButtonBox,
    QSplitter,
    QStatusBar,
    QVBoxLayout,
    QWidget,
    QLabel,
)

from app.chess.engine_manager import AnalysisMode, EngineManager, EngineResult, EngineSettings, _is_script_launcher
from app.chess.eval_utils import score_components
from app.chess.game_model import GameModel, MoveNode, PositionSource, PositionState
from app.chess.move_label_manager import MoveLabelManager, MoveLabelResult
from app.ui.analysis_panel import AnalysisPanel
from app.ui.board_widget import BoardWidget
from app.ui.eval_bar import EvalBar
from app.ui.move_list import MoveListWidget
from app.ui.settings_dialog import SettingsDialog
from app.ui.sound_manager import SoundManager


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Chess App")
        self.setFocusPolicy(Qt.StrongFocus)

        self.game_model = GameModel()
        self.settings_store = QSettings("codex", "chess_app")
        self.engine_settings = self._load_engine_settings()
        self.engine_manager = EngineManager(self.engine_settings)
        self.label_manager = MoveLabelManager(self.engine_settings)

        self.analysis_enabled = True
        self.navigate_variation = True
        self.current_state: Optional[PositionState] = None
        self._preview_move: Optional[chess.Move] = None
        self._scrubbing = False
        self._last_nav_ts = time.monotonic()
        self.move_labels: dict[str, MoveLabelResult] = {}
        self._labeling_inflight: set[str] = set()
        self.white_accuracy = 0.0
        self.black_accuracy = 0.0

        self.analysis_timer = QTimer(self)
        self.analysis_timer.setSingleShot(True)
        self.analysis_timer.setInterval(40)
        self.analysis_timer.timeout.connect(self._start_analysis)

        self.board_widget = BoardWidget()
        self.eval_bar = EvalBar()
        self.move_list = MoveListWidget()
        self.analysis_panel = AnalysisPanel()
        self.move_label_widget = self._build_move_label_widget()
        self.accuracy_widget = self._build_accuracy_widget()
        self.sound = SoundManager(self)
        self.navigate_checkbox = QCheckBox("Navigate variation")
        self.navigate_checkbox.stateChanged.connect(self._toggle_variation_navigation)
        self.navigate_checkbox.setChecked(True)
        self.analysis_checkbox = QCheckBox("Analysis on")
        self.analysis_checkbox.setChecked(True)
        self.analysis_checkbox.stateChanged.connect(self._toggle_analysis)

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)

        self._build_ui()
        self._wire_signals()
        self._refresh_controls()

    def _load_engine_settings(self) -> EngineSettings:
        defaults = EngineSettings()

        def fetch(key: str, default, caster):
            val = self.settings_store.value(key, default)
            try:
                return caster(val)
            except Exception:
                return default

        stored_engine_path = self.settings_store.value("engine_path", defaults.engine_path)
        if stored_engine_path:
            engine_path = str(stored_engine_path)
            if not Path(engine_path).exists() or _is_script_launcher(Path(engine_path)):
                engine_path = defaults.engine_path
        else:
            engine_path = defaults.engine_path

        return EngineSettings(
            engine_path=engine_path,
            threads=fetch("threads", defaults.threads, int),
            hash_size=fetch("hash_size", defaults.hash_size, int),
            multipv=max(3, min(5, fetch("multipv", defaults.multipv, int))),
            analysis_mode=self.settings_store.value("analysis_mode", defaults.analysis_mode),
            limited_time=fetch("limited_time", defaults.limited_time, float),
            infinite_time=fetch("infinite_time", defaults.infinite_time, float),
        )

    def _save_engine_settings(self, settings: EngineSettings) -> None:
        self.settings_store.setValue("engine_path", settings.engine_path or "")
        self.settings_store.setValue("threads", settings.threads)
        self.settings_store.setValue("hash_size", settings.hash_size)
        self.settings_store.setValue("multipv", settings.multipv)
        self.settings_store.setValue("analysis_mode", settings.analysis_mode)
        self.settings_store.setValue("limited_time", settings.limited_time)
        self.settings_store.setValue("infinite_time", settings.infinite_time)

    # UI construction ----------------------------------------------------
    def _build_ui(self) -> None:
        controls = self._build_controls()

        left_container = QWidget()
        left_layout = QHBoxLayout(left_container)
        left_layout.setContentsMargins(6, 6, 6, 6)
        left_layout.addWidget(self.eval_bar)
        left_layout.addWidget(self.board_widget, 1)

        right_container = QWidget()
        right_layout = QVBoxLayout(right_container)
        right_layout.setContentsMargins(6, 6, 6, 6)
        right_layout.addWidget(controls)
        right_layout.addWidget(self.move_list, 2)
        right_layout.addWidget(self.analysis_panel, 2)
        right_layout.addWidget(self.move_label_widget, 0)
        right_layout.addWidget(self.accuracy_widget, 0)
        right_layout.addWidget(self.navigate_checkbox)
        right_layout.addWidget(self.analysis_checkbox)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left_container)
        splitter.addWidget(right_container)
        splitter.setSizes([720, 420])

        container = QWidget()
        container_layout = QHBoxLayout(container)
        container_layout.setContentsMargins(0, 0, 0, 0)
        container_layout.addWidget(splitter)
        self.setCentralWidget(container)

        self._make_menu()

    def _build_controls(self) -> QWidget:
        widget = QWidget()
        layout = QHBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        start_btn = QPushButton("|<")
        back_btn = QPushButton("<")
        forward_btn = QPushButton(">")
        end_btn = QPushButton(">|")
        start_btn.clicked.connect(self.game_model.goto_start)
        back_btn.clicked.connect(lambda: self.game_model.step_mainline(-1))
        forward_btn.clicked.connect(lambda: self.game_model.step_mainline(1))
        end_btn.clicked.connect(self.game_model.goto_end)

        flip_btn = QPushButton("Flip")
        flip_btn.clicked.connect(self.board_widget.flip)

        import_btn = QPushButton("Import PGN")
        import_btn.clicked.connect(self._import_pgn_file)

        paste_btn = QPushButton("Paste PGN")
        paste_btn.clicked.connect(self._paste_pgn_text)

        fen_btn = QPushButton("Set FEN")
        fen_btn.clicked.connect(self._set_fen)

        reset_btn = QPushButton("Reset")
        reset_btn.clicked.connect(self._reset_game)

        copy_fen_btn = QPushButton("Copy FEN")
        copy_fen_btn.clicked.connect(self._copy_fen)

        copy_pgn_btn = QPushButton("Copy PGN")
        copy_pgn_btn.clicked.connect(self._copy_pgn)

        settings_btn = QPushButton("Settings")
        settings_btn.clicked.connect(self._open_settings)

        for btn in [
            start_btn,
            back_btn,
            forward_btn,
            end_btn,
            flip_btn,
            import_btn,
            paste_btn,
            fen_btn,
            reset_btn,
            copy_fen_btn,
            copy_pgn_btn,
            settings_btn,
        ]:
            layout.addWidget(btn)
        layout.addStretch(1)
        return widget

    def _build_move_label_widget(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        title = QLabel("Move Label")
        badge = QLabel("-")
        badge.setStyleSheet(
            "QLabel { padding:4px 8px; border-radius:10px; background:#9ca3af; color:white; font-weight:bold; }"
        )
        text = QLabel("No move selected")
        reason = QLabel("")
        reason.setStyleSheet("color:#666; font-size:11px;")
        layout.addWidget(title)
        row = QHBoxLayout()
        row.addWidget(badge, 0)
        row.addWidget(text, 1)
        layout.addLayout(row)
        layout.addWidget(reason)
        self.label_badge = badge
        self.label_text = text
        self.label_reason = reason
        return widget

    def _build_accuracy_widget(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        title = QLabel("Move Accuracy")
        row = QHBoxLayout()
        self.acc_white = QLabel("--")
        self.acc_black = QLabel("--")
        for lbl, color in [(self.acc_white, "#e5e7eb"), (self.acc_black, "#111827")]:
            lbl.setMinimumWidth(72)
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setStyleSheet(
                f"QLabel {{ padding:4px 8px; border-radius:8px; background:{color}; color:{'#111827' if color == '#e5e7eb' else '#f9fafb'}; font-weight:bold; }}"
            )
        row.addWidget(QLabel("White:"))
        row.addWidget(self.acc_white)
        row.addSpacing(8)
        row.addWidget(QLabel("Black:"))
        row.addWidget(self.acc_black)
        layout.addWidget(title)
        layout.addLayout(row)
        return widget

    def _make_menu(self) -> None:
        menubar = self.menuBar()
        file_menu = menubar.addMenu("&File")
        import_action = QAction("Import PGN...", self)
        import_action.triggered.connect(self._import_pgn_file)
        file_menu.addAction(import_action)
        paste_action = QAction("Paste PGN...", self)
        paste_action.triggered.connect(self._paste_pgn_text)
        file_menu.addAction(paste_action)

        settings_action = QAction("Settings...", self)
        settings_action.triggered.connect(self._open_settings)
        file_menu.addAction(settings_action)

        quit_action = QAction("Quit", self)
        quit_action.setShortcut(QKeySequence.Quit)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

    def _wire_signals(self) -> None:
        self.board_widget.movePlayed.connect(self._on_move_played)
        self.move_list.nodeSelected.connect(self._on_move_selected)
        self.game_model.positionChanged.connect(self._on_position_changed)
        self.game_model.moveTreeUpdated.connect(self._on_tree_changed)
        self.engine_manager.analysisReady.connect(self._on_engine_result)
        self.engine_manager.engineError.connect(self._on_engine_error)
        self.label_manager.labelReady.connect(self._on_move_label_ready)
        self.label_manager.labelError.connect(self._on_label_error)
        self.analysis_panel.linePreviewRequested.connect(self._on_line_preview)

    # Interaction handlers ----------------------------------------------
    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key_Left:
            self.game_model.step(-1)
            return
        if event.key() == Qt.Key_Right:
            self.game_model.step(1)
            return
        if event.key() == Qt.Key_Up:
            self.game_model.goto_start()
            return
        if event.key() == Qt.Key_Down:
            self.game_model.goto_end()
            return
        super().keyPressEvent(event)

    def _on_move_played(self, move: chess.Move) -> None:
        pre_board = chess.Board(self.current_state.board.fen()) if self.current_state else self.game_model.current_board()
        is_capture = pre_board.is_capture(move)
        post_board = pre_board.copy(stack=False)
        post_board.push(move)
        is_check = post_board.is_check()

        if not self.game_model.play_move(move):
            self.status_bar.showMessage("Illegal move", 2500)
            self.sound.play_error()
            return
        if self.current_state and self.current_state.current_node and self.current_state.current_node.move:
            self._request_label_for_node(self.current_state.current_node)
        self.sound.play_move(capture=is_capture, check=is_check)
        self.analysis_timer.stop()
        self._start_analysis()

    def _on_move_selected(self, node: MoveNode) -> None:
        self.game_model.select_node(node, follow_variation=self.navigate_checkbox.isChecked())

    def _on_position_changed(self, state: PositionState) -> None:
        self.current_state = state
        self._preview_move = self._coerce_preview_move(state.board, self._preview_move)
        now = time.monotonic()
        self._scrubbing = (now - self._last_nav_ts) < 0.6
        self._last_nav_ts = now

        cached = self.engine_manager.last_results.get(state.board.fen())
        best_move = cached.best_move if cached else None
        compare_move, compare_san, compare_cp = self._compare_move_for_state(state, result=cached)
        self.board_widget.set_position(state.board, state.last_move, best_move, self._preview_move)
        if cached:
            self.eval_bar.set_value(cached.bar_value, cached.display_score)
            self.analysis_panel.set_result(
                cached,
                compare_move=compare_move,
                compare_san=compare_san,
                compare_cp=compare_cp,
                mover_is_white=(state.board.turn == chess.WHITE),
            )
        else:
            self.eval_bar.set_value(0.5, "–")
            self.analysis_panel.set_result(None)
        self.move_list.select_node(state.current_node)
        self._update_move_label_display(state.current_node)
        self._request_label_for_node(state.current_node)
        self._update_accuracy_display()

        if self.analysis_enabled:
            self.analysis_timer.start()
        else:
            self.engine_manager.stop()

    def _on_tree_changed(self, root: MoveNode) -> None:
        node = self.current_state.current_node if self.current_state else root
        label_map = {uid: result.label for uid, result in self.move_labels.items()}
        self.move_list.refresh(root, node, label_map=label_map)
        self._queue_mainline_labels()

    def _on_engine_result(self, result: EngineResult) -> None:
        if not self.current_state or result.fen != self.current_state.board.fen():
            return
        self._preview_move = self._coerce_preview_move(self.current_state.board, self._preview_move)
        compare_move, compare_san, compare_cp = self._compare_move_for_state(self.current_state, result=result)
        self.eval_bar.set_value(result.bar_value, result.display_score)
        self.analysis_panel.set_result(
            result,
            compare_move=compare_move,
            compare_san=compare_san,
            compare_cp=compare_cp,
            mover_is_white=(self.current_state.board.turn == chess.WHITE),
        )
        self.board_widget.set_analysis_arrows(result.best_move, self._preview_move)

    def _on_engine_error(self, message: str) -> None:
        self.status_bar.showMessage(f"Engine error: {message}", 5000)
        if self._is_transient_engine_error(message):
            if self.analysis_enabled:
                self.analysis_timer.start(160)
            return
        QMessageBox.warning(self, "Engine error", f"Stockfish is not available.\n{message}")
        self.analysis_enabled = False
        self.analysis_checkbox.setChecked(False)

    def _on_move_label_ready(self, result: MoveLabelResult) -> None:
        self._labeling_inflight.discard(result.node_uid)
        self.move_labels[result.node_uid] = result
        if self.current_state and self.current_state.current_node.uid == result.node_uid:
            self._update_move_label_display(self.current_state.current_node)
        self._update_accuracy_display()
        self._on_tree_changed(self.game_model.root)

    def _on_label_error(self, message: str) -> None:
        self._labeling_inflight.clear()
        self.status_bar.showMessage(f"Labeling error: {message}", 4000)

    # Controls -----------------------------------------------------------
    def _import_pgn_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import PGN", "", "PGN Files (*.pgn);;All Files (*)")
        if not path:
            return
        text = Path(path).read_text(encoding="utf-8", errors="ignore")
        self._clear_move_labels()
        error = self.game_model.load_pgn(text)
        if error:
            QMessageBox.warning(self, "PGN error", error)

    def _paste_pgn_text(self) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle("Paste PGN")
        layout = QVBoxLayout(dialog)
        edit = QPlainTextEdit()
        layout.addWidget(edit)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() == QDialog.Accepted:
            self._clear_move_labels()
            error = self.game_model.load_pgn(edit.toPlainText())
            if error:
                QMessageBox.warning(self, "PGN error", error)

    def _set_fen(self) -> None:
        text, ok = QInputDialog.getText(self, "Set FEN", "Enter FEN:", text=self.game_model.current_fen())
        if ok:
            self._clear_move_labels()
            error = self.game_model.set_fen(text)
            if error:
                QMessageBox.warning(self, "Invalid FEN", error)

    def _reset_game(self) -> None:
        self._clear_move_labels()
        self.game_model.reset(chess.STARTING_FEN)

    def _copy_fen(self) -> None:
        if not self.current_state:
            return
        QGuiApplication.clipboard().setText(self.current_state.board.fen())
        self.status_bar.showMessage("FEN copied", 2000)

    def _copy_pgn(self) -> None:
        pgn = self.game_model.export_pgn()
        QGuiApplication.clipboard().setText(pgn)
        self.status_bar.showMessage("PGN copied", 2000)

    def _open_settings(self) -> None:
        dialog = SettingsDialog(self.engine_settings, self)
        if dialog.exec() == QDialog.Accepted:
            self.engine_settings = dialog.result_settings()
            if self.engine_settings.engine_path and _is_script_launcher(Path(self.engine_settings.engine_path)):
                QMessageBox.warning(
                    self,
                    "Engine settings",
                    "Use stockfish.exe directly. Script launchers (.bat/.cmd/.ps1) are not supported.",
                )
                return
            self._save_engine_settings(self.engine_settings)
            self.engine_manager.update_settings(self.engine_settings)
            self.label_manager.update_settings(self.engine_settings)
            self.status_bar.showMessage("Engine settings updated", 2500)
            self._start_analysis()

    def _toggle_variation_navigation(self, state: int) -> None:
        self.navigate_variation = state == Qt.Checked
        self.game_model.toggle_variation_navigation(self.navigate_variation)

    def _toggle_analysis(self, state: int) -> None:
        self.analysis_enabled = state == Qt.Checked
        if not self.analysis_enabled:
            self.engine_manager.stop()
        else:
            self._start_analysis()

    def _on_line_preview(self, move: chess.Move | None) -> None:
        if not self.current_state:
            return
        self._preview_move = self._coerce_preview_move(self.current_state.board, move)
        cached = self.engine_manager.last_results.get(self.current_state.board.fen())
        best_move = cached.best_move if cached else None
        self.board_widget.set_analysis_arrows(best_move, self._preview_move)

    def _request_label_for_node(self, node: MoveNode | None) -> None:
        if not node or not node.move or not node.parent:
            return
        if (
            not self.engine_settings.engine_path
            or not Path(self.engine_settings.engine_path).exists()
            or _is_script_launcher(Path(self.engine_settings.engine_path))
        ):
            return
        if node.uid in self.move_labels or node.uid in self._labeling_inflight:
            return
        self._labeling_inflight.add(node.uid)
        self.label_manager.request(node.uid, node.parent.board_fen, node.move.uci())

    def _queue_mainline_labels(self) -> None:
        for idx, node in enumerate(self.game_model.mainline):
            if idx == 0 or not node.move:
                continue
            self._request_label_for_node(node)

    def _update_move_label_display(self, node: MoveNode | None) -> None:
        if not node or not node.move:
            self._set_label_display("-", "No move selected", "")
            return
        result = self.move_labels.get(node.uid)
        if not result:
            if node.uid in self._labeling_inflight:
                self._set_label_display("...", "Analyzing move...", "")
            else:
                self._set_label_display("-", "No label yet", "")
            return
        reason_parts: list[str] = []
        if result.ep_loss is not None:
            reason_parts.append(f"EP loss: {result.ep_loss * 100.0:.1f}%")
        if result.loss_cp is not None:
            reason_parts.append(f"Loss: {result.loss_cp} cp")
        self._set_label_display(result.label, result.label, " | ".join(reason_parts))

    def _set_label_display(self, badge_text: str, main_text: str, reason: str) -> None:
        color_map = {
            "Best": "#16a34a",
            "Excellent": "#22c55e",
            "Good": "#84cc16",
            "Inaccuracy": "#f59e0b",
            "Mistake": "#f97316",
            "Blunder": "#ef4444",
            "Illegal": "#ef4444",
            "...": "#3b82f6",
            "-": "#9ca3af",
        }
        color = color_map.get(badge_text, "#9ca3af")
        self.label_badge.setText(badge_text)
        self.label_badge.setStyleSheet(
            f"QLabel {{ padding:4px 8px; border-radius:10px; background:{color}; color:white; font-weight:bold; }}"
        )
        self.label_text.setText(main_text)
        self.label_reason.setText(reason or "")

    def _update_accuracy_display(self) -> None:
        missing = [
            node
            for idx, node in enumerate(self.game_model.mainline)
            if idx > 0 and node.move and node.uid not in self.move_labels
        ]
        if missing:
            return

        white_scores: list[float] = []
        black_scores: list[float] = []
        white_labels: list[str] = []
        black_labels: list[str] = []

        for idx, node in enumerate(self.game_model.mainline):
            if idx == 0 or not node.move or not node.parent:
                continue
            result = self.move_labels.get(node.uid)
            if not result:
                continue
            move_score = float(result.move_accuracy)
            move_label = str(result.label)
            mover_is_white = chess.Board(node.parent.board_fen).turn == chess.WHITE
            if mover_is_white:
                white_scores.append(move_score)
                white_labels.append(move_label)
            else:
                black_scores.append(move_score)
                black_labels.append(move_label)

        white_pct = self._compute_player_game_accuracy_label_based(white_scores, white_labels) if white_scores else None
        black_pct = self._compute_player_game_accuracy_label_based(black_scores, black_labels) if black_scores else None
        self.white_accuracy = white_pct or 0.0
        self.black_accuracy = black_pct or 0.0

        self.acc_white.setText("--" if white_pct is None else f"{white_pct:.1f}%")
        self.acc_black.setText("--" if black_pct is None else f"{black_pct:.1f}%")

    def _compute_player_game_accuracy_label_based(self, move_scores: list[float], labels: list[str]) -> float | None:
        n = min(len(move_scores), len(labels))
        if n == 0:
            return None
        scores = [max(min(float(move_scores[i]), 100.0), 10.0) for i in range(n)]
        weight_map = {
            "Best": 1.0,
            "Excellent": 1.0,
            "Good": 1.2,
            "Inaccuracy": 1.6,
            "Mistake": 2.0,
            "Blunder": 2.5,
            "Novelty": 1.0,
        }
        weights = [float(weight_map.get(labels[i], 1.0)) for i in range(n)]
        total_weight = sum(weights)
        if total_weight <= 0:
            return None
        weighted_mean = sum(weights[i] * scores[i] for i in range(n)) / total_weight
        harmonic_eps = 1.0
        harmonic_mean = n / sum(1.0 / max(scores[i], harmonic_eps) for i in range(n))
        final = (weighted_mean + harmonic_mean) / 2.0
        return max(0.0, min(100.0, final))

    def _clear_move_labels(self) -> None:
        self.move_labels.clear()
        self._labeling_inflight.clear()
        self._set_label_display("-", "No move selected", "")
        self.acc_white.setText("--")
        self.acc_black.setText("--")
        self.white_accuracy = 0.0
        self.black_accuracy = 0.0

    # Analysis management -----------------------------------------------
    def _start_analysis(self) -> None:
        if not self.analysis_enabled or not self.current_state:
            return
        fast = self._scrubbing or self.engine_settings.analysis_mode == AnalysisMode.LIMITED
        self.engine_manager.request(self.current_state.board, fast=fast)

    def _coerce_preview_move(self, board: chess.Board, move: chess.Move | None) -> chess.Move | None:
        if move is None:
            return None
        return move if board.is_legal(move) else None

    def _is_transient_engine_error(self, message: str) -> bool:
        lowered = message.lower()
        transient = (
            "event loop dead",
            "event loop is closed",
            "engine process died unexpectedly",
            "engine terminated",
        )
        return any(marker in lowered for marker in transient)

    def _compare_move_for_state(
        self,
        state: PositionState,
        result: EngineResult | None = None,
    ) -> tuple[chess.Move | None, str | None, int | None]:
        compare_node = self._next_mainline_node(state.current_node)
        if compare_node is None or compare_node.move is None:
            return None, None, None

        compare_move = compare_node.move
        compare_san = compare_node.san
        if compare_san is None:
            try:
                compare_san = state.board.san(compare_move)
            except Exception:
                compare_san = compare_move.uci()

        compare_cp: int | None = None
        target_result = result or self.engine_manager.last_results.get(state.board.fen())
        if target_result is not None:
            for line in target_result.lines:
                if line.pv_moves and line.pv_moves[0] == compare_move:
                    if line.cp is not None:
                        compare_cp = int(line.cp)
                    else:
                        cp_tmp, _ = score_components(line.score)
                        compare_cp = int(cp_tmp) if cp_tmp is not None else None
                    break
        if compare_cp is None:
            label_result = self.move_labels.get(compare_node.uid)
            if label_result and label_result.played_cp is not None:
                compare_cp = int(label_result.played_cp)
                if state.board.turn == chess.BLACK:
                    compare_cp = -compare_cp

        return compare_move, compare_san, compare_cp

    def _next_mainline_node(self, node: MoveNode | None) -> MoveNode | None:
        if node is None:
            return None
        for child in node.children:
            if child.is_mainline:
                return child
        return node.children[0] if node.children else None

    def _refresh_controls(self) -> None:
        self._on_tree_changed(self.game_model.root)
        self._on_position_changed(
            PositionState(self.game_model.current_board(), None, self.game_model.mainline_index, PositionSource.MAINLINE, self.game_model.root)
        )

    def closeEvent(self, event) -> None:
        try:
            self.label_manager.shutdown()
            self.engine_manager.shutdown()
        finally:
            super().closeEvent(event)

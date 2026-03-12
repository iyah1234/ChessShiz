from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QLabel, QListWidget, QListWidgetItem, QVBoxLayout, QWidget

from app.chess.engine_manager import EngineLine, EngineResult
from app.chess.eval_utils import format_score, score_components


class AnalysisPanel(QWidget):
    linePreviewRequested = Signal(object)  # chess.Move | None

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._line_by_multipv: dict[int, EngineLine] = {}
        self.score_label = QLabel("+0.00")
        self.depth_label = QLabel("Depth -")
        self.nodes_label = QLabel("Nodes -")
        self.nps_label = QLabel("Nps -")
        self.compare_label = QLabel("Your move: -")

        self.lines_list = QListWidget()
        self.lines_list.currentItemChanged.connect(self._on_line_changed)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.score_label)
        layout.addWidget(self.depth_label)
        layout.addWidget(self.nodes_label)
        layout.addWidget(self.nps_label)
        layout.addWidget(self.compare_label)
        layout.addWidget(self.lines_list, 1)

    def set_result(
        self,
        result: EngineResult | None,
        compare_move=None,
        compare_san: str | None = None,
        compare_cp: int | None = None,
        mover_is_white: bool = True,
    ) -> None:
        selected_multipv = None
        current_item = self.lines_list.currentItem()
        if current_item is not None:
            selected_multipv = current_item.data(Qt.UserRole + 1)

        if not result or not result.lines:
            self._line_by_multipv = {}
            self.score_label.setText("Eval -")
            self.depth_label.setText("Depth -")
            self.nodes_label.setText("Nodes -")
            self.nps_label.setText("Nps -")
            self.compare_label.setText("Your move: -")
            self.lines_list.clear()
            self._add_empty_rows()
            self.linePreviewRequested.emit(None)
            return

        top_lines = result.lines[:3]
        self._line_by_multipv = {line.multipv: line for line in top_lines}
        self._set_summary(top_lines[0])

        self.lines_list.clear()
        selected_row = -1
        matched_rank: int | None = None
        for slot in range(3):
            if slot >= len(top_lines):
                item = QListWidgetItem(f"{slot + 1}. {'--':>7} | -")
                item.setFlags(item.flags() & ~Qt.ItemIsSelectable)
                self.lines_list.addItem(item)
                continue

            line = top_lines[slot]
            item = QListWidgetItem(self._line_text(line, forced_rank=slot + 1, mover_is_white=mover_is_white))
            first_move = line.pv_moves[0] if line.pv_moves else None
            item.setData(Qt.UserRole, first_move)
            item.setData(Qt.UserRole + 1, line.multipv)
            if slot == 0:
                font = item.font()
                font.setBold(True)
                item.setFont(font)
            if compare_move is not None and first_move and first_move == compare_move:
                item.setBackground(Qt.GlobalColor.darkCyan)
                matched_rank = slot + 1
            self.lines_list.addItem(item)
            if selected_multipv is not None and line.multipv == selected_multipv:
                selected_row = self.lines_list.count() - 1

        pgn_move_text = "-"
        pgn_cp_text = "--"
        pgn_move_obj = None
        if compare_move is not None:
            pgn_move_obj = compare_move
            pgn_move_text = compare_san or compare_move.uci()
            if compare_cp is not None:
                pgn_cp_adj = compare_cp if mover_is_white else -compare_cp
                pgn_cp_text = f"{pgn_cp_adj / 100:+.2f}"
        pgn_item = QListWidgetItem(f"PGN {pgn_cp_text:>7} | {pgn_move_text}")
        pgn_item.setData(Qt.UserRole, pgn_move_obj)
        pgn_item.setData(Qt.UserRole + 1, None)
        self.lines_list.addItem(pgn_item)

        if compare_move is not None:
            if matched_rank is not None:
                self.compare_label.setText(f"Your move: {compare_san or compare_move.uci()} | rank #{matched_rank}")
            else:
                if compare_cp is not None:
                    cp_adj = compare_cp if mover_is_white else -compare_cp
                    cp_text = f"{cp_adj / 100:+.2f}"
                else:
                    cp_text = "?"
                self.compare_label.setText(
                    f"Your move: {compare_san or compare_move.uci()} | not in top 3 (eval {cp_text})"
                )
        else:
            self.compare_label.setText("Your move: -")

        if self.lines_list.count() > 0 and selected_row >= 0:
            self.lines_list.setCurrentRow(selected_row)
        else:
            self.lines_list.clearSelection()
            self.lines_list.setCurrentRow(-1)
            self.linePreviewRequested.emit(None)

    def _line_text(self, line: EngineLine, forced_rank: int | None = None, mover_is_white: bool = True) -> str:
        rank = forced_rank if forced_rank is not None else line.multipv
        cp_text = self._line_cp_text(line, mover_is_white=mover_is_white)
        return f"{rank}. {cp_text:>7} | {line.pv_san}"

    def _line_cp_text(self, line: EngineLine, mover_is_white: bool = True) -> str:
        cp = line.cp
        mate = line.mate
        if cp is None and line.score is not None:
            cp, mate = score_components(line.score)
        if cp is not None:
            cp_adj = cp if mover_is_white else -cp
            return f"{cp_adj / 100:+.2f}"
        if mate is not None:
            sign = "+" if mate > 0 else "-"
            return f"{sign}M{abs(mate)}"
        return "--"

    def _add_empty_rows(self) -> None:
        for idx in range(3):
            item = QListWidgetItem(f"{idx + 1}. {'--':>7} | -")
            item.setFlags(item.flags() & ~Qt.ItemIsSelectable)
            self.lines_list.addItem(item)
        pgn_item = QListWidgetItem(f"PGN {'--':>7} | -")
        pgn_item.setFlags(pgn_item.flags() & ~Qt.ItemIsSelectable)
        self.lines_list.addItem(pgn_item)

    def _on_line_changed(self, current: QListWidgetItem | None, _: QListWidgetItem | None) -> None:
        line = None
        if current is not None:
            multipv = current.data(Qt.UserRole + 1)
            if isinstance(multipv, int):
                line = self._line_by_multipv.get(multipv)
        if line is not None:
            self._set_summary(line)
        move = current.data(Qt.UserRole) if current else None
        self.linePreviewRequested.emit(move)

    def _set_summary(self, line: EngineLine) -> None:
        self.score_label.setText(f"Eval {format_score(line.score)}")
        self.depth_label.setText(f"Depth {line.depth or '-'}")
        self.nodes_label.setText(f"Nodes {line.nodes or '-'}")
        self.nps_label.setText(f"Nps {line.nps or '-'}")

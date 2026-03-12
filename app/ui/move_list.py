from __future__ import annotations

import chess
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QStandardItem, QStandardItemModel
from PySide6.QtWidgets import QTreeView, QVBoxLayout, QWidget

from app.chess.game_model import MoveNode


class MoveListWidget(QWidget):
    nodeSelected = Signal(object)  # MoveNode

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.tree = QTreeView(self)
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(18)
        self.tree.clicked.connect(self._on_clicked)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.tree)

        self.model = QStandardItemModel(self.tree)
        self.tree.setModel(self.model)
        self.node_map: dict[str, QStandardItem] = {}
        self.current_uid: str | None = None
        self.label_map: dict[str, str] = {}

    def refresh(self, root: MoveNode, current_node: MoveNode, label_map: dict[str, str] | None = None) -> None:
        self.label_map = label_map or {}
        self.model.clear()
        self.node_map = {}
        root_item = self.model.invisibleRootItem()
        for child in root.children:
            self._add_node(child, root_item)
        self.tree.expandAll()
        self._select_node(current_node)

    def select_node(self, node: MoveNode) -> None:
        self._select_node(node)

    # Internal helpers ---------------------------------------------------
    def _add_node(self, node: MoveNode, parent_item: QStandardItem) -> QStandardItem:
        label = self._label_for_node(node)
        item = QStandardItem(label)
        item.setEditable(False)
        if node.is_mainline:
            font = item.font()
            font.setBold(True)
            item.setFont(font)
        item.setData(node, Qt.UserRole)
        parent_item.appendRow(item)
        self.node_map[node.uid] = item
        for child in node.children:
            self._add_node(child, item)
        return item

    def _label_for_node(self, node: MoveNode) -> str:
        if not node.parent or not node.move:
            return "Start"
        board_before = chess.Board(node.parent.board_fen)
        prefix = f"{board_before.fullmove_number}{'.' if board_before.turn == chess.WHITE else '...'}"
        suffix = "" if node.is_mainline else " (var)"
        label_suffix = f" [{self.label_map[node.uid]}]" if node.uid in self.label_map else ""
        return f"{prefix} {node.san or node.move.uci()}{suffix}{label_suffix}"

    def _on_clicked(self, index) -> None:
        node = index.data(Qt.UserRole)
        if node:
            self.current_uid = node.uid
            self.nodeSelected.emit(node)

    def _select_node(self, node: MoveNode) -> None:
        target_item = self.node_map.get(node.uid)
        if not target_item:
            return
        idx = self.model.indexFromItem(target_item)
        if idx.isValid():
            self.tree.setCurrentIndex(idx)
            self.tree.scrollTo(idx)

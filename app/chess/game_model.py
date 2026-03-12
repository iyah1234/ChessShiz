from __future__ import annotations

import io
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Tuple

import chess
import chess.pgn
from PySide6.QtCore import QObject, Signal


class PositionSource(Enum):
    MAINLINE = "mainline"
    VARIATION = "variation"


@dataclass
class MoveNode:
    move: Optional[chess.Move]
    san: Optional[str]
    parent: Optional["MoveNode"]
    children: List["MoveNode"] = field(default_factory=list)
    is_mainline: bool = False
    board_fen: str = ""
    comment: str = ""
    nags: List[int] = field(default_factory=list)
    uid: str = field(default_factory=lambda: str(uuid.uuid4()))


@dataclass
class PositionState:
    board: chess.Board
    last_move: Optional[chess.Move]
    mainline_index: int
    current_source: PositionSource
    current_node: MoveNode


class GameModel(QObject):
    positionChanged = Signal(object)  # PositionState
    moveTreeUpdated = Signal(object)  # MoveNode root
    mainlineIndexChanged = Signal(int)

    def __init__(self) -> None:
        super().__init__()
        self.root: MoveNode = MoveNode(None, None, None, [], True, chess.STARTING_FEN)
        self.mainline: List[MoveNode] = [self.root]
        self.mainline_index: int = 0
        self.current_node: MoveNode = self.root
        self.current_source: PositionSource = PositionSource.MAINLINE
        self.navigate_variation_mode: bool = False
        self.variation_anchor: Optional[MoveNode] = None  # mainline node where a variation branches
        self.moveTreeUpdated.emit(self.root)
        self._emit_position()

    # Public API ---------------------------------------------------------
    def reset(self, fen: str = chess.STARTING_FEN) -> None:
        board = chess.Board(fen)
        self.root = MoveNode(None, None, None, [], True, board.fen())
        self.mainline = [self.root]
        self.mainline_index = 0
        self.current_node = self.root
        self.current_source = PositionSource.MAINLINE
        self.navigate_variation_mode = False
        self.variation_anchor = None
        self.moveTreeUpdated.emit(self.root)
        self._emit_position()

    def set_fen(self, fen: str) -> Optional[str]:
        try:
            board = chess.Board(fen)
        except ValueError as exc:
            return str(exc)
        self.reset(board.fen())
        return None

    def load_pgn(self, text: str) -> Optional[str]:
        try:
            game = chess.pgn.read_game(io.StringIO(text))
        except Exception as exc:  # pragma: no cover - pgn parsing errors
            return f"Could not parse PGN: {exc}"
        if game is None:
            return "No PGN game found."

        board = game.board()
        self.root = MoveNode(None, None, None, [], True, board.fen())
        self.mainline = [self.root]
        self.mainline_index = 0
        self.current_node = self.root
        self.current_source = PositionSource.MAINLINE
        self.navigate_variation_mode = False
        self.variation_anchor = None

        self._build_nodes(self.root, game, board, is_mainline_path=True)
        self.moveTreeUpdated.emit(self.root)
        self._emit_position()
        return None

    def play_move(self, move: chess.Move) -> bool:
        base_node = self.current_node if self.navigate_variation_mode else self.mainline[self.mainline_index]
        base_board = chess.Board(base_node.board_fen)
        if move not in base_board.legal_moves:
            return False
        san = base_board.san(move)
        base_board.push(move)
        target = self._find_child(base_node, move)
        if target:
            self.current_node = target
            if target.is_mainline:
                self.current_source = PositionSource.MAINLINE
                self.mainline_index = self.mainline.index(target)
                self.mainlineIndexChanged.emit(self.mainline_index)
                self._exit_variation_mode()
            else:
                self.current_source = PositionSource.VARIATION
                self._enter_variation_mode(self.current_node)
        else:
            new_node = MoveNode(
                move=move,
                san=san,
                parent=base_node,
                children=[],
                is_mainline=False,
                board_fen=base_board.fen(),
            )
            base_node.children.append(new_node)
            self.current_node = new_node
            self.current_source = PositionSource.VARIATION
            self._enter_variation_mode(self.current_node)
        self.moveTreeUpdated.emit(self.root)
        self._emit_position()
        return True

    def set_mainline_index(self, index: int) -> None:
        clamped = max(0, min(index, len(self.mainline) - 1))
        self.mainline_index = clamped
        self.current_node = self.mainline[self.mainline_index]
        self.current_source = PositionSource.MAINLINE
        self._exit_variation_mode()
        self.mainlineIndexChanged.emit(self.mainline_index)
        self._emit_position()

    def step_mainline(self, delta: int) -> None:
        self.set_mainline_index(self.mainline_index + delta)

    def step(self, delta: int) -> None:
        if self.navigate_variation_mode and self.current_source == PositionSource.VARIATION:
            if self._step_variation(delta):
                return
        if self.navigate_variation_mode and self.current_source == PositionSource.MAINLINE and self.variation_anchor:
            anchor = self.variation_anchor
            if delta > 0 and self.current_node is anchor:
                child = self._first_variation_child(anchor)
                if child:
                    self.current_node = child
                    self.current_source = PositionSource.VARIATION
                    self._emit_position()
                    return
            if delta < 0 and self.current_node is anchor:
                self._exit_variation_mode()
                self.step_mainline(delta)
                return
        self.step_mainline(delta)

    def goto_start(self) -> None:
        self.set_mainline_index(0)

    def goto_end(self) -> None:
        self.set_mainline_index(len(self.mainline) - 1)

    def select_node(self, node: MoveNode, follow_variation: bool = False) -> None:
        self.current_node = node
        if node.is_mainline:
            self.mainline_index = self.mainline.index(node)
            self.current_source = PositionSource.MAINLINE
            self._exit_variation_mode()
            self.mainlineIndexChanged.emit(self.mainline_index)
        else:
            self.current_source = PositionSource.VARIATION
            if follow_variation:
                self._enter_variation_mode(node)
        self._emit_position()

    def toggle_variation_navigation(self, enabled: bool) -> None:
        self.navigate_variation_mode = enabled
        if not enabled:
            self.variation_anchor = None

    def export_pgn(self) -> str:
        game = chess.pgn.Game()
        root_board = chess.Board(self.root.board_fen)
        if self.root.board_fen != chess.STARTING_FEN:
            game.setup(root_board)
            game.headers["FEN"] = root_board.board_fen()
        self._append_variations(game, self.root)
        exporter = chess.pgn.StringExporter(headers=True, variations=True, comments=True)
        return game.accept(exporter)

    # Helpers ------------------------------------------------------------
    def current_board(self) -> chess.Board:
        return chess.Board(self.current_node.board_fen)

    def current_fen(self) -> str:
        return self.current_node.board_fen

    def _find_child(self, node: MoveNode, move: chess.Move) -> Optional[MoveNode]:
        for child in node.children:
            if child.move == move:
                return child
        return None

    def _build_nodes(self, parent_node: MoveNode, game_node: chess.pgn.ChildNode, board: chess.Board, is_mainline_path: bool) -> None:
        for idx, child in enumerate(game_node.variations):
            move = child.move
            san = board.san(move)
            board.push(move)
            child_is_mainline = is_mainline_path and idx == 0
            new_node = MoveNode(
                move=move,
                san=san,
                parent=parent_node,
                children=[],
                is_mainline=child_is_mainline,
                board_fen=board.fen(),
                comment=child.comment or "",
                nags=list(child.nags),
            )
            parent_node.children.append(new_node)
            if child_is_mainline:
                self.mainline.append(new_node)
            self._build_nodes(new_node, child, board, child_is_mainline)
            board.pop()

    def _append_variations(self, game_node: chess.pgn.ChildNode, model_node: MoveNode) -> None:
        for child in model_node.children:
            new_child = game_node.add_variation(child.move, comment=child.comment, nags=set(child.nags))
            self._append_variations(new_child, child)

    def _step_variation(self, delta: int) -> bool:
        if delta > 0 and self.current_node.children:
            self.current_node = self.current_node.children[0]
            self.current_source = PositionSource.VARIATION if not self.current_node.is_mainline else PositionSource.MAINLINE
            if self.current_node.is_mainline:
                self.mainline_index = self.mainline.index(self.current_node)
                self.mainlineIndexChanged.emit(self.mainline_index)
            self._emit_position()
            return True
        if delta < 0 and self.current_node.parent:
            self.current_node = self.current_node.parent
            self.current_source = PositionSource.VARIATION if not self.current_node.is_mainline else PositionSource.MAINLINE
            if self.current_node.is_mainline:
                self.mainline_index = self.mainline.index(self.current_node)
                self.mainlineIndexChanged.emit(self.mainline_index)
            self._emit_position()
            return True
        return False

    def _mainline_ancestor(self, node: MoveNode) -> Optional[MoveNode]:
        cur = node.parent
        while cur:
            if cur.is_mainline:
                return cur
            cur = cur.parent
        return None

    def _enter_variation_mode(self, node: MoveNode) -> None:
        self.navigate_variation_mode = True
        self.variation_anchor = self._mainline_ancestor(node)

    def _exit_variation_mode(self) -> None:
        self.navigate_variation_mode = False
        self.variation_anchor = None

    def _first_variation_child(self, node: MoveNode) -> Optional[MoveNode]:
        for child in node.children:
            if not child.is_mainline:
                return child
        return None

    def _emit_position(self) -> None:
        state = PositionState(
            board=self.current_board(),
            last_move=self.current_node.move,
            mainline_index=self.mainline_index,
            current_source=self.current_source,
            current_node=self.current_node,
        )
        self.positionChanged.emit(state)

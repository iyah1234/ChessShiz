from __future__ import annotations

from pathlib import Path
import math
from typing import Dict, List, Optional, Tuple

import chess
from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QWidget


class BoardWidget(QWidget):
    movePlayed = Signal(object)  # chess.Move

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.board = chess.Board()
        self.last_move: Optional[chess.Move] = None
        self.best_move_arrow: Optional[Tuple[int, int]] = None
        self.eval_move_arrow: Optional[Tuple[int, int]] = None
        self.highlight_squares: List[int] = []
        self.selected_square: Optional[int] = None
        self.legal_targets: List[chess.Move] = []
        self.dragging: bool = False
        self.drag_origin: Optional[int] = None
        self.drag_pos: Optional[QPointF] = None
        self.orientation_white: bool = True
        self.setMouseTracking(True)
        self.setMinimumSize(520, 520)

        self.piece_renderers = self._load_piece_renderers()
        self._piece_cache: dict[tuple[str, int, float], QPixmap] = {}

    # Public API ---------------------------------------------------------
    def set_position(
        self,
        board: chess.Board,
        last_move: Optional[chess.Move] = None,
        best_move_arrow: Optional[chess.Move] = None,
        eval_move_arrow: Optional[chess.Move] = None,
        highlight_squares: Optional[List[int]] = None,
    ) -> None:
        self.board = board.copy()
        self.last_move = last_move
        if best_move_arrow:
            self.best_move_arrow = (best_move_arrow.from_square, best_move_arrow.to_square)
        else:
            self.best_move_arrow = None
        if eval_move_arrow:
            self.eval_move_arrow = (eval_move_arrow.from_square, eval_move_arrow.to_square)
        else:
            self.eval_move_arrow = None
        self.highlight_squares = highlight_squares or []
        self.selected_square = None
        self.legal_targets = []
        self.update()

    def set_analysis_arrows(
        self,
        best_move_arrow: Optional[chess.Move] = None,
        eval_move_arrow: Optional[chess.Move] = None,
    ) -> None:
        if best_move_arrow:
            self.best_move_arrow = (best_move_arrow.from_square, best_move_arrow.to_square)
        else:
            self.best_move_arrow = None
        if eval_move_arrow:
            self.eval_move_arrow = (eval_move_arrow.from_square, eval_move_arrow.to_square)
        else:
            self.eval_move_arrow = None
        self.update()

    def flip(self) -> None:
        self.orientation_white = not self.orientation_white
        self.update()

    # Qt events ----------------------------------------------------------
    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.LeftButton:
            return
        square = self._square_from_point(event.position())
        if square is None:
            return
        piece = self.board.piece_at(square)
        if piece:
            self.selected_square = square
            self.legal_targets = [m for m in self.board.legal_moves if m.from_square == square]
            self.dragging = True
            self.drag_origin = square
            self.drag_pos = event.position()
        else:
            self.selected_square = None
            self.legal_targets = []
        self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self.dragging:
            self.drag_pos = event.position()
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.LeftButton:
            return
        target_square = self._square_from_point(event.position())
        if self.dragging and self.drag_origin is not None and target_square is not None:
            self._attempt_move(self.drag_origin, target_square)
        elif self.selected_square is not None and target_square is not None:
            if target_square == self.selected_square:
                self.selected_square = None
                self.legal_targets = []
            else:
                self._attempt_move(self.selected_square, target_square)
        self.dragging = False
        self.drag_origin = None
        self.drag_pos = None
        self.update()

    # Painting -----------------------------------------------------------
    def paintEvent(self, _) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect, square_size, origin = self._board_rect()
        light = QColor(240, 217, 181)
        dark = QColor(181, 136, 99)
        last_move_color = QColor(246, 246, 105, 160)
        highlight_color = QColor(120, 187, 255, 150)

        for rank in range(8):
            for file in range(8):
                board_file, board_rank = self._board_coordinates(file, rank)
                square = chess.square(board_file, board_rank)
                square_rect = QRect(
                    rect.left() + file * square_size,
                    rect.top() + rank * square_size,
                    square_size,
                    square_size,
                )
                painter.fillRect(square_rect, light if (file + rank) % 2 == 0 else dark)
                if self.last_move and (square == self.last_move.from_square or square == self.last_move.to_square):
                    painter.fillRect(square_rect, last_move_color)
                if square in self.highlight_squares or (self.selected_square == square):
                    painter.fillRect(square_rect, highlight_color)
                if self.selected_square is not None:
                    for move in self.legal_targets:
                        if move.to_square == square:
                            painter.setBrush(QColor(30, 30, 30, 150))
                            painter.setPen(Qt.NoPen)
                            center = square_rect.center()
                            radius = square_size * 0.12
                            painter.drawEllipse(center, radius, radius)

        # Draw coordinates
        painter.setPen(QColor(70, 70, 70))
        files = "abcdefgh"
        for idx in range(8):
            file_label = files[idx] if self.orientation_white else files[::-1][idx]
            rank_label = str(8 - idx) if self.orientation_white else str(idx + 1)
            # bottom files
            file_x = rect.left() + idx * square_size + square_size // 2
            painter.drawText(file_x - 4, rect.bottom() + 16, file_label)
            # left ranks
            rank_y = rect.top() + idx * square_size + square_size // 2
            painter.drawText(rect.left() - 18, rank_y + 5, rank_label)

        # Pieces
        for square, piece in self.board.piece_map().items():
            if self.dragging and square == self.drag_origin:
                continue
            square_rect = self._square_rect(rect, square_size, square)
            pix = self._piece_pixmap(piece.symbol(), square_size)
            if pix:
                painter.drawPixmap(square_rect, pix)

        # Dragging piece overlay
        if self.dragging and self.drag_origin is not None and self.drag_pos is not None:
            pix = self._piece_pixmap(self.board.piece_at(self.drag_origin).symbol(), square_size)
            if pix:
                painter.drawPixmap(
                    QRect(self.drag_pos.x() - square_size / 2, self.drag_pos.y() - square_size / 2, square_size, square_size),
                    pix,
                )

        # Candidate line arrow (blue)
        if self.eval_move_arrow:
            self._draw_arrow(
                painter,
                rect,
                square_size,
                self.eval_move_arrow[0],
                self.eval_move_arrow[1],
                QColor(50, 140, 255, 205),
            )

        # Best move arrow (green)
        if self.best_move_arrow:
            self._draw_arrow(
                painter,
                rect,
                square_size,
                self.best_move_arrow[0],
                self.best_move_arrow[1],
                QColor(0, 170, 90, 210),
            )

    # Helpers ------------------------------------------------------------
    def _board_rect(self) -> Tuple[QRect, int, QPoint]:
        margin = 28
        size = min(self.width() - margin * 2, self.height() - margin * 2)
        size = max(size, 10)
        top_left = QPoint((self.width() - size) // 2, (self.height() - size) // 2)
        return QRect(top_left, QSize(size, size)), size // 8, top_left

    def _board_coordinates(self, file: int, rank: int) -> Tuple[int, int]:
        if self.orientation_white:
            return file, 7 - rank
        return 7 - file, rank

    def _screen_coordinates(self, square: int) -> Tuple[int, int]:
        file = chess.square_file(square)
        rank = chess.square_rank(square)
        if self.orientation_white:
            return file, 7 - rank
        return 7 - file, rank

    def _square_from_point(self, point: QPointF) -> Optional[int]:
        rect, square_size, _ = self._board_rect()
        if not rect.contains(point.toPoint()):
            return None
        file = int((point.x() - rect.left()) // square_size)
        rank = int((point.y() - rect.top()) // square_size)
        board_file, board_rank = self._board_coordinates(file, rank)
        return chess.square(board_file, board_rank)

    def _square_rect(self, rect: QRect, square_size: int, square: int) -> QRect:
        file, rank = self._screen_coordinates(square)
        x = rect.left() + file * square_size
        y = rect.top() + rank * square_size
        return QRect(x, y, square_size, square_size)

    def _attempt_move(self, from_sq: int, to_sq: int) -> None:
        candidates = [m for m in self.board.legal_moves if m.from_square == from_sq and m.to_square == to_sq]
        move = None
        if not candidates:
            return
        if len(candidates) == 1:
            move = candidates[0]
        else:
            # Promotion: default to queen if multiple choices
            for m in candidates:
                if m.promotion == chess.QUEEN:
                    move = m
                    break
            move = move or candidates[0]
        self.movePlayed.emit(move)

    def _load_piece_renderers(self) -> Dict[str, QSvgRenderer]:
        renderers: Dict[str, QSvgRenderer] = {}
        base = Path(__file__).resolve().parent.parent / "assets" / "pieces"
        mapping = {
            "P": "w_pawn.svg",
            "N": "w_knight.svg",
            "B": "w_bishop.svg",
            "R": "w_rook.svg",
            "Q": "w_queen.svg",
            "K": "w_king.svg",
            "p": "b_pawn.svg",
            "n": "b_knight.svg",
            "b": "b_bishop.svg",
            "r": "b_rook.svg",
            "q": "b_queen.svg",
            "k": "b_king.svg",
        }
        for key, filename in mapping.items():
            path = base / filename
            if path.exists():
                renderers[key] = QSvgRenderer(str(path))
        return renderers

    def _piece_pixmap(self, symbol: str, square_size: int) -> Optional[QPixmap]:
        renderer = self.piece_renderers.get(symbol)
        if not renderer:
            return None

        device_ratio = self.devicePixelRatioF()
        cache_key = (symbol, square_size, device_ratio)
        if cache_key in self._piece_cache:
            return self._piece_cache[cache_key]

        target_px = max(1, int(math.ceil(square_size * device_ratio)))
        pixmap = QPixmap(target_px, target_px)
        pixmap.fill(Qt.transparent)

        painter = QPainter(pixmap)
        renderer.render(painter, QRectF(0, 0, target_px, target_px))
        painter.end()

        pixmap.setDevicePixelRatio(device_ratio)
        self._piece_cache[cache_key] = pixmap
        return pixmap

    def _draw_arrow(
        self,
        painter: QPainter,
        rect: QRect,
        square_size: int,
        from_sq: int,
        to_sq: int,
        color: QColor,
    ) -> None:
        start_rect = self._square_rect(rect, square_size, from_sq)
        end_rect = self._square_rect(rect, square_size, to_sq)
        start = start_rect.center()
        end = end_rect.center()
        path = QPainterPath()
        path.moveTo(start)
        path.lineTo(end)
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QPen(color, max(3, square_size // 14), Qt.SolidLine, Qt.RoundCap))
        painter.drawPath(path)

        # Arrow head
        direction = (end - start)
        length = max(1.0, (direction.x() ** 2 + direction.y() ** 2) ** 0.5)
        ux, uy = direction.x() / length, direction.y() / length
        arrow_size = max(12, square_size // 2)
        left = QPointF(
            end.x() - arrow_size * ux - arrow_size * 0.35 * uy,
            end.y() - arrow_size * uy + arrow_size * 0.35 * ux,
        )
        right = QPointF(
            end.x() - arrow_size * ux + arrow_size * 0.35 * uy,
            end.y() - arrow_size * uy - arrow_size * 0.35 * ux,
        )
        painter.setBrush(color)
        painter.drawPolygon(QPolygonF([end, left, right]))
        painter.restore()

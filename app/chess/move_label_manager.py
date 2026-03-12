from __future__ import annotations

import math
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import chess
import chess.engine
from PySide6.QtCore import QObject, QThread, Qt, Signal, Slot

from .engine_manager import EngineSettings, _default_stockfish_path, _is_script_launcher

LABEL_ANALYSIS_TIME = 0.25
LABEL_ANALYSIS_DEPTH = 12
WIN_PCT_SCALE = 0.00368208
EP_BEST_MAX = 0.002
EP_EXCELLENT_MAX = 0.02
EP_GOOD_MAX = 0.05
EP_INACCURACY_MAX = 0.10
EP_MISTAKE_MAX = 0.20
MATE_SCORE_CP = 32000


@dataclass
class MoveLabelResult:
    node_uid: str
    fen: str
    move_uci: str
    best_move_uci: Optional[str]
    label: str
    is_best: bool
    loss_cp: Optional[int]
    best_cp: Optional[int]
    played_cp: Optional[int]
    ep_loss: Optional[float]
    move_accuracy: float


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _score_to_cp_or_mate(pov_score: Optional[chess.engine.PovScore]) -> Tuple[Optional[int], Optional[int]]:
    if pov_score is None:
        return None, None
    mate = None
    try:
        mate = pov_score.mate()
    except Exception:
        mate = None
    cp = None
    if mate is None:
        try:
            cp_raw = pov_score.score()
            if cp_raw is not None:
                cp = int(cp_raw)
        except Exception:
            cp = None
    return cp, mate


def _win_pct_from_score(cp: Optional[int], mate: Optional[int]) -> float:
    if mate is not None:
        return 100.0 if mate > 0 else 0.0
    if cp is None:
        return 50.0
    win = 50.0 + 50.0 * (2 * (1.0 / (1.0 + math.exp(-WIN_PCT_SCALE * cp))) - 1.0)
    return _clamp(win, 0.0, 100.0)


def _wdl_to_tuple(wdl_obj: object) -> Optional[Tuple[int, int, int]]:
    if wdl_obj is None:
        return None
    try:
        return (int(wdl_obj[0]), int(wdl_obj[1]), int(wdl_obj[2]))  # type: ignore[index]
    except Exception:
        pass
    try:
        return (
            int(getattr(wdl_obj, "wins")),
            int(getattr(wdl_obj, "draws")),
            int(getattr(wdl_obj, "losses")),
        )
    except Exception:
        return None


def _pov_score(score_raw: object, player_color: chess.Color) -> Optional[chess.engine.PovScore]:
    if score_raw is None:
        return None
    try:
        return score_raw.pov(player_color)  # type: ignore[attr-defined]
    except Exception:
        try:
            return chess.engine.PovScore(score_raw, player_color)  # type: ignore[arg-type]
        except Exception:
            return None


def _ep_from_info(info: Dict[str, object], board: chess.Board, player_color: chess.Color) -> Tuple[float, Dict[str, object]]:
    meta: Dict[str, object] = {}
    score_raw = info.get("score")
    pov = _pov_score(score_raw, player_color)
    cp, mate = _score_to_cp_or_mate(pov)
    win_pct = _win_pct_from_score(cp, mate)
    meta.update({"cp": cp, "mate": mate, "win_pct": win_pct, "pov_score": pov})

    wdl = _wdl_to_tuple(info.get("wdl"))
    if wdl:
        w, d, l = wdl
        if player_color != board.turn:
            w, l = l, w
        denom = w + d + l
        if denom > 0:
            ep = (w + 0.5 * d) / denom
            meta["wdl"] = (w, d, l)
            return ep, meta

    return win_pct / 100.0, meta


def _label_from_ep_loss(ep_loss: float, is_best: bool) -> str:
    if is_best or ep_loss <= EP_BEST_MAX:
        return "Best"
    if ep_loss <= EP_EXCELLENT_MAX:
        return "Excellent"
    if ep_loss <= EP_GOOD_MAX:
        return "Good"
    if ep_loss <= EP_INACCURACY_MAX:
        return "Inaccuracy"
    if ep_loss <= EP_MISTAKE_MAX:
        return "Mistake"
    return "Blunder"


def _move_accuracy_from_label(label: str) -> float:
    score_map = {
        "Best": 100.0,
        "Excellent": 95.0,
        "Good": 85.0,
        "Inaccuracy": 70.0,
        "Mistake": 45.0,
        "Blunder": 20.0,
    }
    return _clamp(float(score_map.get(label, 50.0)), 0.0, 100.0)


def _normalize_infos(info_obj: object) -> List[Dict[str, object]]:
    infos = info_obj if isinstance(info_obj, list) else [info_obj]
    normalized = [info for info in infos if isinstance(info, dict)]
    return sorted(normalized, key=lambda d: int(d.get("multipv", 1)))


def _best_move_from_infos(infos: List[Dict[str, object]]) -> Optional[chess.Move]:
    if not infos:
        return None
    pv = infos[0].get("pv")
    if isinstance(pv, list) and pv:
        return pv[0]
    return None


class MoveLabelWorker(QObject):
    labelReady = Signal(int, object)  # request_id, MoveLabelResult
    labelError = Signal(str)

    def __init__(self, settings: EngineSettings) -> None:
        super().__init__()
        self.settings = settings
        self.engine: Optional[chess.engine.SimpleEngine] = None

    @Slot(object)
    def update_settings(self, settings: EngineSettings) -> None:
        self.settings = settings
        self._restart_engine()

    @Slot()
    def start_engine(self) -> None:
        self._restart_engine()

    @Slot()
    def shutdown(self) -> None:
        if self.engine:
            try:
                self.engine.quit()
            except Exception:
                pass
            self.engine = None

    @Slot(int, str, str, str)
    def classify_move(self, request_id: int, node_uid: str, fen: str, move_uci: str) -> None:
        try:
            board_before = chess.Board(fen)
            move = chess.Move.from_uci(move_uci)
        except Exception as exc:
            self.labelError.emit(f"Label parse error: {exc}")
            return

        if move not in board_before.legal_moves:
            result = MoveLabelResult(
                node_uid=node_uid,
                fen=fen,
                move_uci=move_uci,
                best_move_uci=None,
                label="Illegal",
                is_best=False,
                loss_cp=None,
                best_cp=None,
                played_cp=None,
                ep_loss=None,
                move_accuracy=0.0,
            )
            self.labelReady.emit(request_id, result)
            return

        if not self._ensure_engine():
            self.labelError.emit("Stockfish path is not configured or invalid.")
            return

        try:
            limit = chess.engine.Limit(time=LABEL_ANALYSIS_TIME, depth=LABEL_ANALYSIS_DEPTH)
            player_color = board_before.turn

            try:
                self.engine.configure({"Clear Hash": True})
            except Exception:
                pass

            infos_before = _normalize_infos(self.engine.analyse(board_before, limit=limit, multipv=2))
            best_move = _best_move_from_infos(infos_before)
            best_info_before = infos_before[0] if infos_before else {}
            _, best_meta_before = _ep_from_info(best_info_before, board_before, player_color)

            board_played = board_before.copy(stack=False)
            board_played.push(move)
            infos_played = _normalize_infos(self.engine.analyse(board_played, limit=limit, multipv=1))
            played_info = infos_played[0] if infos_played else {}
            ep_after_played, played_meta = _ep_from_info(played_info, board_played, player_color)

            ep_after_best = ep_after_played
            best_meta_after = played_meta
            if best_move:
                board_best = board_before.copy(stack=False)
                board_best.push(best_move)
                infos_best = _normalize_infos(self.engine.analyse(board_best, limit=limit, multipv=1))
                best_info = infos_best[0] if infos_best else {}
                ep_after_best, best_meta_after = _ep_from_info(best_info, board_best, player_color)

            is_best = best_move is not None and move == best_move
            ep_loss = max(0.0, ep_after_best - ep_after_played)
            label = _label_from_ep_loss(ep_loss, is_best)
            move_accuracy = _move_accuracy_from_label(label)

            best_cp = best_meta_after.get("cp")
            played_cp = played_meta.get("cp")
            loss_cp: Optional[int] = None
            if isinstance(best_cp, int) and isinstance(played_cp, int):
                loss_cp = max(0, best_cp - played_cp)

            result = MoveLabelResult(
                node_uid=node_uid,
                fen=fen,
                move_uci=move_uci,
                best_move_uci=best_move.uci() if best_move else None,
                label=label,
                is_best=is_best,
                loss_cp=loss_cp,
                best_cp=int(best_cp) if isinstance(best_cp, int) else None,
                played_cp=int(played_cp) if isinstance(played_cp, int) else None,
                ep_loss=ep_loss,
                move_accuracy=move_accuracy,
            )
            self.labelReady.emit(request_id, result)
        except Exception as exc:
            self.engine = None
            self.labelError.emit(str(exc))

    # Internal helpers ---------------------------------------------------
    def _resolve_engine_path(self) -> Optional[str]:
        configured = self.settings.engine_path
        if configured:
            configured_path = Path(configured)
            if configured_path.exists() and configured_path.is_file() and not _is_script_launcher(configured_path):
                return str(configured_path)
        fallback = _default_stockfish_path()
        if fallback and Path(fallback).exists() and not _is_script_launcher(Path(fallback)):
            self.settings.engine_path = fallback
            return fallback
        return None

    def _ensure_engine(self) -> bool:
        if self.engine:
            return True
        engine_path = self._resolve_engine_path()
        if not engine_path:
            return False
        try:
            popen_args = {}
            if os.name == "nt":
                startupinfo = subprocess.STARTUPINFO()
                startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
                popen_args = {
                    "creationflags": subprocess.CREATE_NO_WINDOW,
                    "startupinfo": startupinfo,
                }
            self.engine = chess.engine.SimpleEngine.popen_uci(engine_path, **popen_args)
            self.engine.configure(
                {
                    # Force deterministic-ish move labeling across repeated imports.
                    "Threads": 1,
                    "Hash": min(128, max(16, int(self.settings.hash_size))),
                }
            )
            return True
        except Exception:
            self.engine = None
            return False

    def _restart_engine(self) -> None:
        if self.engine:
            try:
                self.engine.quit()
            except Exception:
                pass
            self.engine = None
        self._ensure_engine()


class MoveLabelManager(QObject):
    labelReady = Signal(object)  # MoveLabelResult
    labelError = Signal(str)

    requestClassify = Signal(int, str, str, str)  # request_id, node_uid, fen, move_uci
    requestSettings = Signal(object)
    requestShutdown = Signal()

    def __init__(self, settings: Optional[EngineSettings] = None) -> None:
        super().__init__()
        self.settings = settings or EngineSettings()
        self.thread = QThread()
        self.worker = MoveLabelWorker(self.settings)
        self.worker.moveToThread(self.thread)

        self.requestClassify.connect(self.worker.classify_move, Qt.QueuedConnection)
        self.requestSettings.connect(self.worker.update_settings, Qt.QueuedConnection)
        self.requestShutdown.connect(self.worker.shutdown, Qt.QueuedConnection)
        self.thread.started.connect(self.worker.start_engine)
        self.worker.labelReady.connect(self._handle_result, Qt.QueuedConnection)
        self.worker.labelError.connect(self._handle_error, Qt.QueuedConnection)
        self.thread.start()

        self.request_id = 0

    def shutdown(self) -> None:
        self.requestShutdown.emit()
        self.thread.quit()
        self.thread.wait(2000)

    def update_settings(self, settings: EngineSettings) -> None:
        self.settings = settings
        self.requestSettings.emit(settings)

    def request(self, node_uid: str, fen: str, move_uci: str) -> None:
        self.request_id += 1
        self.requestClassify.emit(self.request_id, node_uid, fen, move_uci)

    @Slot(int, object)
    def _handle_result(self, request_id: int, result: MoveLabelResult) -> None:
        self.labelReady.emit(result)

    @Slot(str)
    def _handle_error(self, message: str) -> None:
        self.labelError.emit(message)

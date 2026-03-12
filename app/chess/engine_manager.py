from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import chess
import chess.engine
from PySide6.QtCore import QObject, QThread, Signal, Slot, Qt

from .eval_utils import format_score, score_components, score_to_bar_value, to_pov_score

_SCRIPT_LAUNCHER_SUFFIXES = {".bat", ".cmd", ".ps1"}


def _is_script_launcher(path: Path) -> bool:
    return path.suffix.lower() in _SCRIPT_LAUNCHER_SUFFIXES


def _default_stockfish_path() -> Optional[str]:
    env_path = os.environ.get("STOCKFISH_PATH")
    if env_path and Path(env_path).exists():
        return env_path

    module_root = Path(__file__).resolve().parents[2]
    candidates = []

    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.extend(
            [
                Path(meipass) / "stockfish.exe",
                Path(meipass) / "stockfish",
            ]
        )

    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.extend(
            [
                exe_dir / "stockfish.exe",
                exe_dir / "stockfish",
                exe_dir / "_internal" / "stockfish.exe",
                exe_dir / "_internal" / "stockfish",
                exe_dir / "engines" / "stockfish.exe",
                exe_dir / "engines" / "stockfish",
            ]
        )

    candidates.extend(
        [
            module_root / "stockfish.exe",
            module_root / "stockfish",
            Path("/opt/homebrew/bin/stockfish"),
            Path("/usr/local/bin/stockfish"),
        ]
    )

    for name in ("stockfish.exe", "stockfish"):
        path = shutil.which(name)
        if path:
            candidates.append(Path(path))

    for path in candidates:
        if path.exists():
            return str(path)
    return None


class AnalysisMode:
    INFINITE = "infinite"
    LIMITED = "limited"


@dataclass
class EngineSettings:
    engine_path: Optional[str] = _default_stockfish_path()
    threads: int = max(1, os.cpu_count() or 4)
    hash_size: int = 256
    multipv: int = 3
    analysis_mode: str = AnalysisMode.INFINITE
    limited_time: float = 0.5
    infinite_time: float = 8.0


@dataclass
class EngineLine:
    score: Optional[chess.engine.PovScore]
    cp: Optional[int]
    mate: Optional[int]
    depth: Optional[int]
    nodes: Optional[int]
    nps: Optional[int]
    pv_moves: List[chess.Move] = field(default_factory=list)
    pv_san: str = ""
    pv_uci: str = ""
    multipv: int = 1


@dataclass
class EngineResult:
    fen: str
    lines: List[EngineLine]
    best_move: Optional[chess.Move]
    bar_value: float
    display_score: str


class EngineWorker(QObject):
    analysisUpdated = Signal(int, object)  # request_id, EngineResult
    engineCrashed = Signal(str)
    ready = Signal()

    def __init__(self, settings: EngineSettings) -> None:
        super().__init__()
        self.settings = settings
        self.engine: Optional[chess.engine.SimpleEngine] = None
        self.current_analysis = None
        self.analysis_lock = threading.Lock()
        self.active_request_id: Optional[int] = None
        self._last_engine_setup_error: str = ""

    @Slot(object)
    def update_settings(self, settings: EngineSettings) -> None:
        self.settings = settings
        self._restart_engine()

    @Slot()
    def start_engine(self) -> None:
        self._restart_engine()

    @Slot()
    def stop(self) -> None:
        with self.analysis_lock:
            if self.current_analysis:
                try:
                    self.current_analysis.stop()
                except Exception:
                    pass
                self.current_analysis = None

    def prepare_request(self, request_id: int) -> None:
        with self.analysis_lock:
            self.active_request_id = request_id
            if self.current_analysis:
                try:
                    self.current_analysis.stop()
                except Exception:
                    pass

    @Slot()
    def shutdown(self) -> None:
        self.stop()
        if self.engine:
            try:
                self.engine.quit()
            except Exception:
                pass
            self.engine = None

    @Slot(int, str, bool)
    def analyse(self, request_id: int, fen: str, fast: bool = False) -> None:
        with self.analysis_lock:
            # Drop stale queued jobs; only analyze the latest request id.
            if self.active_request_id != request_id:
                return
            self.current_analysis = None

        board = chess.Board(fen)
        limit = self._limit_for_mode(fast)

        last_error = ""
        for attempt in range(2):
            if not self._ensure_engine():
                last_error = self._last_engine_setup_error or "Stockfish path is not configured or invalid."
                break

            lines: Dict[int, EngineLine] = {}
            try:
                if self.active_request_id != request_id:
                    break
                quick_line = self._quick_best_line(board)
                if quick_line and self.active_request_id == request_id:
                    lines[1] = quick_line
                    result = self._result_from_lines(board, fen, lines)
                    self.analysisUpdated.emit(request_id, result)
                if self.active_request_id != request_id:
                    break

                use_multipv = max(3, self.settings.multipv)
                with self.engine.analysis(board, limit=limit, multipv=use_multipv) as analysis:
                    with self.analysis_lock:
                        self.current_analysis = analysis
                    for info in analysis:
                        if self.active_request_id != request_id:
                            break
                        line = self._info_to_line(board, info)
                        if line:
                            lines[line.multipv] = line
                            result = self._result_from_lines(board, fen, lines)
                            self.analysisUpdated.emit(request_id, result)
                    final_info = analysis.wait()
                    if final_info and hasattr(final_info, "get") and self.active_request_id == request_id:
                        line = self._info_to_line(board, final_info)
                        if line:
                            lines[line.multipv] = line
                            result = self._result_from_lines(board, fen, lines)
                            self.analysisUpdated.emit(request_id, result)
                if self.active_request_id == request_id and not lines:
                    result = self._result_from_lines(board, fen, lines)
                    self.analysisUpdated.emit(request_id, result)
                last_error = ""
                break
            except (chess.engine.EngineTerminatedError, FileNotFoundError) as exc:
                last_error = str(exc)
                self._reset_dead_engine()
                if attempt == 0 and self._is_recoverable_engine_error(last_error):
                    continue
                break
            except Exception as exc:  # pragma: no cover - engine edge cases
                last_error = str(exc)
                self._reset_dead_engine()
                if attempt == 0 and self._is_recoverable_engine_error(last_error):
                    continue
                break
            finally:
                with self.analysis_lock:
                    self.current_analysis = None

        if last_error:
            self.engineCrashed.emit(last_error)

    # Internal helpers ---------------------------------------------------
    def _limit_for_mode(self, fast: bool) -> chess.engine.Limit:
        if fast or self.settings.analysis_mode == AnalysisMode.LIMITED:
            return chess.engine.Limit(time=self.settings.limited_time)
        # Keep each analysis burst short so a new move can preempt quickly.
        return chess.engine.Limit(time=min(self.settings.infinite_time, 0.35))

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
                    "Threads": self.settings.threads,
                    "Hash": self.settings.hash_size,
                }
            )
            self._warm_engine()
            self._last_engine_setup_error = ""
            self.ready.emit()
            return True
        except Exception as exc:  # pragma: no cover - engine open failure
            self.engine = None
            self._last_engine_setup_error = str(exc)
            self.engineCrashed.emit(str(exc))
            return False

    def _resolve_engine_path(self) -> Optional[str]:
        configured = self.settings.engine_path
        if configured:
            configured_path = Path(configured)
            if configured_path.exists() and configured_path.is_file() and not _is_script_launcher(configured_path):
                return str(configured_path)
            if configured_path.exists() and _is_script_launcher(configured_path):
                self._last_engine_setup_error = (
                    "Invalid engine path. Select stockfish.exe directly (not .bat/.cmd/.ps1)."
                )
            elif not configured_path.exists():
                self._last_engine_setup_error = f"Engine path does not exist: {configured}"
            else:
                self._last_engine_setup_error = f"Invalid engine path: {configured}"

        fallback = _default_stockfish_path()
        if fallback and Path(fallback).exists() and not _is_script_launcher(Path(fallback)):
            self.settings.engine_path = fallback
            return fallback

        if not self._last_engine_setup_error:
            self._last_engine_setup_error = "Stockfish path is not configured."
        return None

    def _restart_engine(self) -> None:
        if self.engine:
            try:
                self.engine.quit()
            except Exception:
                pass
            self.engine = None
        self._ensure_engine()

    def _reset_dead_engine(self) -> None:
        if self.engine:
            try:
                self.engine.quit()
            except Exception:
                pass
        self.engine = None

    def _is_recoverable_engine_error(self, message: str) -> bool:
        lowered = message.lower()
        recoverable = (
            "event loop dead",
            "event loop is closed",
            "engine process died unexpectedly",
            "engine terminated",
        )
        return any(marker in lowered for marker in recoverable)

    def _quick_best_line(self, board: chess.Board) -> Optional[EngineLine]:
        if not self.engine:
            return None
        try:
            info_mask = getattr(chess.engine, "INFO_SCORE", 0) | getattr(chess.engine, "INFO_PV", 0)
            play = self.engine.play(board, chess.engine.Limit(depth=4), info=info_mask)
        except TypeError:
            play = self.engine.play(board, chess.engine.Limit(depth=4))
        except Exception:
            return None

        move = getattr(play, "move", None)
        if move is None:
            return None
        info = getattr(play, "info", {})
        info = info if isinstance(info, dict) else {}

        score_obj = info.get("score")
        pov_score = to_pov_score(score_obj)
        cp, mate = score_components(pov_score)

        pv = info.get("pv")
        pv_moves = list(pv) if isinstance(pv, list) and pv else [move]
        try:
            san = self._pv_to_san(board, pv_moves)
        except Exception:
            try:
                san = board.san(move)
            except Exception:
                san = move.uci()
        return EngineLine(
            score=pov_score,
            cp=cp,
            mate=mate,
            depth=info.get("depth"),
            nodes=info.get("nodes"),
            nps=info.get("nps"),
            pv_moves=pv_moves,
            pv_san=san,
            pv_uci=" ".join(mv.uci() for mv in pv_moves),
            multipv=1,
        )

    def _warm_engine(self) -> None:
        if not self.engine:
            return
        try:
            self.engine.play(chess.Board(), chess.engine.Limit(depth=1))
        except Exception:
            # Warming is best-effort only.
            pass

    def _info_to_line(self, board: chess.Board, info: object) -> Optional[EngineLine]:
        if not hasattr(info, "get"):
            return None
        pv = info.get("pv")
        if not pv:
            return None
        depth = info.get("depth")
        nodes = info.get("nodes")
        nps = info.get("nps")
        score_obj = info.get("score")
        pov_score = to_pov_score(score_obj)
        cp, mate = score_components(pov_score)
        pv_san = self._pv_to_san(board, pv)
        pv_uci = " ".join(move.uci() for move in pv)
        multipv = info.get("multipv", 1)
        return EngineLine(
            score=pov_score,
            cp=cp,
            mate=mate,
            depth=depth,
            nodes=nodes,
            nps=nps,
            pv_moves=list(pv),
            pv_san=pv_san,
            pv_uci=pv_uci,
            multipv=multipv,
        )

    def _pv_to_san(self, board: chess.Board, pv: List[chess.Move]) -> str:
        tmp = board.copy()
        sans: List[str] = []
        for move in pv:
            sans.append(tmp.san(move))
            tmp.push(move)
        return " ".join(sans)

    def _result_from_lines(self, board: chess.Board, fen: str, lines: Dict[int, EngineLine]) -> EngineResult:
        ordered = [lines[k] for k in sorted(lines.keys())]
        best_move = ordered[0].pv_moves[0] if ordered and ordered[0].pv_moves else None
        if ordered:
            score = ordered[0].score
            bar_value = score_to_bar_value(score)
            display_score = format_score(score)
        else:
            bar_value, display_score = self._terminal_eval(board)
        return EngineResult(
            fen=fen,
            lines=ordered,
            best_move=best_move,
            bar_value=bar_value,
            display_score=display_score,
        )

    def _terminal_eval(self, board: chess.Board) -> tuple[float, str]:
        if board.is_checkmate():
            white_wins = board.turn == chess.BLACK
            return (1.0, "+M0") if white_wins else (0.0, "-M0")
        if (
            board.is_stalemate()
            or board.is_insufficient_material()
            or board.is_seventyfive_moves()
            or board.is_fivefold_repetition()
        ):
            return 0.5, "0.00"
        return 0.5, "-"


class EngineManager(QObject):
    analysisReady = Signal(object)  # EngineResult
    engineError = Signal(str)
    statusChanged = Signal(str)

    requestAnalysis = Signal(int, str, bool)  # request_id, fen, fast
    requestStop = Signal()
    requestSettings = Signal(object)
    requestShutdown = Signal()

    def __init__(self, settings: Optional[EngineSettings] = None) -> None:
        super().__init__()
        self.settings = settings or EngineSettings()
        self.thread = QThread()
        self.worker = EngineWorker(self.settings)
        self.worker.moveToThread(self.thread)

        self.requestAnalysis.connect(self.worker.analyse, Qt.QueuedConnection)
        self.requestStop.connect(self.worker.stop, Qt.QueuedConnection)
        self.requestSettings.connect(self.worker.update_settings, Qt.QueuedConnection)
        self.requestShutdown.connect(self.worker.shutdown, Qt.QueuedConnection)
        self.thread.started.connect(self.worker.start_engine)
        self.worker.analysisUpdated.connect(self._handle_result, Qt.QueuedConnection)
        self.worker.engineCrashed.connect(self._handle_engine_error, Qt.QueuedConnection)
        self.thread.start()

        self.last_results: Dict[str, EngineResult] = {}
        self.request_id = 0

    def shutdown(self) -> None:
        self.requestShutdown.emit()
        self.thread.quit()
        self.thread.wait(2000)

    def update_settings(self, settings: EngineSettings) -> None:
        self.settings = settings
        self.requestSettings.emit(settings)

    def request(self, board: chess.Board, fast: bool = False) -> None:
        self.request_id += 1
        fen = board.fen()
        # Mark newest request id immediately so stale queued jobs self-cancel.
        self.worker.prepare_request(self.request_id)
        self.requestAnalysis.emit(self.request_id, fen, fast)
        if fen in self.last_results:
            self.analysisReady.emit(self.last_results[fen])

    def stop(self) -> None:
        self.worker.stop()

    # Slots --------------------------------------------------------------
    @Slot(int, object)
    def _handle_result(self, request_id: int, result: EngineResult) -> None:
        self.last_results[result.fen] = result
        self.analysisReady.emit(result)

    @Slot(str)
    def _handle_engine_error(self, message: str) -> None:
        self.engineError.emit(message)
        self.statusChanged.emit("Engine unavailable: " + message)

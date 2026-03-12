from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
RELAUNCH_ENV = "CHESSAPP_VENV_RELAUNCH"


def _without_project_root() -> list[str]:
    def keep(entry: str) -> bool:
        try:
            return Path(entry).resolve() != PROJECT_ROOT
        except Exception:
            return True

    return [entry for entry in sys.path if keep(entry)]


def _project_python() -> Path | None:
    candidates = []
    if os.name == "nt":
        candidates.append(PROJECT_ROOT / ".venv" / "Scripts" / "python.exe")
    else:
        candidates.append(PROJECT_ROOT / ".venv" / "bin" / "python")
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _restart_with_project_python() -> None:
    if getattr(sys, "frozen", False):
        return
    if os.environ.get(RELAUNCH_ENV) == "1":
        return
    python_exe = _project_python()
    if not python_exe:
        return
    env = os.environ.copy()
    env[RELAUNCH_ENV] = "1"
    completed = subprocess.run([str(python_exe), str(Path(__file__).resolve()), *sys.argv[1:]], env=env)
    raise SystemExit(completed.returncode)


def _missing_chess_message() -> str:
    python_exe = _project_python()
    if python_exe:
        return (
            "Could not import the 'chess' package with the current interpreter.\n"
            f"Run this project with: {python_exe}"
        )
    return (
        "Could not import the 'chess' package.\n"
        "Install the project dependencies or run the packaged ChessApp.exe instead."
    )


def _preload_python_chess() -> None:
    if getattr(sys, "frozen", False):
        return
    original_path = list(sys.path)
    try:
        sys.path = _without_project_root()
        try:
            import chess  # noqa: F401
            import chess.engine  # noqa: F401
            import chess.pgn  # noqa: F401
        except ModuleNotFoundError as exc:
            if exc.name and exc.name.startswith("chess"):
                _restart_with_project_python()
                raise SystemExit(_missing_chess_message()) from exc
            raise
    finally:
        sys.path = original_path


def _runtime_roots() -> list[Path]:
    roots: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        roots.append(Path(meipass))
    if getattr(sys, "frozen", False):
        roots.append(Path(sys.executable).resolve().parent)
    roots.append(PROJECT_ROOT)
    return roots


def _set_bundled_stockfish_path() -> None:
    if os.environ.get("STOCKFISH_PATH"):
        return
    for root in _runtime_roots():
        for name in ("stockfish.exe", "stockfish"):
            candidate = root / name
            if candidate.exists():
                os.environ["STOCKFISH_PATH"] = str(candidate)
                return


_set_bundled_stockfish_path()
_preload_python_chess()

from app.main import main


if __name__ == "__main__":
    main()

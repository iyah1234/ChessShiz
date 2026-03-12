from __future__ import annotations

import math
from typing import Optional, Tuple

import chess
import chess.engine


def to_pov_score(score: Optional[object]) -> Optional[chess.engine.PovScore]:
    """Normalize raw engine score objects to a white POV score."""
    if score is None:
        return None
    try:
        return score.pov(chess.WHITE)  # type: ignore[attr-defined]
    except Exception:
        try:
            return chess.engine.PovScore(score, chess.WHITE)  # type: ignore[arg-type]
        except Exception:
            return None


def score_components(score: Optional[object]) -> Tuple[Optional[int], Optional[int]]:
    """Return centipawn score (white POV) and mate score."""
    pov_score = to_pov_score(score)
    if pov_score is None:
        return None, None
    mate = None
    try:
        mate = pov_score.mate()
    except Exception:
        try:
            rel = getattr(pov_score, "relative", None)
            if rel is not None and hasattr(rel, "mate"):
                mate = rel.mate()
        except Exception:
            mate = None
    cp = None
    if mate is None:
        try:
            cp = pov_score.score()
        except Exception:
            try:
                rel = getattr(pov_score, "relative", None)
                if rel is not None and hasattr(rel, "score"):
                    cp = rel.score()
            except Exception:
                cp = None
    return cp, mate


def cp_to_bar_value(cp: float) -> float:
    """Map centipawns to a smooth 0-1 value using a tanh curve."""
    return 0.5 + 0.5 * math.tanh(cp / 600.0)


def mate_to_bar_value(mate: int) -> float:
    """Map mate score (plies) to a strong near-extreme bar value."""
    distance = max(1, abs(int(mate)))
    # Keep mate evaluations visually decisive on the bar.
    # Mate in 1 -> ~1.00 / 0.00, longer mates remain near the edges.
    edge = 0.80 + 0.20 * math.exp(-(distance - 1) / 3.0)
    return edge if mate > 0 else (1.0 - edge)


def score_to_bar_value(score: Optional[object]) -> float:
    cp, mate = score_components(score)
    if mate is not None:
        return mate_to_bar_value(mate)
    if cp is None:
        return 0.5
    return cp_to_bar_value(cp)


def format_score(score: Optional[object]) -> str:
    """Human-friendly score string (white POV)."""
    cp, mate = score_components(score)
    if mate is not None:
        sign = "+" if mate > 0 else "-"
        return f"{sign}M{abs(mate)}"
    if cp is None:
        return "-"
    return f"{cp/100:.2f}"

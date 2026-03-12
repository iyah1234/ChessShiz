from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

from PySide6.QtCore import QObject, QUrl
from PySide6.QtMultimedia import QSoundEffect


class SoundManager(QObject):
    """Small helper to load and play UI sounds."""

    def __init__(self, parent: Optional[QObject] = None, base_path: Optional[Path] = None) -> None:
        super().__init__(parent)
        self._base = Path(base_path) if base_path else Path(__file__).resolve().parent.parent / "assets" / "sounds"
        self._effects: Dict[str, QSoundEffect] = {}
        self._volume = 0.6
        self.enabled = True
        self._load_defaults()

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled

    def set_volume(self, volume: float) -> None:
        clamped = max(0.0, min(1.0, volume))
        self._volume = clamped
        for effect in self._effects.values():
            effect.setVolume(self._volume)

    def play_move(self, *, capture: bool = False, check: bool = False) -> None:
        if capture:
            self._play("capture")
        elif check:
            self._play("check")
        else:
            self._play("move")

    def play_error(self) -> None:
        self._play("error")

    # Internal helpers -------------------------------------------------
    def _load_defaults(self) -> None:
        mapping = {
            # Prefer WAV first; some Qt builds lack OGG codecs.
            "move": ["move.wav", "move.ogg"],
            "capture": ["capture.wav", "capture.ogg"],
            "check": ["check.wav", "check.ogg"],
            "error": ["error.wav", "error.ogg"],
        }
        for key, filename in mapping.items():
            self._load(key, filename)

    def _load(self, key: str, filenames) -> None:
        candidates = filenames if isinstance(filenames, (list, tuple)) else [filenames]
        path = None
        for name in candidates:
            candidate = self._base / name
            if candidate.exists():
                path = candidate
                break
        if not path:
            return
        effect = QSoundEffect(self)
        effect.setSource(QUrl.fromLocalFile(str(path)))
        effect.setLoopCount(1)
        effect.setVolume(self._volume)
        # If the backend cannot decode the file, skip registering to avoid spam logs.
        if effect.status() == QSoundEffect.Error:
            return
        self._effects[key] = effect

    def _play(self, key: str) -> None:
        if not self.enabled:
            return
        effect = self._effects.get(key)
        if not effect:
            return
        if effect.isPlaying():
            effect.stop()
        effect.play()

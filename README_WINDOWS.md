# ChessGameReview Windows Build

This folder contains everything needed to build a shareable Windows executable with PyInstaller.

## Prerequisites (on Windows)
- Python 3.10 or 3.11 installed and on PATH
- Stockfish binary for Windows (download from official site)
- PowerShell

## Files
- app_win.spec : PyInstaller spec tuned for Windows
- build_win.ps1 : one-shot build script
- requirements_win.txt : Python deps
- run_app.py : launcher used by PyInstaller

## Quick build
1. Put `stockfish.exe` in this same folder, or pass its path to the build script.
2. Open PowerShell in this folder and run:
   ```powershell
   ./build_win.ps1
   ```
3. The unpacked app will be in `dist/ChessApp/`.
4. A shareable archive will also be created at `dist/ChessApp-Windows.zip`.
5. Users run `ChessApp.exe`.

## Notes
- The PyInstaller entrypoint targets the modular `app/` package, not the legacy top-level `chess.py` file.
- The packaged app auto-detects a bundled `stockfish.exe` on Windows.
- If you relocate Stockfish after extraction, set the `STOCKFISH_PATH` environment variable before running the app.
- In the app settings, select `stockfish.exe` directly. Do not point the engine path to `launch.bat`/`.cmd`/`.ps1` scripts.
- Best-move accuracy uses a simple ratio: `(best moves / labeled moves) * 100` per side.

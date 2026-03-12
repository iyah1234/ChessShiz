import pathlib

block_cipher = None
project_root = pathlib.Path(".").resolve()
app_name = "ChessApp"

stockfish_binary = project_root / "stockfish.exe"
binaries = [(str(stockfish_binary), ".")] if stockfish_binary.exists() else []

datas = [
    (str(project_root / "app" / "assets"), "app/assets"),
]
stockfish_copying = project_root / "stockfish-Copying.txt"
if stockfish_copying.exists():
    datas.append((str(stockfish_copying), "."))

a = Analysis(
    [str(project_root / "run_app.py")],
    pathex=[str(project_root)],
    binaries=binaries,
    datas=datas,
    hiddenimports=[
        "chess",
        "chess.engine",
        "chess.pgn",
        "chess.svg",
        "chess.variant",
    ],
    hookspath=[],
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)
pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=app_name,
    console=False,
    icon=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    name=app_name,
)

param(
    [string]$PythonExe = 'python',
    [string]$StockfishPath = './stockfish.exe',
    [string]$DistRoot = './dist'
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot
$ResolvedDistRoot = if ([System.IO.Path]::IsPathRooted($DistRoot)) { $DistRoot } else { Join-Path $ProjectRoot $DistRoot }
$AppName = "ChessApp"

$pythonCommand = Get-Command $PythonExe -ErrorAction SilentlyContinue
if (-not $pythonCommand -and -not (Test-Path $PythonExe)) {
    throw "Python executable not found: $PythonExe"
}
$ResolvedPythonExe = if (Test-Path $PythonExe) { (Resolve-Path $PythonExe).Path } else { $PythonExe }

if (!(Test-Path $StockfishPath)) {
    throw "stockfish.exe not found at $StockfishPath"
}

$bundledStockfish = Join-Path $ProjectRoot "stockfish.exe"
if ((Resolve-Path $StockfishPath).Path -ne $bundledStockfish) {
    Copy-Item $StockfishPath $bundledStockfish -Force
}

$BuildSourceRoot = Join-Path $ProjectRoot ".pyinstaller-src"
if (Test-Path $BuildSourceRoot) {
    Remove-Item $BuildSourceRoot -Recurse -Force
}
New-Item -ItemType Directory -Path $BuildSourceRoot | Out-Null
Copy-Item (Join-Path $ProjectRoot "run_app.py") (Join-Path $BuildSourceRoot "run_app.py") -Force
Copy-Item (Join-Path $ProjectRoot "app") (Join-Path $BuildSourceRoot "app") -Recurse -Force
Copy-Item $bundledStockfish (Join-Path $BuildSourceRoot "stockfish.exe") -Force
$stockfishLicense = Join-Path (Split-Path -Parent (Resolve-Path $StockfishPath).Path) "Copying.txt"
if (Test-Path $stockfishLicense) {
    Copy-Item $stockfishLicense (Join-Path $BuildSourceRoot "stockfish-Copying.txt") -Force
}

Write-Host "Bootstrapping pip with ensurepip..."
& $ResolvedPythonExe -m ensurepip --upgrade
if ($LASTEXITCODE -ne 0) {
    throw "Failed to bootstrap pip with ensurepip."
}

Write-Host "Installing dependencies with $ResolvedPythonExe..."
& $ResolvedPythonExe -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) {
    throw "Failed to upgrade pip."
}
& $ResolvedPythonExe -m pip install -r requirements_win.txt pyinstaller
if ($LASTEXITCODE -ne 0) {
    throw "Failed to install Python dependencies."
}

try {
    Set-Location $BuildSourceRoot
    Write-Host "Building with PyInstaller..."
    & $ResolvedPythonExe -m PyInstaller -y $ProjectRoot\app_win.spec --distpath $ResolvedDistRoot --workpath $ProjectRoot\build
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller build failed."
    }
}
finally {
    Set-Location $ProjectRoot
    if (Test-Path $BuildSourceRoot) {
        Remove-Item $BuildSourceRoot -Recurse -Force
    }
}

$distRoot = $ResolvedDistRoot
$distDir = Join-Path $distRoot $AppName
$zipPath = Join-Path $distRoot "$AppName-Windows.zip"
if (!(Test-Path $distDir)) {
    throw "Build output not found at $distDir"
}
if (Test-Path $zipPath) {
    Remove-Item $zipPath -Force
}
Push-Location $distRoot
try {
    tar.exe -a -cf $zipPath $AppName
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to create the shareable zip archive."
    }
}
finally {
    Pop-Location
}

Write-Host "Build complete -> $distDir"
Write-Host "Shareable zip -> $zipPath"

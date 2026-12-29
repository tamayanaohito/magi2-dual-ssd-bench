# Windows x64. Installs Python packages and the pinned engine, no model weights.
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    foreach ($tool in 'py','git','ffmpeg','nvidia-smi') { Get-Command $tool -ErrorAction Stop | Out-Null }
    if ((Test-Path .venv) -or (Test-Path dual)) { throw 'Use a fresh checkout without .venv or dual.' }
    py -3.13 -m venv .venv
    if ($LASTEXITCODE) { throw 'Python 3.13 venv creation failed' }
    $python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    & $python -I -m pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.13.0 torchvision==0.28.0
    if ($LASTEXITCODE) { throw 'PyTorch installation failed' }
    & $python -I -m pip install -r requirements.txt
    if ($LASTEXITCODE) { throw 'Dependency installation failed' }
    & $python -I -m pip check
    if ($LASTEXITCODE) { throw 'Dependency conflict' }
    & $python -I prepare.py engine
    if ($LASTEXITCODE) { throw 'Engine preparation failed' }
    & $python -B test_ssd.py
    if ($LASTEXITCODE) { throw 'Reader checks failed' }
    & $python -B test_bounded.py
    if ($LASTEXITCODE) { throw 'Replica recovery checks failed' }
    & $python -I verify.py
    if ($LASTEXITCODE) { throw 'Published records failed validation' }
    Write-Output 'Engine ready. Follow the storage guide to verify your own model files.'
} finally {
    Pop-Location
}

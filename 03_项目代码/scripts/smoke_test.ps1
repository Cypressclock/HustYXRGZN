$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $projectRoot
$env:PYTHONPATH = Join-Path $projectRoot "src"

python -m unittest discover -s tests -v
python -m ptbxl_ecg.demo --output-dir "outputs\demo_verification"


param(
    [string]$DataDir = "data\ptbxl",
    [string]$CacheDir = "outputs\cache",
    [string]$RunDir = "outputs\runs\resnet1d_weighted",
    [int]$Epochs = 20
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $projectRoot
$env:PYTHONPATH = Join-Path $projectRoot "src"

python -m ptbxl_ecg.eda --data-dir $DataDir --output-dir "outputs\eda"
python -m ptbxl_ecg.prepare --data-dir $DataDir --cache-dir $CacheDir
python -m ptbxl_ecg.train --cache-dir $CacheDir --run-dir $RunDir --epochs $Epochs


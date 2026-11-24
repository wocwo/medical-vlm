<#
.SYNOPSIS
    Run MedVLM on the local GPU with 4-bit quantization (doctor -> diagnose/serve).

.DESCRIPTION
    ASCII-only on purpose: Windows PowerShell 5.1 reads BOM-less UTF-8 scripts as ANSI,
    which breaks any non-ASCII text. Keep this file ASCII so both powershell.exe and pwsh.exe work.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\run_gpu.ps1
    powershell -ExecutionPolicy Bypass -File scripts\run_gpu.ps1 -Serve
#>
param(
    [string]$Config = "configs\serve.local-gpu.yaml",
    [string]$Image = "data\samples\synthetic_ct.jpg",
    [string]$Prompt = "",
    [switch]$Serve,
    [switch]$SkipDoctor
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$venvPython = "D:\medvlm-venv\Scripts\python.exe"
if (Test-Path $venvPython) {
    $py = $venvPython
} else {
    $py = "python"
}

$env:PYTHONIOENCODING = "utf-8"
$env:TRANSFORMERS_VERBOSITY = "error"
$env:HF_HOME = Join-Path $root ".hf-offline"
New-Item -ItemType Directory -Force -Path $env:HF_HOME | Out-Null

if (-not $SkipDoctor) {
    Write-Host "== doctor ==" -ForegroundColor Cyan
    & $py -m medvlm doctor --config $Config
    if ($LASTEXITCODE -ne 0) {
        Write-Host "doctor failed; aborting." -ForegroundColor Red
        exit 2
    }
}

if ($Serve) {
    Write-Host "== medvlm serve (GPU 4-bit; Ctrl+C to stop) ==" -ForegroundColor Cyan
    & $py -m medvlm serve --config $Config
} else {
    Write-Host "== medvlm diagnose (GPU 4-bit) ==" -ForegroundColor Cyan
    if ([string]::IsNullOrWhiteSpace($Prompt)) {
        & $py -m medvlm diagnose --config $Config --image $Image
    } else {
        & $py -m medvlm diagnose --config $Config --image $Image --prompt $Prompt
    }
}

exit $LASTEXITCODE

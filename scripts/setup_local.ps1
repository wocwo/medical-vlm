<#
.SYNOPSIS
    Create an isolated venv (default on D:) and install the GPU 4-bit inference stack.

.DESCRIPTION
    ASCII-only on purpose: Windows PowerShell 5.1 reads BOM-less UTF-8 scripts as ANSI.
    Default: CUDA torch from the SJTU PyTorch mirror (fast in CN) + bitsandbytes.
    Use -Cpu for a CPU-only install.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\setup_local.ps1
    powershell -ExecutionPolicy Bypass -File scripts\setup_local.ps1 -Cpu
#>
param(
    [string]$Root = "D:\medvlm-models",
    [string]$Venv = "D:\medvlm-venv",
    [string]$ModelRepo = "qwen/Qwen2-VL-2B-Instruct",
    [string]$Python = "python",
    [string]$PyPIMirror = "https://repo.huaweicloud.com/repository/pypi/simple",
    [string]$PyPIHost = "repo.huaweicloud.com",
    [string]$TorchIndex = "https://mirror.sjtu.edu.cn/pytorch-wheels/cu126",
    [switch]$Cpu,
    [switch]$SkipModel
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $repoRoot
try {
    Write-Host "== 1/5 venv: $Venv" -ForegroundColor Cyan
    if (-not (Test-Path "$Venv\Scripts\python.exe")) {
        & $Python -m venv $Venv
    }
    $py = Join-Path $Venv "Scripts\python.exe"
    & $py -c "import sys; print('python', sys.version.split()[0])"

    Write-Host "== 2/5 torch + torchvision" -ForegroundColor Cyan
    if ($Cpu) {
        & $py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu --timeout 120
    } else {
        & $py -m pip install torch torchvision --index-url $TorchIndex --timeout 120
    }

    Write-Host "== 3/5 runtime deps + bitsandbytes" -ForegroundColor Cyan
    & $py -m pip install "transformers>=4.49,<5" accelerate pillow numpy `
        "fastapi>=0.110" "uvicorn[standard]>=0.27" python-multipart pyyaml `
        "pydantic>=2.6" httpx bitsandbytes `
        --index-url $PyPIMirror --trusted-host $PyPIHost --timeout 60

    Write-Host "== 4/5 install medvlm (editable)" -ForegroundColor Cyan
    & $py -m pip install -e . --no-deps

    if (-not $SkipModel) {
        Write-Host "== 5/5 fetch weights to $Root" -ForegroundColor Cyan
        & $py scripts\fetch_model.py --repo $ModelRepo --dest $Root
    }

    $modelDir = Join-Path $Root (Split-Path $ModelRepo -Leaf)
    Write-Host ""
    Write-Host "Done. Next:" -ForegroundColor Green
    Write-Host "  powershell -ExecutionPolicy Bypass -File scripts\run_gpu.ps1"
    Write-Host ""
    Write-Host "Manual:"
    Write-Host "  $py -m medvlm doctor --config configs\serve.local-gpu.yaml"
    Write-Host "  $py -m medvlm serve --config configs\serve.local-gpu.yaml"
    Write-Host "  model dir: $modelDir"
}
finally {
    Pop-Location
}

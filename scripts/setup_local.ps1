<#
.SYNOPSIS
    在 Windows 上创建独立 venv（默认放在 D 盘）并装好 CPU 推理环境。

.DESCRIPTION
    为什么单独建 venv：Anaconda 自带一份 libiomp5md.dll，会与 pip 安装的 torch
    冲突，表现为导入 torch 时 DLL 初始化失败（WinError 1114）。独立 venv 能绕开。

    国内网络建议：PyPI 用华为云/中科大镜像，权重用 ModelScope（实测 10+ MB/s）。

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\setup_local.ps1
    powershell -ExecutionPolicy Bypass -File scripts\setup_local.ps1 -ModelRepo qwen/Qwen2.5-VL-3B-Instruct
#>
param(
    [string]$Root = "D:\medvlm-models",
    [string]$Venv = "D:\medvlm-venv",
    [string]$ModelRepo = "qwen/Qwen2-VL-2B-Instruct",
    [string]$Python = "python",
    [string]$PyPIMirror = "https://repo.huaweicloud.com/repository/pypi/simple",
    [string]$PyPIHost = "repo.huaweicloud.com",
    [switch]$SkipTorch
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $repoRoot
try {
    Write-Host "== 1/5 创建 venv: $Venv" -ForegroundColor Cyan
    if (-not (Test-Path "$Venv\Scripts\python.exe")) {
        & $Python -m venv $Venv
    }
    $py = Join-Path $Venv "Scripts\python.exe"
    & $py -c "import sys; print('python', sys.version.split()[0])"

    Write-Host "== 2/5 安装 torch（CPU 版）" -ForegroundColor Cyan
    if (-not $SkipTorch) {
        & $py -m pip install torch --index-url https://download.pytorch.org/whl/cpu --timeout 120
    } else {
        Write-Host "   跳过 torch（-SkipTorch）"
    }

    Write-Host "== 3/5 安装推理依赖与 torchvision" -ForegroundColor Cyan
    & $py -m pip install torchvision `
        --index-url $PyPIMirror --trusted-host $PyPIHost --timeout 60
    & $py -m pip install "transformers>=4.49,<5" accelerate pillow numpy `
        "fastapi>=0.110" "uvicorn[standard]>=0.27" python-multipart pyyaml `
        "pydantic>=2.6" httpx `
        --index-url $PyPIMirror --trusted-host $PyPIHost --timeout 60

    Write-Host "== 4/5 安装本项目（editable）" -ForegroundColor Cyan
    & $py -m pip install -e . --no-deps

    Write-Host "== 5/5 下载模型权重到 $Root" -ForegroundColor Cyan
    & $py scripts\fetch_model.py --repo $ModelRepo --dest $Root

    $modelDir = Join-Path $Root (Split-Path $ModelRepo -Leaf)
    Write-Host ""
    Write-Host "完成。启动服务：" -ForegroundColor Green
    Write-Host "  $py -m medvlm serve --backend qwen2_5_vl --model-path `"$modelDir`" --device-map cpu --dtype bfloat16 --max-new-tokens 64 --max-image-pixels 65536"
    Write-Host ""
    Write-Host "单例推理：" -ForegroundColor Green
    Write-Host "  $py -m medvlm diagnose --backend qwen2_5_vl --model-path `"$modelDir`" --device-map cpu --image data/samples/synthetic_ct.jpg --no-rag"
}
finally {
    Pop-Location
}

#Requires -RunAsAdministrator
<#
卸载 MySQL 服务（不会删除数据目录 mysql-data/）。
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\uninstall-mysql-service.ps1
#>
$ErrorActionPreference = "Stop"
$name = "medvlm-mysql"

$svc = Get-Service -Name $name -ErrorAction SilentlyContinue
if (-not $svc) {
    Write-Host "没有这个服务：$name"
    exit 0
}

if ($svc.Status -ne "Stopped") {
    Stop-Service -Name $name -Force
    Start-Sleep -Seconds 3
}

$sc = Join-Path $env:SystemRoot "System32\sc.exe"
& $sc.exe delete $name | Out-Null
Start-Sleep -Seconds 2

if (Get-Service -Name $name -ErrorAction SilentlyContinue) {
    Write-Warning "删除后服务仍然存在，可能需要重启后生效"
} else {
    Write-Host "服务已删除：$name（数据目录 mysql-data/ 未动）"
}

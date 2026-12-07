#Requires -RunAsAdministrator
<#
把 MySQL 数据目录从仓库里搬到 C:\MedVLM\mysql-data，并重启服务。

为什么要搬：仓库目录带有 DSH 沙箱写入的 ACL（Everyone 拒绝删除子项、
Low Mandatory Level），这些限制会被 mysql-data 继承。以 SYSTEM 身份运行的
Windows 服务在初始化 InnoDB 时会因为删不掉临时文件而报 “ibdata1 must be writable”。
搬到一个普通目录后，ACL 干净，服务才能稳定启动。

用法（管理员 PowerShell）：
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\move-datadir.ps1
#>
$ErrorActionPreference = "Stop"

$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$src = Join-Path $root "mysql-data"
$dst = "C:\MedVLM\mysql-data"
$ini = Join-Path $root "my-medvlm.ini"
$service = "medvlm-mysql"

if (-not (Test-Path -LiteralPath $src)) {
    throw "找不到数据目录：$src"
}

Write-Host "1/4 停止服务与残留进程"
$svc = Get-Service -Name $service -ErrorAction SilentlyContinue
if ($svc -and $svc.Status -ne "Stopped") {
    Stop-Service -Name $service -Force -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 3
}
# 只杀本仓库这套实例（3307），不要碰系统自带的 MySQL80 服务
Get-CimInstance Win32_Process -Filter "Name='mysqld.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -match 'my-medvlm\.ini|mysql-data' } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Start-Sleep -Seconds 2

Write-Host "2/4 复制数据到 $dst"
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dst) | Out-Null
$robocopy = Join-Path $env:SystemRoot "System32\robocopy.exe"
& $robocopy $src $dst /E /COPYALL /R:1 /W:1 /NFL /NDL /NJH /NJS | Out-Null
$code = $LASTEXITCODE
if ($code -ge 8) {
    throw "robocopy 失败，退出码 $code"
}
Write-Host "   robocopy 完成（退出码 $code）"

Write-Host "3/4 改写 my-medvlm.ini 的 datadir"
$content = Get-Content -LiteralPath $ini -Raw
$newDatadir = ($dst -replace "\\", "/")
$content = [regex]::Replace($content, "(?m)^datadir\s*=.*$", "datadir = $newDatadir")
Set-Content -LiteralPath $ini -Value $content -Encoding ASCII -NoNewline
Write-Host "   datadir = $newDatadir"

Write-Host "4/4 启动服务"
if ($svc) {
    Start-Service -Name $service
} else {
    Write-Warning "没有注册服务，请先运行 scripts\install-mysql-service.ps1"
}

Start-Sleep -Seconds 5
$portUp = $false
for ($i = 0; $i -lt 20; $i++) {
    $probe = New-Object System.Net.Sockets.TcpClient
    try {
        $probe.Connect("127.0.0.1", 3307)
        $portUp = $true
        $probe.Close()
        break
    } catch {
        Start-Sleep -Milliseconds 500
    } finally {
        $probe.Dispose()
    }
}

if ($portUp) {
    Write-Host "完成：mysql listening on 127.0.0.1:3307"
    Write-Host "旧目录可以先留着，确认无误后手工删除：$src"
} else {
    Write-Warning "3307 没起来，看 C:\MedVLM\mysql-data\*.err 的最后 20 行"
}

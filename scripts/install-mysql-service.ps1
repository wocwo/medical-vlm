#Requires -RunAsAdministrator
<#
把本仓库的 MySQL（端口 3307）注册成 Windows 服务，开机自动启动。
必须在「以管理员身份运行」的 PowerShell 里执行。

    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\install-mysql-service.ps1

用 sc.exe 手工拼 binPath 时，空格和引号很容易被吃掉（常见症状：服务创建成功，
启动时报「系统找不到指定的文件」）。这里改用 New-Service，路径原样写入注册表。
#>
$ErrorActionPreference = "Stop"

$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$mysqld = "C:\Program Files\MySQL\MySQL Server 8.0\bin\mysqld.exe"
$ini = Join-Path $root "my-medvlm.ini"
$name = "medvlm-mysql"

if (-not (Test-Path -LiteralPath $mysqld)) {
    throw "找不到 mysqld：$mysqld"
}
if (-not (Test-Path -LiteralPath $ini)) {
    throw "找不到配置文件：$ini"
}

$existing = Get-Service -Name $name -ErrorAction SilentlyContinue
if ($existing) {
    Write-Host "已存在同名服务，先删除：$name"
    if ($existing.Status -ne "Stopped") {
        Stop-Service -Name $name -Force -ErrorAction SilentlyContinue
    }
    $sc = Join-Path $env:SystemRoot "System32\sc.exe"
    & $sc.exe delete $name | Out-Null
    Start-Sleep -Seconds 2
}

# 末尾必须带上服务名：mysqld 用这个位置参数向 SCM 注册自己，
# 少了它，进程能起来并监听端口，但 SCM 永远等不到握手，30 秒后报 1053。
$binPath = "`"$mysqld`" --defaults-file=`"$ini`" $name"
Write-Host "服务程序：$binPath"

New-Service -Name $name `
    -BinaryPathName $binPath `
    -DisplayName "MedVLM MySQL (port 3307)" `
    -Description "MedVLM 本地病例库，数据目录 mysql-data/" `
    -StartupType Automatic | Out-Null

Start-Service -Name $name
Start-Sleep -Seconds 5

$svc = Get-Service -Name $name
Write-Host "服务状态：$($svc.Status)"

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
    Write-Host "mysql listening on 127.0.0.1:3307 (service: $name)"
} else {
    Write-Warning "服务已启动但 3307 还没监听，请查看 $env:ProgramData\MySQL\medvlm-mysql.err 或 Windows 事件日志"
}

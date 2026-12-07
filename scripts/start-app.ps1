# Start the medvlm web app (mock profile, MySQL storage) if it is not already up.
# Depends on scripts/start-mysql.ps1 for the database instance.
# Safe to run repeatedly: exits immediately when port 8080 is already listening.

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$Python = "D:\medvlm-venv\Scripts\python.exe"
$Port = 8080
$OutLog = Join-Path $Root ".tmp\app-autostart.out.log"
$ErrLog = Join-Path $Root ".tmp\app-autostart.err.log"

function Test-Port([int]$Port) {
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $async = $client.BeginConnect("127.0.0.1", $Port, $null, $null)
        if (-not $async.AsyncWaitHandle.WaitOne(700)) { return $false }
        $client.EndConnect($async)
        return $true
    } catch {
        return $false
    } finally {
        $client.Dispose()
    }
}

& (Join-Path $PSScriptRoot "start-mysql.ps1") | Out-Host

if (Test-Port $Port) {
    Write-Output "app already listening on $Port"
    exit 0
}

if (-not (Test-Path $Python)) {
    Write-Output "python not found: $Python"
    exit 2
}

$env:MEDVLM_STORAGE_BACKEND = "mysql"
$env:MEDVLM_STORAGE_MYSQL_DSN = "mysql://medvlm:medvlm-demo-2026@127.0.0.1:3307/medvlm"
$env:PYTHONUTF8 = "1"

$LogDir = Split-Path -Parent $OutLog
if (-not (Test-Path $LogDir)) { New-Item -ItemType Directory $LogDir | Out-Null }

Start-Process -FilePath $Python -ArgumentList @("-m", "medvlm", "serve", "--mock", "--port", "$Port") `
    -WorkingDirectory $Root -WindowStyle Hidden `
    -RedirectStandardOutput $OutLog -RedirectStandardError $ErrLog

for ($i = 0; $i -lt 120; $i++) {
    Start-Sleep -Seconds 1
    if (Test-Port $Port) {
        Write-Output "app started on $Port"
        exit 0
    }
}

Write-Output "app did not start within 120s; see $ErrLog"
exit 4

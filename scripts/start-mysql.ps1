# Start the local MySQL instance used by medvlm if it is not already running.
# The data directory lives inside the repository (mysql-data) and is git-ignored.
# Safe to run repeatedly: exits immediately when port 3307 is already listening.

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$Bin = "C:\Program Files\MySQL\MySQL Server 8.0\bin\mysqld.exe"
$Data = Join-Path $Root "mysql-data"
$Port = 3307
$Log = Join-Path $Root ".tmp\mysql-start.log"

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

if (Test-Port $Port) {
    Write-Output "mysql already listening on $Port"
    exit 0
}

if (-not (Test-Path $Bin)) {
    Write-Output "mysqld not found: $Bin"
    exit 2
}

if (-not (Test-Path $Data)) {
    Write-Output "data directory missing: $Data"
    exit 3
}

$LogDir = Split-Path -Parent $Log
if (-not (Test-Path $LogDir)) { New-Item -ItemType Directory $LogDir | Out-Null }

$arguments = @(
    '--basedir="C:\Program Files\MySQL\MySQL Server 8.0"',
    "--datadir=`"$Data`"",
    "--port=$Port",
    "--console"
)

Start-Process -FilePath $Bin -ArgumentList $arguments -WindowStyle Hidden `
    -RedirectStandardError $Log -RedirectStandardOutput (Join-Path $Root ".tmp\mysql-start.out.log")

for ($i = 0; $i -lt 60; $i++) {
    Start-Sleep -Seconds 1
    if (Test-Port $Port) {
        Write-Output "mysql started on $Port"
        exit 0
    }
}

Write-Output "mysql did not start within 60s; see $Log"
exit 4

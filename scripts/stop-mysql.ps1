# Stop the local MySQL instance started by scripts/start-mysql.ps1.
# Uses a graceful shutdown through mysqladmin so InnoDB flushes cleanly.

$ErrorActionPreference = "SilentlyContinue"

$Admin = "C:\Program Files\MySQL\MySQL Server 8.0\bin\mysqladmin.exe"
$Port = 3307

if (-not (Test-Path $Admin)) {
    Write-Output "mysqladmin not found: $Admin"
    exit 2
}

& $Admin --host=127.0.0.1 --port=$Port --user=root --connect-timeout=5 shutdown 2>&1 | Out-Host

if ($LASTEXITCODE -ne 0) {
    Write-Output "graceful shutdown failed, falling back to Stop-Process"
    $procs = Get-CimInstance Win32_Process |
        Where-Object { $_.Name -eq "mysqld.exe" -and $_.CommandLine -match "mysql-data" }
    foreach ($proc in $procs) {
        Stop-Process -Id $proc.ProcessId -Force
        Write-Output "stopped pid $($proc.ProcessId)"
    }
    exit 0
}

Write-Output "mysql shut down"
exit 0

# Stop the medvlm web app started by scripts/start-app.ps1.

$ErrorActionPreference = "SilentlyContinue"

$procs = Get-CimInstance Win32_Process |
    Where-Object { $_.CommandLine -and $_.CommandLine -match "medvlm serve" -and $_.Name -match "python" }

if (-not $procs) {
    Write-Output "no medvlm serve process found"
    exit 0
}

foreach ($proc in $procs) {
    Stop-Process -Id $proc.ProcessId -Force
    Write-Output "stopped pid $($proc.ProcessId)"
}

exit 0

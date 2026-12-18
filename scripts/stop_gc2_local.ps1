param(
    [switch]$PauseOnly,
    [switch]$Resume
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RuntimeDir = Join-Path $RepoRoot ".gc2_local_runtime"
$PidFile = Join-Path $RuntimeDir "gc2_pids.json"

if ($Resume) {
    Remove-Item -Path (Join-Path $RuntimeDir "PAUSE.flag") -Force -ErrorAction SilentlyContinue
    Write-Output "PAUSE.flag cleared; call start_gc2_local.ps1 to resume execution."
    exit 0
}

if ($PauseOnly) {
    New-Item -ItemType Directory -Force -Path $RuntimeDir | Out-Null
    Set-Content -Path (Join-Path $RuntimeDir "PAUSE.flag") -Value (Get-Date -Format "o") -Encoding UTF8
    Write-Output "PAUSE.flag written; supervisor will pause cleanly after any active task."
    exit 0
}

$WslRepo = (wsl.exe -d Ubuntu wslpath -u ($RepoRoot -replace '\\', '/')).Trim()
$CtlScript = "$WslRepo/scripts/gc2_local_ctl.sh"
& wsl.exe -d Ubuntu -- bash -lc "sed -i 's/\r$//' '$CtlScript' && '$CtlScript' stop"
exit $LASTEXITCODE

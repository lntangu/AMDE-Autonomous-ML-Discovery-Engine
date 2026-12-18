param(
    [int]$ControlPort = 8787
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RuntimeDir = Join-Path $RepoRoot ".gc2_local_runtime"
$StatusJson = Join-Path $RuntimeDir "GC2_LOCAL_STATUS.json"

if (Test-Path $StatusJson) {
    Get-Content -Path $StatusJson -Raw
} else {
    Write-Output '{"supervisor_state":"NOT_INITIALIZED","note":"Run start_gc2_local.ps1 first."}'
}

try {
    $h = Invoke-RestMethod -Uri "http://127.0.0.1:$ControlPort/api/v2/health" -TimeoutSec 3
    Write-Output ("Control Plane Health: {0} | profile={1} | read_only={2} | chain_valid={3} | events={4}" -f $h.status, $h.deployment_profile, $h.read_only, $h.event_chain.valid, $h.event_chain.checked_events)
} catch {
    Write-Output "Control Plane Health: UNREACHABLE on http://127.0.0.1:$ControlPort"
}

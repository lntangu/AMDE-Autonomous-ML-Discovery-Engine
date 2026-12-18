param(
    [int]$ControlPort = 8787,
    [int]$ObservatoryPort = 8052,
    [string]$CampaignId = "AMDE-GC2-ULTIMATE-001",
    [string]$StagingDir = "C:\Users\Admin\Downloads\AMDE_GC2_STAGED_DATA",
    [string]$Command = "start",
    [switch]$DryPreflightOnly
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RuntimeDir = Join-Path $RepoRoot ".gc2_local_runtime"
$PidFile = Join-Path $RuntimeDir "gc2_pids.json"
New-Item -ItemType Directory -Force -Path $RuntimeDir | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $RuntimeDir "logs") | Out-Null

$ControlDir = Join-Path $RepoRoot "infra\cloudflare-gc2"
$DevVarsFile = Join-Path $ControlDir ".dev.vars"
if (-not (Test-Path $DevVarsFile)) {
    throw "Missing $DevVarsFile. Copy .dev.vars.local.example to .dev.vars with distinct >=24-char secrets."
}

$WslStaging = (wsl.exe -d Ubuntu wslpath -u ($StagingDir -replace '\\', '/')).Trim()
$WslRepo = (wsl.exe -d Ubuntu wslpath -u ($RepoRoot -replace '\\', '/')).Trim()
$WslRuntime = (wsl.exe -d Ubuntu wslpath -u ($RuntimeDir -replace '\\', '/')).Trim()
$CtlScript = "$WslRepo/scripts/gc2_local_ctl.sh"

# Start local D1/R2 Control Plane & Observatory inside WSL2 Ubuntu (reachable from both WSL2 & Windows via 127.0.0.1)
& wsl.exe -d Ubuntu -- bash -lc "sed -i 's/\r$//' '$CtlScript' && chmod +x '$CtlScript' && GC2_STAGING_DIR='$WslStaging' GC2_CONTROL_PORT='$ControlPort' GC2_OBSERVATORY_PORT='$ObservatoryPort' GC2_CAMPAIGN_ID='$CampaignId' '$CtlScript' start-services"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if ($DryPreflightOnly) {
    & wsl.exe -d Ubuntu -- bash -lc "GC2_STAGING_DIR='$WslStaging' GC2_CONTROL_PORT='$ControlPort' GC2_OBSERVATORY_PORT='$ObservatoryPort' GC2_CAMPAIGN_ID='$CampaignId' '$CtlScript' preflight --dry-preflight-only"
    exit $LASTEXITCODE
}

& wsl.exe -d Ubuntu -- bash -lc "GC2_STAGING_DIR='$WslStaging' GC2_CONTROL_PORT='$ControlPort' GC2_OBSERVATORY_PORT='$ObservatoryPort' GC2_CAMPAIGN_ID='$CampaignId' '$CtlScript' $Command"
exit $LASTEXITCODE

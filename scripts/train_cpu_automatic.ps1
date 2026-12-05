param(
    [int]$TargetStep = 15083,
    [int]$RetryDelaySeconds = 60,
    [int]$MaxConsecutiveFailures = 3
)

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoDir = Split-Path -Parent $scriptDir
$python = Join-Path $repoDir ".venv\Scripts\python.exe"
$config = Join-Path $repoDir "configs\13m\pretrain_cpu.json"
$checkpoint = Join-Path $repoDir "artifacts\checkpoints\13m\base.pt"

if (-not (Test-Path -LiteralPath $python)) {
    throw "Python environment not found: $python"
}
if (-not (Test-Path -LiteralPath $config)) {
    throw "Training config not found: $config"
}

Set-Location -LiteralPath $repoDir

function Get-CheckpointStep {
    if (-not (Test-Path -LiteralPath $checkpoint)) {
        return 0
    }
    $step = & $python -c "import torch; c=torch.load(r'$checkpoint', map_location='cpu', weights_only=False); print(int(c.get('step', 0)))"
    if ($LASTEXITCODE -ne 0) {
        throw "Could not read checkpoint: $checkpoint"
    }
    return [int]$step
}

$failures = 0
while ($true) {
    $step = Get-CheckpointStep
    if ($step -ge $TargetStep) {
        Write-Host "Training complete at step $step/$TargetStep." -ForegroundColor Green
        break
    }

    $arguments = @(
        "scripts/pretrain_base.py",
        "--config", "configs/13m/pretrain_cpu.json"
    )
    if ($step -gt 0) {
        $arguments += @("--resume", "artifacts/checkpoints/13m/base.pt")
    }

    Write-Host "Starting training session at step $step/$TargetStep." -ForegroundColor Cyan
    & $python @arguments
    $exitCode = $LASTEXITCODE

    if ($exitCode -ne 0) {
        $failures += 1
        if ($failures -ge $MaxConsecutiveFailures) {
            throw "Training failed $failures consecutive times (last exit code: $exitCode)."
        }
        Write-Warning "Training exited with code $exitCode. Retrying in $RetryDelaySeconds seconds."
        Start-Sleep -Seconds $RetryDelaySeconds
        continue
    }

    $newStep = Get-CheckpointStep
    if ($newStep -le $step) {
        throw "Training exited successfully but did not advance beyond step $step."
    }
    $failures = 0
    Write-Host "Session complete at step $newStep/$TargetStep. Starting the next session." -ForegroundColor Yellow
}


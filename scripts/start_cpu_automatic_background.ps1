param(
    [int]$TargetStep = 15083
)

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoDir = Split-Path -Parent $scriptDir
$logsDir = Join-Path $repoDir "artifacts\logs\13m"
$statePath = Join-Path $logsDir "cpu_automatic_state.json"
$launcher = Join-Path $scriptDir "train_cpu_automatic.ps1"

New-Item -ItemType Directory -Force -Path $logsDir | Out-Null

if (Test-Path -LiteralPath $statePath) {
    try {
        $state = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
        if ($state.pid -and (Get-Process -Id ([int]$state.pid) -ErrorAction SilentlyContinue)) {
            Write-Host "Automatic training is already running with PID $($state.pid)."
            exit 0
        }
    }
    catch {
        Write-Warning "The previous state file could not be read; starting a new launcher."
    }
}

$timestamp = Get-Date -Format "yyyyMMdd-HHmmss"
$stdout = Join-Path $logsDir "cpu_automatic_$timestamp.out.log"
$stderr = Join-Path $logsDir "cpu_automatic_$timestamp.err.log"
$arguments = @(
    "-NoProfile",
    "-ExecutionPolicy", "Bypass",
    "-File", $launcher,
    "-TargetStep", $TargetStep
)

$process = Start-Process -FilePath "powershell.exe" `
    -ArgumentList $arguments `
    -WorkingDirectory $repoDir `
    -RedirectStandardOutput $stdout `
    -RedirectStandardError $stderr `
    -WindowStyle Hidden `
    -PassThru

@{
    pid = $process.Id
    started_at = (Get-Date).ToString("o")
    stdout = $stdout
    stderr = $stderr
} | ConvertTo-Json | Set-Content -LiteralPath $statePath -Encoding UTF8

Write-Host "Automatic training started with PID $($process.Id)."
Write-Host "stdout: $stdout"
Write-Host "stderr: $stderr"

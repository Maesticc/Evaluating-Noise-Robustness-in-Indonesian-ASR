<#
Runs the real-time app on this laptop and opens a temporary public HTTPS link to it
(Cloudflare quick tunnel), so users can open the app from their own device.

  .\app\share.ps1            # from the repository root
  .\app\share.ps1 -Port 8001

Requires cloudflared (winget install Cloudflare.cloudflared). No account needed.
The link changes every run and stops working when this window is closed (Ctrl+C).
Anyone with the link can use the app while it runs: share it only with participants.
#>
param([int]$Port = 8000)
$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $root

$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { $python = "python" }

$cloudflared = (Get-Command cloudflared -ErrorAction SilentlyContinue).Source
if (-not $cloudflared) {
    $cloudflared = @("${env:ProgramFiles(x86)}\cloudflared\cloudflared.exe",
                     "$env:ProgramFiles\cloudflared\cloudflared.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
}
if (-not $cloudflared) { throw "cloudflared not found. Install it with: winget install Cloudflare.cloudflared" }

$log = Join-Path $env:TEMP "live-transcribe-tunnel.log"
Remove-Item $log -ErrorAction SilentlyContinue

Write-Host "Starting the app on port $Port ..."
$server = Start-Process $python -ArgumentList "-m", "app.server", "--port", "$Port", "--preload", "whisper" -PassThru -NoNewWindow
$tunnel = $null
try {
    # wait until the server answers
    $ready = $false
    for ($i = 0; $i -lt 180 -and -not $ready; $i++) {
        Start-Sleep -Seconds 1
        try { Invoke-WebRequest "http://127.0.0.1:$Port/api/models" -UseBasicParsing -TimeoutSec 2 | Out-Null; $ready = $true } catch {}
        if ($server.HasExited) { throw "The app stopped while starting." }
    }
    if (-not $ready) { throw "The app did not start within 180 s." }

    Write-Host "Opening the public link ..."
    $tunnel = Start-Process $cloudflared -ArgumentList "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:$Port" `
        -PassThru -WindowStyle Hidden -RedirectStandardError $log
    $url = $null
    for ($i = 0; $i -lt 40 -and -not $url; $i++) {
        Start-Sleep -Seconds 1
        if (Test-Path $log) {
            $m = Select-String -Path $log -Pattern "https://[a-z0-9-]+\.trycloudflare\.com" | Select-Object -First 1
            if ($m) { $url = $m.Matches[0].Value }
        }
    }
    if (-not $url) { throw "No link from cloudflared. See $log" }

    Write-Host ""
    Write-Host "  Local : http://127.0.0.1:$Port"
    Write-Host "  Public: $url" -ForegroundColor Green
    Write-Host ""
    Write-Host "Share the public link with participants. Press Ctrl+C to stop both."
    Wait-Process -Id $server.Id
} finally {
    if ($tunnel -and -not $tunnel.HasExited) { Stop-Process -Id $tunnel.Id -Force }
    if ($server -and -not $server.HasExited) { Stop-Process -Id $server.Id -Force }
    Write-Host "Stopped. The public link no longer works."
}

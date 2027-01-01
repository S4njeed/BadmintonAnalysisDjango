param(
    [switch]$Tunnel,
    [switch]$QuickTunnel,
    [switch]$SkipLlama
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

function Get-EnvValue {
    param([string]$FilePath, [string]$Key)
    if (-not (Test-Path $FilePath)) { return "" }
    $line = Get-Content $FilePath | Where-Object { $_ -like "$Key=*" } | Select-Object -First 1
    if (-not $line) { return "" }
    return $line.Substring($Key.Length + 1).Trim().Trim('"').Trim("'")
}

# 1. Verify Docker Desktop is installed and running
if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    Write-Host "[ERROR] Docker is not installed." -ForegroundColor Red
    Write-Host "Install Docker Desktop first:" -ForegroundColor Yellow
    Write-Host "  winget install -e --id Docker.DockerDesktop"
    Write-Host "Then restart your terminal/PC, start Docker Desktop, and re-run .\start_production.ps1"
    exit 1
}

docker info *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] Docker Desktop is installed, but the Docker daemon is not running." -ForegroundColor Red
    Write-Host "Start Docker Desktop and re-run .\start_production.ps1" -ForegroundColor Yellow
    exit 1
}

# 2. Validate .env configuration (never prints secret values)
$EnvFile = Join-Path $RepoRoot ".env"
if (-not (Test-Path $EnvFile)) {
    Write-Host "[ERROR] Missing .env at repo root. Copy .env.example to .env and fill in secrets." -ForegroundColor Red
    exit 1
}

$secretKey = Get-EnvValue -FilePath $EnvFile -Key "DJANGO_SECRET_KEY"
$pgPass = Get-EnvValue -FilePath $EnvFile -Key "POSTGRES_PASSWORD"
$llamaKey = Get-EnvValue -FilePath $EnvFile -Key "LLAMA_API_KEY"
$cfToken = Get-EnvValue -FilePath $EnvFile -Key "CLOUDFLARE_TUNNEL_TOKEN"

if (-not $secretKey -or $secretKey -like "replace-with-*") {
    Write-Host "[ERROR] Set a strong random DJANGO_SECRET_KEY in .env." -ForegroundColor Red
    exit 1
}
if (-not $pgPass -or $pgPass -like "replace-with-*") {
    Write-Host "[ERROR] Set a strong random POSTGRES_PASSWORD in .env." -ForegroundColor Red
    exit 1
}

# 3. Optionally start loopback-only llama-server on host port 8080
if (-not $SkipLlama) {
    $listening = Get-NetTCPConnection -LocalPort 8080 -State Listen -ErrorAction SilentlyContinue
    if (-not $listening) {
        $llamaExe = Join-Path $RepoRoot "badminton\llm\llama-server\llama-server.exe"
        $modelPath = Join-Path $RepoRoot "badminton\llm\models\Qwen3.5-4B-UD-Q4_K_XL.gguf"
        $mmprojPath = Join-Path $RepoRoot "badminton\llm\models\mmproj-BF16.gguf"
        if ((Test-Path $llamaExe) -and (Test-Path $modelPath) -and $llamaKey) {
            Write-Host "[INFO] Starting local AI coaching server on 127.0.0.1:8080..." -ForegroundColor Cyan
            $llamaArgs = @(
                "-m", $modelPath,
                "-ngl", "99",
                "-c", "4096",
                "--parallel", "1",
                "--image-max-tokens", "128",
                "--host", "127.0.0.1",
                "--port", "8080",
                "--api-key", $llamaKey
            )
            if (Test-Path $mmprojPath) {
                $llamaArgs = @("-m", $modelPath, "--mmproj", $mmprojPath) + $llamaArgs[2..($llamaArgs.Length - 1)]
            }
            Start-Process -FilePath $llamaExe -ArgumentList $llamaArgs -WindowStyle Minimized
        } else {
            Write-Host "[WARN] Local llama-server binary/model/key not found; skipping." -ForegroundColor Yellow
        }
    } else {
        Write-Host "[INFO] Port 8080 already listening; reusing running AI coaching server." -ForegroundColor Green
    }
}

# 4. Launch PostgreSQL 16 + web (127.0.0.1:8000) + worker (+ optional Cloudflare Tunnel)
if ($Tunnel) {
    if (-not $cfToken) {
        Write-Host "[ERROR] -Tunnel requires CLOUDFLARE_TUNNEL_TOKEN in .env." -ForegroundColor Red
        exit 1
    }
    Write-Host "[INFO] Starting production stack with permanent Cloudflare Tunnel..." -ForegroundColor Cyan
    docker compose --profile tunnel up --build -d
} else {
    Write-Host "[INFO] Starting production stack (PostgreSQL 16 + web + worker)..." -ForegroundColor Cyan
    docker compose up --build -d
}

if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host "[OK] Stack started! Local endpoint: http://127.0.0.1:8000/healthz/" -ForegroundColor Green

# 5. Optional quick no-domain trycloudflare.com HTTPS tunnel for quick demos
if ($QuickTunnel) {
    $netName = (docker network ls --filter "name=internal" --format "{{.Name}}" | Select-Object -First 1)
    if (-not $netName) {
        Write-Host "[ERROR] Could not locate Docker Compose 'internal' network." -ForegroundColor Red
        exit 1
    }
    Write-Host "[INFO] Opening temporary Cloudflare Quick Tunnel to http://web:8000 (Ctrl+C to close)..." -ForegroundColor Cyan
    Write-Host "       Remember to add the generated *.trycloudflare.com host to DJANGO_ALLOWED_HOSTS & DJANGO_CSRF_TRUSTED_ORIGINS in .env." -ForegroundColor Yellow
    docker run --rm --network $netName cloudflare/cloudflared:latest tunnel --no-autoupdate --url http://web:8000
}

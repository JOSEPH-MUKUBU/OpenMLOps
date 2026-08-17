# OpenMLOps — helper PowerShell
param(
    [ValidateSet("up", "down", "data", "train", "monitor", "smoke", "test", "ps")]
    [string]$Command = "up"
)

Set-Location (Split-Path -Parent $PSScriptRoot)

switch ($Command) {
    "up" {
        docker compose up -d --build
        docker compose ps
        Write-Host "`nDashboards:"
        Write-Host "  MLflow     http://localhost:5000  (alias UI http://localhost:5001)"
        Write-Host "  ZenML      http://localhost:8080"
        Write-Host "  MinIO      http://localhost:9001  (minioadmin / minioadmin)"
        Write-Host "  Evidently  http://localhost:8085"
    }
    "down" { docker compose down }
    "ps" { docker compose ps }
    "data" { docker compose exec pipeline-runner python /app/scripts/prepare_dataset.py }
    "train" { docker compose exec pipeline-runner python /app/scripts/run_training.py }
    "monitor" { docker compose exec pipeline-runner python /app/scripts/run_monitoring.py }
    "smoke" { docker compose exec -e TRAIN_MODE=quick -e SKIP_AUTO_RETRAIN=true pipeline-runner python /app/scripts/run_smoke.py }
    "test" { docker compose exec pipeline-runner pytest /app/tests }
}

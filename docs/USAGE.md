# Guide d'utilisation — OpenMLOps

## Prérequis

- Docker Desktop (Windows) ou Docker Engine + Compose v2
- ~8 Go de RAM recommandés (TensorFlow dans `pipeline-runner`)
- Ports libres : 5000, 5001, 8080, 8085, 9000, 9001

## Démarrage

```powershell
cd OpenMLOps
docker compose up -d --build
```

Le premier build télécharge TensorFlow et peut prendre plusieurs minutes.

Attendre que `pipeline-runner` soit `Up`. Vérifier :

```powershell
docker compose ps
docker compose logs pipeline-runner --tail 50
```

## Jeu de données (DVC + MinIO)

```powershell
docker compose exec pipeline-runner python /app/scripts/prepare_dataset.py
```

Cela télécharge CIFAR-10, écrit `data/raw/*.npy`, exécute `dvc add` puis `dvc push` vers MinIO.

## Entraînement

Mode complet (objectif ≥ 75 % d'accuracy) :

```powershell
docker compose exec pipeline-runner python /app/scripts/run_training.py
```

Smoke test CPU (2 epochs, sous-échantillon) :

```powershell
docker compose exec -e TRAIN_MODE=quick pipeline-runner python /app/scripts/run_smoke.py
```

## Monitoring

```powershell
docker compose exec -e SKIP_AUTO_RETRAIN=true pipeline-runner python /app/scripts/run_monitoring.py
```

Le rapport HTML est servi sur http://localhost:8085/drift_report.html

Sans `SKIP_AUTO_RETRAIN`, une dérive simulée relance automatiquement l'entraînement.

## Tests

```powershell
docker compose exec pipeline-runner pytest /app/tests
```

## Configuration

| Fichier | Rôle |
|---------|------|
| `configs/training.yaml` | Split, CNN, epochs, seuils registry |
| `configs/monitoring.yaml` | Simulation de drift, seuils Evidently, mode auto/semi-auto |
| `.env` | Ports, identifiants locaux MinIO/ZenML |

Mode semi-automatique : dans `configs/monitoring.yaml`, `retraining.mode: semi-automatic`.  
La décision est écrite dans `artifacts/retrain_requested.json` sans lancer l'entraînement.

## Helper PowerShell

```powershell
.\scripts\openmlops.ps1 up
.\scripts\openmlops.ps1 data
.\scripts\openmlops.ps1 train
.\scripts\openmlops.ps1 monitor
```

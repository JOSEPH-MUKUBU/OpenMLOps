"""
OpenMLOps
=========
Classification d'images CNN sur CIFAR-10 avec une chaîne MLOps 100 % open source.

Critères de succès
------------------
OS-01  CNN ≥ 75 % d'accuracy test (mode TRAIN_MODE=full, ~15 epochs)
OS-02  Git + DVC (données sur MinIO)
OS-03  Expériences et registry MLflow
OS-04  Deux pipelines ZenML exécutables
OS-05  Dérive Evidently + déclenchement de réentraînement
OS-06  docker compose up déploie l'ensemble
"""

.PHONY: up down logs train monitor smoke test data ps

up:
	docker compose up -d --build

down:
	docker compose down

ps:
	docker compose ps

logs:
	docker compose logs -f --tail=200

data:
	docker compose exec pipeline-runner python /app/scripts/prepare_dataset.py

train:
	docker compose exec pipeline-runner python /app/scripts/run_training.py

monitor:
	docker compose exec pipeline-runner python /app/scripts/run_monitoring.py

smoke:
	docker compose exec -e TRAIN_MODE=quick -e SKIP_AUTO_RETRAIN=true pipeline-runner python /app/scripts/run_smoke.py

test:
	docker compose exec pipeline-runner pytest /app/tests

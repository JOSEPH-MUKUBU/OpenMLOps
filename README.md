# OpenMLOps

**Fait par Joseph Mukubu Kapoya**

**Classification d’images CNN sur CIFAR-10** — pipeline MLOps de bout en bout, 100 % open source et entièrement containerisée.

Du dataset versionné jusqu’à la surveillance en production : ingestion, validation, entraînement, registry, export ONNX, détection de dérive et réentraînement automatique.

[Résultats](#résultats-du-run-réel) · [Graphiques](#graphiques-et-interprétation) · [Démarrage](#démarrage-rapide) · [Architecture](#architecture)

---

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Accuracy](https://img.shields.io/badge/test%20accuracy-82.1%25-success)](#résultats-du-run-réel)
[![ZenML](https://img.shields.io/badge/ZenML-0.73-09090b)](https://zenml.io/)
[![MLflow](https://img.shields.io/badge/MLflow-2.16-0194E2?logo=mlflow&logoColor=white)](https://mlflow.org/)
[![DVC](https://img.shields.io/badge/DVC-3.55-13ADC7?logo=dvc&logoColor=white)](https://dvc.org/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](https://docs.docker.com/compose/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Table des matières

- [Pourquoi ce projet](#pourquoi-ce-projet)
- [Fonctionnalités](#fonctionnalités)
- [Résultats du run réel](#résultats-du-run-réel)
- [Graphiques et interprétation](#graphiques-et-interprétation)
- [Stack technologique](#stack-technologique)
- [Architecture](#architecture)
- [Arborescence](#arborescence)
- [Prérequis](#prérequis)
- [Démarrage rapide](#démarrage-rapide)
- [Dashboards](#dashboards)
- [Pipelines ZenML](#pipelines-zenml)
- [Modèle CNN](#modèle-cnn)
- [Données, DVC et MinIO](#données-dvc-et-minio)
- [Suivi MLflow](#suivi-mlflow)
- [Monitoring et réentraînement](#monitoring-et-réentraînement)
- [Configuration](#configuration)
- [Tests](#tests)
- [Livrables](#livrables)
- [Dépannage](#dépannage)
- [Hors périmètre](#hors-périmètre)
- [Auteur](#auteur)
- [Licence](#licence)

## Pourquoi ce projet

Industrialiser un classificateur d’images ne se limite pas à entraîner un CNN. Il faut versionner les données, tracer les expériences, enregistrer les modèles, les exporter, puis détecter la dérive une fois le modèle en production.

OpenMLOps démontre cette chaîne **sur une machine locale**, sans cloud managé (pas de SageMaker, pas de Vertex AI). Un `docker compose up` déploie l’infrastructure ; les pipelines ZenML orchestrent le cycle de vie.

Jeu de données : **[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)** — 60 000 images 32×32, 10 classes (avion, automobile, oiseau, chat, cerf, chien, grenouille, cheval, bateau, camion).

## Fonctionnalités

| Capacité | Détail |
|----------|--------|
| CNN configurable | Blocs Conv-BN-Pool, dropout, augmentation, ReduceLROnPlateau |
| Objectif qualité | ≥ 75 % d’accuracy test — **atteint à 82,1 %** |
| Versionnage données | DVC + remote S3-compatible **MinIO** |
| Orchestration | Deux pipelines ZenML (8 + 4 étapes), exécutés de bout en bout |
| Tracking | Paramètres, métriques et artefacts dans **MLflow** |
| Registry | Modèle `cifar10-cnn` v1 promu **Production** |
| Export | **ONNX** (3,1 Mo) + TensorFlow SavedModel |
| Drift | **Evidently** : 9/10 features en drift sur la démo simulée |
| Réentraînement | Décision automatique si dérive (désactivable via `SKIP_AUTO_RETRAIN`) |
| Runtime | 100 % Docker Compose — rien n’est exécuté sur l’hôte |

## Résultats du run réel

Run `TRAIN_MODE=full` du 17 août 2026, CPU, 15 epochs, split stratifié 70 / 15 / 15 (9 000 images de test).

| Métrique | Valeur | Seuil / objectif |
|----------|--------|------------------|
| Accuracy test | **82,14 %** | ≥ 75 % (OS-01) |
| Precision macro | 82,99 % | — |
| Recall macro | 82,14 % | — |
| F1-score macro | **81,98 %** | — |
| ROC-AUC (OvR) | **0,984** | — |
| Val accuracy (epoch 15) | 81,77 % | — |
| Durée `pipeline_entrainement` | 23 min 01 s | dont 20 min d’entraînement |
| Durée `monitoring_pipeline` | 11,5 s | drift simulé |
| Tests unitaires | **11 / 11** | — |

| Livrable produit | Statut |
|------------------|--------|
| Dataset DVC poussé sur MinIO (`dvc-data`) | 4 fichiers |
| Expérience MLflow `cifar10-cnn` | params, métriques, artefacts |
| Registry `cifar10-cnn` version 1 | stage Production / alias `champion` |
| Export `exports/cifar10_cnn.onnx` | OK (opset 13, check ONNX Runtime) |
| Rapport Evidently | `reports/drift_report.html` |

Historique d’entraînement (accuracy validation) :

| Epoch | Train acc. | Val acc. | Train loss | Val loss | LR |
|------:|-----------:|---------:|-----------:|---------:|---:|
| 1 | 40,8 % | 55,4 % | 1,74 | 1,24 | 1e-3 |
| 4 | 67,1 % | 71,3 % | 0,94 | 0,83 | 1e-3 |
| 7 | 74,8 % | **77,1 %** | 0,73 | 0,69 | 5e-4 |
| 12 | 78,7 % | 81,2 % | 0,61 | 0,57 | 5e-4 |
| 15 | 80,6 % | **81,8 %** | 0,57 | 0,54 | 5e-4 |

À l’epoch 7, `ReduceLROnPlateau` divise le learning rate par 2 : la validation passe clairement au-dessus de 75 %.

## Graphiques et interprétation

Les figures ci-dessous sont celles générées par le pipeline (`evaluer` + Evidently), copiées dans [`docs/images/`](docs/images/).

### Courbes d’apprentissage

![Courbes d’apprentissage accuracy et loss](docs/images/learning_curves.png)

**Lecture.** Les deux courbes train et val montent ensemble : pas de surapprentissage marqué. L’accuracy train part de ~41 % (hasard ≈ 10 %) et finit à ~81 %, la val la suit et la dépasse même légèrement en fin de run (81,8 %). Le pic de val loss vers l’epoch 5 correspond à un palier, puis la baisse de LR à l’epoch 7 relance la descente. La loss val finale (~0,54) est du même ordre que la loss train (~0,57) : le modèle généralise.

### Matrice de confusion (jeu de test, 9 000 images)

![Matrice de confusion CIFAR-10](docs/images/confusion_matrix.png)

**Lecture.** La diagonale (prédictions correctes) est dominante. Meilleures classes : *frog* (863/900), *automobile* (848), *truck* (833), *ship* (831). Classes difficiles : *cat* (565) et *bird* (569).

Les erreurs sont **sémantiques**, pas aléatoires :

- animaux entre eux : *cat* → *frog* (126) et *dog* (112) ; *bird* → *frog* (130) et *deer* (64) ;
- véhicules : *automobile* ↔ *truck* (~35 chacune) ;
- *airplane* ↔ *ship* (46), formes / fonds souvent bleus.

C’est le comportement attendu d’un CNN from-scratch sur CIFAR-10 32×32 : les textures fines (chat vs chien) se ressemblent.

### Métriques par classe

![Precision, recall et F1 par classe](docs/images/per_class_metrics.png)

**Lecture.** La ligne rouge est le seuil OS-01 (75 %), ici appliqué au F1 par classe (l’objectif officiel reste l’accuracy globale).

| Classe | Precision | Recall | F1 | Commentaire |
|--------|----------:|-------:|---:|-------------|
| automobile | 0,91 | 0,94 | **0,93** | Meilleure classe |
| ship | 0,90 | 0,92 | 0,91 | Très stable |
| truck | 0,89 | 0,93 | 0,91 | Confusion mineure avec automobile |
| horse | 0,89 | 0,85 | 0,87 | Bon équilibre |
| airplane | 0,88 | 0,81 | 0,85 | Quelques confusions ship |
| deer | 0,77 | 0,81 | 0,79 | Au-dessus du seuil |
| frog | 0,65 | **0,96** | 0,77 | Recall élevé, precision basse : le modèle « voit des grenouilles partout » |
| dog | 0,77 | 0,73 | 0,75 | Limite |
| bird | 0,86 | **0,63** | 0,73 | Beaucoup de faux négatifs |
| cat | 0,78 | **0,63** | 0,70 | Classe la plus faible |

*Frog* a le plus fort recall mais la plus faible precision : d’autres animaux sont classés grenouille (visible dans la matrice). *Cat* et *bird* ratent le F1 0,75, sans faire chuter l’accuracy globale sous 82 %.

### Data drift (Evidently, production simulée)

![Scores de drift Wasserstein par feature](docs/images/drift_scores.png)

**Lecture.** La démo injecte du bruit gaussien (σ = 25) et un décalage de luminosité (+40) sur les images « production ». Evidently compare des statistiques d’image (moyennes R/G/B, écarts-types, brightness, contrast) entre le train de référence et ces logs.

| Feature | Drift ? | Score Wasserstein | Interprétation |
|---------|:-------:|------------------:|----------------|
| `target` | non | 0,01 | Les labels de la simulation restent équilibrés |
| `std_r` / `std_g` / `std_b` | oui | ~0,21–0,23 | Le bruit change le contraste local |
| `contrast` | oui | 0,23 | Cohérent avec le bruit |
| `prediction` | oui | 0,59 | Le modèle ne prédit plus la même distribution |
| `mean_b` / `mean_r` / `mean_g` | oui | 0,94–1,11 | Décalage de couleur / exposition |
| `brightness` | oui | **1,11** | Principal levier de la simulation (+40) |

**9 colonnes sur 10** dérivent (share = 90 % > seuil 50 %). L’accuracy « production » tombe à **34,3 %** (chute de 47,9 points vs 82,1 % en test) : data drift **et** concept drift. Le pipeline a donc décidé `retrain_automatic`. Le run de démo a utilisé `SKIP_AUTO_RETRAIN=true` pour ne pas relancer 20 minutes d’entraînement.

Rapport interactif : http://localhost:8085/drift_report.html (stack allumée).

## Stack technologique

| Couche | Technologie | Version | Rôle |
|--------|-------------|---------|------|
| Langage | Python | 3.11 | Modèle et pipelines |
| Deep Learning | TensorFlow / Keras | 2.15 | CNN CIFAR-10 |
| Orchestration | ZenML | 0.73 | Pipelines (orchestrateur **local** dans le runner) |
| Versionnage données | DVC | 3.55 | Pointeurs Git + cache distant |
| Stockage objet | MinIO | RELEASE.2024-10-13 | S3-compatible (DVC, artefacts, rapports) |
| Expériences | MLflow | 2.16 | Tracking, UI, Model Registry |
| Monitoring | Evidently | 0.4 | Rapports de dérive HTML/JSON |
| Export | ONNX / tf2onnx | 1.16 | Modèle portable hors TensorFlow |
| Runtime | Docker Compose | v2 | Isolation et déploiement local |

## Architecture

```mermaid
flowchart TB
  subgraph compose["Réseau Docker openmlops-net"]
    zenml["ZenML Server<br/>:8080"]
    mlflow["MLflow Tracking + UI<br/>:5000 / :5001"]
    minio["MinIO S3<br/>API :9000 · Console :9001"]
    evidently["Evidently nginx<br/>:8085"]
    runner["pipeline-runner<br/>TensorFlow + ZenML client"]
  end

  runner --> zenml
  runner --> mlflow
  runner --> minio
  runner --> evidently
  mlflow --> minio
```

### Cycle de vie

```mermaid
flowchart LR
  A[CIFAR-10] --> B[DVC + MinIO]
  B --> C[pipeline_entrainement]
  C --> D[MLflow Registry]
  D --> E[Export ONNX]
  E --> F[monitoring_pipeline]
  F -->|dérive détectée| C
  F -->|OK| G[modèle maintenu]
```

Les services `zenml-server`, `mlflow-tracking`, `mlflow-ui`, `minio`, `evidently-service` et `pipeline-runner` sont définis dans [`docker-compose.yml`](docker-compose.yml).

Le **tracking métier** (métriques, registry, ONNX) passe par MLflow. ZenML orchestre les étapes dans `pipeline-runner` (store local) ; le serveur ZenML `:8080` reste le dashboard d’infra.

Documentation complémentaire : [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [docs/USAGE.md](docs/USAGE.md)

## Arborescence

```
OpenMLOps/
├── docker-compose.yml
├── configs/
│   ├── training.yaml
│   └── monitoring.yaml
├── docker/
│   ├── Dockerfile.pipeline
│   ├── Dockerfile.mlflow
│   └── entrypoint.py
├── src/
│   ├── cnn_model.py
│   ├── cifar10_loader.py       # téléchargement CIFAR-10 résilient SSL
│   ├── data_utils.py
│   ├── pipelines/
│   └── steps/                  # 12 étapes ZenML
├── scripts/
│   ├── prepare_dataset.py
│   ├── run_training.py
│   ├── run_monitoring.py
│   └── generate_readme_figures.py
├── docs/images/                # graphiques versionnés pour GitHub
├── tests/
├── reports/                    # HTML Evidently (généré)
└── exports/                    # ONNX (volume Docker)
```

Les gros fichiers (`data/raw`, `models`, `exports`, `artifacts`) vivent dans des **volumes Docker Linux**, pas sur le bind-mount Windows (beaucoup plus rapide).

## Prérequis

- **Docker Desktop** (Windows/macOS) ou Docker Engine + Compose v2 (Linux)
- Environ **8 Go de RAM** disponibles (image TensorFlow)
- Ports libres : `5000`, `5001`, `8080`, `8085`, `9000`, `9001`
- Connexion Internet au **premier build** (images + PyPI + CIFAR-10)

Aucun Python n’est requis sur la machine hôte : tout s’exécute dans `pipeline-runner`.

## Démarrage rapide

### 1. Cloner et configurer

```bash
git clone https://github.com/JOSEPH-MUKUBU/OpenMLOps.git
cd OpenMLOps
cp .env.example .env
```

Sous PowerShell : `Copy-Item .env.example .env`

### 2. Démarrer l’infrastructure

```bash
docker compose up -d --build
```

Le **premier build** installe TensorFlow (15 à 30 min). Vérifier :

```bash
docker compose ps
docker compose logs pipeline-runner --tail 40
```

`pipeline-runner` est prêt lorsqu’il affiche `exec: sleep infinity`.

### 3. Dataset (DVC → MinIO)

```bash
docker compose exec pipeline-runner python /app/scripts/prepare_dataset.py
```

### 4. Entraînement

```bash
docker compose exec pipeline-runner python /app/scripts/run_training.py
```

Smoke test : `docker compose exec -e TRAIN_MODE=quick pipeline-runner python /app/scripts/run_smoke.py`

### 5. Monitoring

```bash
docker compose exec -e SKIP_AUTO_RETRAIN=true pipeline-runner python /app/scripts/run_monitoring.py
```

Helper Windows : `.\scripts\openmlops.ps1 up|data|train|monitor|test`  
Linux / macOS : `make up`, `make data`, `make train`, `make monitor`, `make test`.

## Dashboards

| Service | URL | Identifiants |
|---------|-----|----------------|
| MLflow Tracking + UI | http://localhost:5000 | aucun |
| MLflow UI (proxy nginx) | http://localhost:5001 | aucun |
| ZenML | http://localhost:8080 | `admin` / `zenml` |
| MinIO Console | http://localhost:9001 | `minioadmin` / `minioadmin` |
| Evidently | http://localhost:8085/drift_report.html | après le pipeline monitoring |

> Identifiants de **démo locale** uniquement. Ne pas publier les ports.

Dans MLflow après le run : expérience `cifar10-cnn`, run `entrainer_cnn` / `evaluer` / `export_model`, modèle enregistré `cifar10-cnn` v1.

## Pipelines ZenML

### Entraînement — `pipeline_entrainement` (8 étapes)

| # | Étape | Rôle | Durée observée |
|---|--------|------|----------------|
| 1 | `ingest_data` | CIFAR-10 via DVC / MinIO (fallback téléchargement SSL) | 51 s |
| 2 | `valider_donnees` | Schéma 32×32×3, labels 0–9 | 29 s |
| 3 | `donnees_fractionnees` | Split 70/15/15 stratifié, seed 42 | 32 s |
| 4 | `pretraitement` | Pixels `[0, 1]`, one-hot | 24 s |
| 5 | `entrainer_cnn` | CNN + augmentation + logs MLflow | **20 min** |
| 6 | `evaluer` | Accuracy, P/R/F1, matrice, courbes | 10 s |
| 7 | `enregistrer_modele` | Registry Staging / Production | 22 s |
| 8 | `export_model` | ONNX + SavedModel | 9 s |

Fichier : [`src/pipelines/training_pipeline.py`](src/pipelines/training_pipeline.py)

### Monitoring — `monitoring_pipeline` (4 étapes)

| # | Étape | Rôle | Durée observée |
|---|--------|------|----------------|
| 1 | `collect_inference_data` | Logs Parquet + drift simulé | 5,5 s |
| 2 | `run_evidently_report` | HTML + JSON | 3,5 s |
| 3 | `trigger_decision` | Réentraîner / maintenir | 0,3 s |
| 4 | `stocker_monitoring_artifacts` | MinIO + MLflow | 1,8 s |

Fichier : [`src/pipelines/monitoring_pipeline.py`](src/pipelines/monitoring_pipeline.py)

| Mode | Comportement |
|------|----------------|
| `automatic` | Relance `pipeline_entrainement` si drift ou baisse d’accuracy |
| `semi-automatic` | Écrit `artifacts/retrain_requested.json` |
| `SKIP_AUTO_RETRAIN=true` | Rapport + décision, pas de second train |

Seuils : **50 %** de colonnes en drift, ou **−5 points** d’accuracy.

## Modèle CNN

Réseau **from scratch** (pas de transfer learning), configurable dans `configs/training.yaml` :

```
Input 32×32×3
  → [Conv 32 - BN - Conv 32 - BN - MaxPool - Dropout]
  → [Conv 64 - BN - Conv 64 - BN - MaxPool - Dropout]
  → [Conv 128 - BN - Conv 128 - BN - MaxPool - Dropout]
  → Flatten → Dense 256 → BN → Dropout → Softmax 10
```

| Hyperparamètre | Valeur utilisée |
|----------------|-----------------|
| Optimizer | Adam (`lr=0.001`, puis 5e-4) |
| Batch size | 64 |
| Epochs | 15 |
| Augmentation | rotation 10°, translation, flip, zoom |
| Split | 70 / 15 / 15, seed 42 |

## Données, DVC et MinIO

1. Les images ne sont **pas** dans Git.
2. Git versionne les fichiers `.dvc` (checksums).
3. Remote : `s3://dvc-data` sur MinIO (`http://minio:9000`).

| Bucket | Contenu |
|--------|---------|
| `dvc-data` | Dataset CIFAR-10 versionné |
| `mlflow-artifacts` | Runs MLflow, modèles, ONNX |
| `monitoring` | Rapports Evidently et décisions |

## Suivi MLflow

Paramètres : `learning_rate`, `batch_size`, `epochs`, architecture, optimizer, dropout, `train_mode`.

Métriques : accuracy / loss train-val, `test_accuracy`, precision / recall / F1, ROC-AUC OvR.

Artefacts : SavedModel, matrice de confusion, courbes, JSON d’évaluation, ONNX.

| Accuracy test | Stage |
|---------------|--------|
| ≥ 0,75 | Production (`champion`) — **cas du run** |
| ≥ 0,70 | Staging (`challenger`) |
| < 0,70 | None (`candidate`) |

## Monitoring et réentraînement

Evidently ne lit pas les pixels bruts : le pipeline extrait `mean_r/g/b`, `std_*`, `brightness`, `contrast`, plus `target` / `prediction`.

- **Data drift** : décalage des distributions (simulation : bruit + luminosité).
- **Concept drift** : accuracy production vs `artifacts/baseline_metrics.json`.

## Configuration

| Fichier | Rôle |
|---------|------|
| [`configs/training.yaml`](configs/training.yaml) | Split, CNN, epochs, seuils MLflow |
| [`configs/monitoring.yaml`](configs/monitoring.yaml) | Simulation de drift, seuils, mode auto / semi-auto |
| [`.env.example`](.env.example) | Ports et identifiants locaux |

| Variable | Défaut | Effet |
|----------|--------|--------|
| `TRAIN_MODE` | `full` | `quick` = 2 epochs, 8 000 samples |
| `SKIP_AUTO_RETRAIN` | `false` | `true` = pas de relance d’entraînement |

## Tests

```bash
docker compose exec pipeline-runner pytest /app/tests
```

Couverture : validation de schéma, split reproductible, prétraitement, features de drift, logique de déclenchement, forme du CNN. **11 tests passés** sur le run de référence.

Pour régénérer les figures du README :

```bash
docker compose exec pipeline-runner python /app/scripts/generate_readme_figures.py
```

## Livrables

| ID | Livrable | Emplacement |
|----|----------|-------------|
| L-01 | Repository Git | ce dépôt |
| L-02 | Dataset versionné | DVC + MinIO `dvc-data` |
| L-03 | Docker Compose | [`docker-compose.yml`](docker-compose.yml) |
| L-04 | Pipeline entraînement | [`src/pipelines/training_pipeline.py`](src/pipelines/training_pipeline.py) |
| L-05 | Pipeline monitoring | [`src/pipelines/monitoring_pipeline.py`](src/pipelines/monitoring_pipeline.py) |
| L-06 | Modèle | MLflow Registry + ONNX |
| L-07 | Documentation | ce README + [`docs/`](docs/) |
| L-08 | Rapport de dérive | [`reports/drift_report.html`](reports/drift_report.html) |

| ID | Objectif | Résultat du run |
|----|----------|-----------------|
| OS-01 | CNN ≥ 75 % accuracy test | **82,14 %** |
| OS-02 | Git + DVC | 4 fichiers poussés sur MinIO |
| OS-03 | Tracking MLflow | expérience `cifar10-cnn`, registry v1 |
| OS-04 | Deux pipelines ZenML | 8 + 4 étapes exécutées |
| OS-05 | Drift + réentraînement | share 90 %, décision `retrain_automatic` |
| OS-06 | 100 % containerisé | `docker compose up -d --build` |

## Dépannage

**Pip / SSL dans Docker (`CERTIFICATE_VERIFY_FAILED`)**  
Les Dockerfiles installent un `pip.conf` avec `trusted-host` PyPI. CIFAR-10 est téléchargé via [`src/cifar10_loader.py`](src/cifar10_loader.py) (repli sans vérif. SSL si le certificat Toronto échoue).

**`dvc add` : `cannot import name '_DIR_MARK'`**  
Incompatibilité `pathspec` 1.x / DVC 3.55. Le projet pinne `pathspec==0.11.2`.

**Écriture de `images.npy` extrêmement lente sous Windows**  
Le bind-mount NTFS est lent pour ~176 Mo. `data/raw`, `models`, `exports` et `artifacts` sont des **volumes Docker**.

**`CredentialsNotValid` / ZenML login**  
Les pipelines n’utilisent pas le store REST du serveur. [`scripts/zenml_runtime.py`](scripts/zenml_runtime.py) force l’orchestrateur local. MLflow reste la source de vérité des expériences.

**`mlflow-tracking` unhealthy au premier `up`**  
MLflow 2.16 n’a pas l’option `--allowed-hosts` (retirée du compose). Relancer `docker compose up -d`.

**Ports déjà utilisés** : modifier `.env`.

Reset complet : `docker compose down -v`  
Arrêt simple : `docker compose down`

## Hors périmètre

- déploiement cloud managé (SageMaker, Vertex AI, Azure ML) ;
- interface utilisateur métier (hors dashboards MLflow / Evidently / ZenML) ;
- entraînement distribué multi-GPU ;
- CI/CD GitHub Actions (peut être ajouté ultérieurement).

## Auteur

Projet **fait par Joseph Mukubu Kapoya**.

## Licence

MIT — usage, modification et distribution libres, avec conservation de la mention de copyright.  
Copyright (c) 2026 Joseph Mukubu Kapoya.

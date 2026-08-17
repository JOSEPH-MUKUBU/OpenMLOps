# Architecture technique — OpenMLOps

## Vue d'ensemble

OpenMLOps industrialise le cycle de vie d'un classificateur CNN CIFAR-10 :

1. **Données** versionnées par DVC, stockées sur MinIO (S3-compatible)
2. **Entraînement** orchestré par ZenML (8 étapes)
3. **Expériences / registry** dans MLflow
4. **Export** ONNX + SavedModel
5. **Monitoring** Evidently (data drift + concept drift) et déclenchement de réentraînement

Tout s'exécute dans Docker Compose. Aucun service cloud managé n'est requis.

## Diagramme des services

```
┌──────────────────────────────────────────────────────────────────┐
│                     Réseau Docker openmlops-net                    │
│                                                                  │
│  zenml-server:8080     mlflow-tracking:5000     minio:9000/9001  │
│         │                      │                      │          │
│         │               mlflow-ui:5001 (proxy)        │          │
│         │                      │                      │          │
│         └──────────────┬───────┴──────────┬───────────┘          │
│                        │                  │                      │
│                 pipeline-runner           evidently-service:80   │
│                 (ZenML local + TF)        (rapports HTML)        │
└──────────────────────────────────────────────────────────────────┘
```

## Flux d'entraînement (`pipeline_entrainement`)

```
ingest_data (DVC/MinIO)
    → valider_donnees (schéma / intégrité)
    → donnees_fractionnees (70/15/15 stratifié, seed=42)
    → pretraitement (pixels 0-1, labels one-hot)
    → entrainer_cnn (CNN Keras, logs MLflow)
    → evaluer (accuracy, P/R/F1, matrice, courbes)
    → enregistrer_modele (Model Registry, Staging/Production)
    → export_model (ONNX + SavedModel → MinIO)
```

## Flux de monitoring (`monitoring_pipeline`)

```
collect_inference_data (logs Parquet, drift simulé optionnel)
    → run_evidently_report (HTML + JSON)
    → trigger_decision (seuils configurables)
    → stocker_monitoring_artifacts (MinIO + MLflow)
```

Si `retraining.mode: automatic` et qu'une dérive est confirmée, `trigger_decision` relance `pipeline_entrainement`.  
Pour un run de démo sans second entraînement : `SKIP_AUTO_RETRAIN=true`.

## CNN

Blocs `Conv-BN-Conv-BN-Pool-Dropout` avec filtres `[32, 64, 128]`, tête `Dense(256)` et softmax 10 classes.  
L'augmentation (flip, rotation, translation, zoom) est activée par défaut.

Objectif **OS-01** : `TRAIN_MODE=full` (15 epochs, early stopping). En CPU Docker, compter 30 à 90 minutes.

## Stockage

| Bucket MinIO          | Contenu                          |
|-----------------------|----------------------------------|
| `dvc-data`            | Dataset CIFAR-10 versionné DVC   |
| `mlflow-artifacts`    | Artefacts MLflow + export ONNX   |
| `monitoring`          | Rapports Evidently et décisions  |

## Sécurité (périmètre local)

Les identifiants MinIO/ZenML du fichier `.env` sont des **valeurs de démonstration locale**.  
Ne pas exposer ces ports sur Internet sans authentification et secrets dédiés.

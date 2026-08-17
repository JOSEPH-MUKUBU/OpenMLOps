"""Pipeline d'entraînement ZenML — 8 étapes."""
from zenml import pipeline

from src.steps.donnees_fractionnees import donnees_fractionnees
from src.steps.enregistrer_modele import enregistrer_modele
from src.steps.entrainer_cnn import entrainer_cnn
from src.steps.evaluer import evaluer
from src.steps.export_model import export_model
from src.steps.ingest_data import ingest_data
from src.steps.pretraitement import pretraitement
from src.steps.valider_donnees import valider_donnees


@pipeline(enable_cache=False, name="pipeline_entrainement")
def pipeline_entrainement() -> None:
    images, labels = ingest_data()
    images_ok, labels_ok, _rapport = valider_donnees(images, labels)
    x_train, y_train, x_val, y_val, x_test, y_test = donnees_fractionnees(
        images_ok, labels_ok
    )
    x_train_p, y_train_p, x_val_p, y_val_p, x_test_p, y_test_p = pretraitement(
        x_train, y_train, x_val, y_val, x_test, y_test
    )
    model_dir, history = entrainer_cnn(x_train_p, y_train_p, x_val_p, y_val_p)
    evaluation, model_dir = evaluer(model_dir, x_test_p, y_test_p, history)
    registry_info, model_dir = enregistrer_modele(model_dir, evaluation)
    export_model(model_dir, registry_info)

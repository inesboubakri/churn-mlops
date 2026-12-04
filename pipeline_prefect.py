"""Pipeline Prefect : orchestration des étapes du projet ML (churn)."""

import subprocess  # nosec B404
import sys

from prefect import flow, task

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)

DATA_PATH = "Churn_Modelling.csv"
MODEL_PATH = "classifier.joblib"
# Seuls les fichiers du projet sont analysés (évite de scanner venv/)
PROJECT_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]


def run_command(command):
    """Exécute une commande fixe du projet et lève une erreur si elle échoue."""
    subprocess.run(command, check=True)  # nosec B603


# ---------------------------------------------------------------- Tasks
@task(name="Installer les dépendances")
def install_dependencies():
    """Installe les dépendances listées dans requirements.txt."""
    run_command([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


@task(name="Formatage du code")
def format_code():
    """Formate le code du projet avec black."""
    run_command([sys.executable, "-m", "black"] + PROJECT_FILES)


@task(name="Qualité du code")
def check_quality():
    """Vérifie la qualité du code avec flake8."""
    run_command(
        [sys.executable, "-m", "flake8", "--max-line-length=88"] + PROJECT_FILES
    )


@task(name="Sécurité du code")
def check_security():
    """Analyse la sécurité du code avec bandit."""
    run_command([sys.executable, "-m", "bandit", "-q"] + PROJECT_FILES)


@task(name="Tests unitaires")
def run_unit_tests():
    """Exécute les tests unitaires avec pytest."""
    run_command([sys.executable, "-m", "pytest", "-q", "test_model_pipeline.py"])


@task(name="Préparation des données")
def prepare_data_task(path=DATA_PATH):
    """Charge et prétraite les données via prepare_data()."""
    X_train, X_test, y_train, y_test, scaler = prepare_data(path)
    print(f"Données prêtes : train={X_train.shape}, test={X_test.shape}")
    return X_train, X_test, y_train, y_test


@task(name="Entraînement du modèle")
def train_model_task(X_train, y_train):
    """Entraîne le modèle via train_model()."""
    model = train_model(X_train, y_train)
    print("Modèle entraîné :", model)
    return model


@task(name="Sauvegarde du modèle")
def save_model_task(model, path=MODEL_PATH):
    """Sauvegarde le modèle via save_model()."""
    save_model(model, path)


@task(name="Chargement du modèle")
def load_model_task(path=MODEL_PATH):
    """Charge le modèle sauvegardé via load_model()."""
    model = load_model(path)
    print("Modèle chargé :", model)
    return model


@task(name="Évaluation du modèle")
def evaluate_model_task(model, X_test, y_test):
    """Évalue le modèle via evaluate_model()."""
    return evaluate_model(model, X_test, y_test)


@task(name="Lancer l'API FastAPI")
def launch_api():
    """Lance l'API FastAPI avec uvicorn (Ctrl+C pour l'arrêter)."""
    try:
        run_command(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "app:app",
                "--host",
                "127.0.0.1",
                "--port",
                "8000",
            ]
        )
    except KeyboardInterrupt:
        print("API arrêtée.")


# ---------------------------------------------------------------- Flows
@flow(name="code")
def code_flow():
    """Flow : formatage, qualité, sécurité et tests unitaires."""
    format_code()
    check_quality()
    check_security()
    run_unit_tests()


@flow(name="train")
def train_flow():
    """Flow : préparation des données, entraînement et sauvegarde du modèle."""
    X_train, X_test, y_train, y_test = prepare_data_task()
    model = train_model_task(X_train, y_train)
    save_model_task(model)


@flow(name="evaluate")
def evaluate_flow():
    """Flow : chargement du modèle et évaluation."""
    X_train, X_test, y_train, y_test = prepare_data_task()
    model = load_model_task()
    evaluate_model_task(model, X_test, y_test)


@flow(name="api")
def api_flow():
    """Flow : lancement de l'API FastAPI."""
    launch_api()


@flow(name="all")
def all_flow():
    """Flow complet : dépendances, suivi du code, puis pipeline ML."""
    install_dependencies()
    format_code()
    check_quality()
    check_security()
    run_unit_tests()
    X_train, X_test, y_train, y_test = prepare_data_task()
    model = train_model_task(X_train, y_train)
    save_model_task(model)
    evaluate_model_task(model, X_test, y_test)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Pipeline Prefect - Churn")
    parser.add_argument(
        "--flow",
        choices=["all", "code", "train", "entrainement", "evaluate", "api"],
        default="all",
        help="Flow à lancer",
    )
    args = parser.parse_args()

    if args.flow == "all":
        all_flow()
    elif args.flow == "code":
        code_flow()
    elif args.flow in ("train", "entrainement"):
        train_flow()
    elif args.flow == "evaluate":
        evaluate_flow()
    elif args.flow == "api":
        api_flow()

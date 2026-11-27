"""Point d'entrée : exécute les étapes du pipeline via la CLI."""

import argparse
from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)

DATA_PATH = "Churn_Modelling.csv"
MODEL_PATH = "classifier.joblib"


def main():
    parser = argparse.ArgumentParser(description="Pipeline ML - Churn")
    parser.add_argument("--prepare", action="store_true", help="Préparer les données")
    parser.add_argument(
        "--train", action="store_true", help="Entraîner et sauvegarder le modèle"
    )
    parser.add_argument(
        "--evaluate", action="store_true", help="Évaluer le modèle sauvegardé"
    )
    args = parser.parse_args()

    if args.prepare:
        X_train, X_test, _, _, _ = prepare_data(DATA_PATH)
        print(f"Données prêtes : train={X_train.shape}, test={X_test.shape}")

    if args.train:
        X_train, _, y_train, _, _ = prepare_data(DATA_PATH)
        model = train_model(X_train, y_train)
        save_model(model, MODEL_PATH)

    if args.evaluate:
        _, X_test, _, y_test, _ = prepare_data(DATA_PATH)
        model = load_model(MODEL_PATH)
        evaluate_model(model, X_test, y_test)


if __name__ == "__main__":
    main()

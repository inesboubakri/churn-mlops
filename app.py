"""API REST FastAPI exposant la fonction predict()."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_pipeline import FEATURE_NAMES, load_model, predict, prepare_data

DATA_PATH = "Churn_Modelling.csv"
MODEL_PATH = "classifier.joblib"

app = FastAPI(title="API Churn", description="Prédiction du churn clients")

# Chargement au démarrage : modèle sauvegardé + scaler (ajusté sur le train)
try:
    model = load_model(MODEL_PATH)
    _, _, _, _, scaler = prepare_data(DATA_PATH)
except FileNotFoundError as error:
    raise RuntimeError(f"Fichier introuvable : {error}") from error


class Customer(BaseModel):
    """Caractéristiques d'un client."""

    CreditScore: float = Field(..., examples=[619])
    Gender: int = Field(..., description="0 = Female, 1 = Male", examples=[0])
    Age: float = Field(..., examples=[42])
    Tenure: float = Field(..., examples=[2])
    Balance: float = Field(..., examples=[0.0])
    NumOfProducts: float = Field(..., examples=[1])
    HasCrCard: int = Field(..., examples=[1])
    IsActiveMember: int = Field(..., examples=[1])
    EstimatedSalary: float = Field(..., examples=[101348.88])


@app.get("/")
def root():
    """Vérifie que l'API fonctionne."""
    return {"message": "API Churn opérationnelle"}


@app.post("/predict")
def predict_route(customer: Customer):
    """Retourne la prédiction de churn pour un client."""
    try:
        features = [getattr(customer, name) for name in FEATURE_NAMES]
        prediction, probability = predict(model, scaler, features)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Erreur : {error}") from error
    return {
        "prediction": prediction,
        "label": "Va quitter la banque" if prediction == 1 else "Reste client",
        "probability_churn": round(probability, 4),
    }

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


def prepare_data(path, test_size=0.2, random_state=1):
    """Charge le CSV, nettoie, encode, découpe et normalise les données.

    Args:
        path (str): chemin du fichier CSV.
        test_size (float): proportion du jeu de test.
        random_state (int): graine aléatoire.
    Returns:
        tuple: X_train, X_test, y_train, y_test, scaler
    """
    df = pd.read_csv(path)
    if "Exited" not in df.columns:
        raise ValueError("La colonne cible 'Exited' est absente du fichier.")
    df = df.drop_duplicates()

    df["Gender"] = LabelEncoder().fit_transform(df["Gender"])
    df = df.drop(columns=["Surname", "Geography", "RowNumber", "CustomerId"])

    X = df.drop(columns=["Exited"])
    y = df["Exited"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)  # fit sur le train seulement
    X_test = scaler.transform(X_test)  # transform sur le test
    return X_train, X_test, y_train, y_test, scaler


def train_model(X_train, y_train, n_estimators=100, random_state=42):
    """Entraîne un RandomForestClassifier et retourne le modèle.

    Args:
        X_train: caractéristiques d'entraînement.
        y_train: cible d'entraînement.
    Returns:
        RandomForestClassifier entraîné.
    """
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """Évalue le modèle : accuracy, rapport de classification, matrice de confusion.

    Args:
        model: modèle entraîné.
        X_test: caractéristiques de test.
        y_test: cible de test.
    Returns:
        float: accuracy du modèle.
    """
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy : {acc * 100:.2f}%")
    print(classification_report(y_test, y_pred))
    print("Matrice de confusion :\n", confusion_matrix(y_test, y_pred))
    return acc


def save_model(model, path="classifier.joblib"):
    """Sauvegarde le modèle entraîné avec joblib.

    Args:
        model: modèle à sauvegarder.
        path (str): chemin du fichier de sortie.
    """
    joblib.dump(model, path)
    print(f"Modèle sauvegardé dans {path}")


def load_model(path="classifier.joblib"):
    """Charge un modèle sauvegardé avec joblib.

    Args:
        path (str): chemin du fichier du modèle.
    Returns:
        Le modèle chargé.
    """
    return joblib.load(path)


FEATURE_NAMES = [
    "CreditScore",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]


def predict(model, scaler, features):
    """Prédit si un client va quitter la banque (churn).

    Args:
        model: modèle entraîné.
        scaler: StandardScaler ajusté sur les données d'entraînement.
        features (list): 9 valeurs dans l'ordre de FEATURE_NAMES.
    Returns:
        tuple: (prédiction 0/1, probabilité de churn)
    """
    if len(features) != len(FEATURE_NAMES):
        raise ValueError(f"{len(FEATURE_NAMES)} caractéristiques attendues.")
    X = pd.DataFrame([features], columns=FEATURE_NAMES)
    X_scaled = scaler.transform(X)
    prediction = int(model.predict(X_scaled)[0])
    probability = float(model.predict_proba(X_scaled)[0][1])
    return prediction, probability

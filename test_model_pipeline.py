"""Tests unitaires de model_pipeline.py."""
from sklearn.ensemble import RandomForestClassifier

from model_pipeline import prepare_data, train_model, save_model, load_model

DATA_PATH = "Churn_Modelling.csv"


def test_prepare_data_shapes():
    """prepare_data retourne 9 caractéristiques et un split 80/20."""
    X_train, X_test, y_train, y_test, _ = prepare_data(DATA_PATH)
    assert X_train.shape[1] == 9
    assert X_test.shape[1] == 9
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)
    assert len(X_train) > len(X_test)


def test_train_model_returns_random_forest():
    """train_model retourne un RandomForestClassifier entraîné."""
    X_train, X_test, y_train, y_test, _ = prepare_data(DATA_PATH)
    model = train_model(X_train, y_train, n_estimators=10)
    assert isinstance(model, RandomForestClassifier)
    assert len(model.predict(X_test)) == len(y_test)


def test_save_and_load_model(tmp_path):
    """Un modèle sauvegardé puis rechargé donne les mêmes prédictions."""
    X_train, X_test, y_train, y_test, _ = prepare_data(DATA_PATH)
    model = train_model(X_train, y_train, n_estimators=10)
    path = tmp_path / "model.joblib"
    save_model(model, str(path))
    loaded = load_model(str(path))
    assert (model.predict(X_test) == loaded.predict(X_test)).all()

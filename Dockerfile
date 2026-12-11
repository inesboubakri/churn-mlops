# Image légère avec la même version de Python que le venv
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# 1) Dépendances d'abord (couche mise en cache tant que le fichier ne change pas)
COPY requirements-docker.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --default-timeout=300 --retries 10 -r requirements-docker.txt

# 2) Seulement les fichiers nécessaires à l'API
COPY app.py model_pipeline.py Churn_Modelling.csv classifier.joblib ./

EXPOSE 8000

# 3) Lancement de FastAPI (0.0.0.0 pour être joignable depuis l'extérieur du conteneur)
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]

"""Déploiements Prefect : lancement planifié des flows une fois par jour."""

from prefect import serve

from pipeline_prefect import all_flow, train_flow, evaluate_flow, code_flow, cd_flow

if __name__ == "__main__":
    deployments = [
        # Tous les jours à 08:00
        all_flow.to_deployment(name="ml-pipeline-all", cron="0 8 * * *"),
        # Tous les jours à 09:00
        train_flow.to_deployment(name="ml-pipeline-train", cron="0 9 * * *"),
        # Sans planification : lancés à la demande
        evaluate_flow.to_deployment(name="ml-pipeline-evaluate"),
        code_flow.to_deployment(name="ml-pipeline-code"),
        # CD : à la demande (build + push + déploiement)
        cd_flow.to_deployment(name="ml-pipeline-cd"),
    ]
    serve(*deployments)

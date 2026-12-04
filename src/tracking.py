# Versionamiento opcional con MLflow (se activa con: python train.py --mlflow)
from src.config import MLFLOW_EXPERIMENT_NAME, MLFLOW_TRACKING_URL, PRIMARY_METRIC


def log_to_mlflow(ev, cuts_df):
    import mlflow
    import mlflow.sklearn

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URL)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    # Un run por configuración, con la métrica de cada corte y el promedio
    for (modelo, config), grp in ev.results.groupby(["modelo", "config"], sort=False):
        with mlflow.start_run(run_name=f"{modelo} | {config}"):
            mlflow.set_tag("etapa", "validacion_temporal")
            mlflow.log_param("modelo", modelo)
            mlflow.log_params({k.replace("model__", ""): v for k, v in grp["params"].iloc[0].items()})
            for i, (_, r) in enumerate(grp.iterrows()):
                for m in ["roc_auc", "balanced_accuracy", "f1", "recall", "precision"]:
                    mlflow.log_metric(m, float(r[m]), step=i + 1)   # step = número de corte
            mlflow.log_metric(f"{PRIMARY_METRIC}_mean", float(grp[PRIMARY_METRIC].mean()))

    # Modelo final registrado como artefacto
    with mlflow.start_run(run_name=f"FINAL | {ev.chosen['modelo']}"):
        mlflow.set_tag("etapa", "prueba_final")
        mlflow.log_param("modelo", ev.chosen["modelo"])
        mlflow.log_param("config", ev.chosen["config"])
        mlflow.log_metrics({f"test_{k}": float(v) for k, v in ev.final_metrics.items()})
        mlflow.log_text(cuts_df.to_csv(index=False), "cortes.csv")
        fmt = mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE   # skops rechaza tipos de numpy
        try:                                   # MLflow 3.x
            mlflow.sklearn.log_model(ev.final_model, name="modelo_p24h", serialization_format=fmt)
        except TypeError:                      # MLflow 2.x
            mlflow.sklearn.log_model(ev.final_model, artifact_path="modelo_p24h", serialization_format=fmt)
    print(f"MLflow: runs guardados en '{MLFLOW_TRACKING_URL}' (experimento {MLFLOW_EXPERIMENT_NAME}). "
          f"Visualiza con: mlflow ui --backend-store-uri {MLFLOW_TRACKING_URL}")

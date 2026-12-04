# PARA EL USUARIO: python train.py [--data RUTA] [--models "KNN,SVM lineal"] [--mlflow] [--no-readme]
import argparse
import time
import warnings
from pathlib import Path

from src.config import CACHE, PRIMARY_METRIC, TARGET
from src.evaluation import ModelEvaluation
from src.io import Dataset
from src.models import MODELS
from src.report import write_reports
from src.temporal_split import describe_cuts, make_temporal_splits

warnings.filterwarnings("ignore", category=UserWarning)   # avisos de categorías nuevas en OHE


def train(data: Path = CACHE, models=None, use_mlflow=False, update_readme=True):
    t0 = time.time()

    # 1. Datos + target P_24h (ordenados cronológicamente)
    data = Path(data)
    df = Dataset(cache=data).load_df_target()
    print(f"Solicitudes con target: {len(df):,} · {df['created_date'].min():%Y-%m-%d} a "
          f"{df['created_date'].max():%Y-%m-%d} · P_24h = 1 en {100 * df[TARGET].mean():.1f} %")

    # 2. Validación temporal (incluye verificación anti-fuga de cada corte)
    cv_cuts, final_cut = make_temporal_splits(df)
    cuts_df = describe_cuts(df, cv_cuts, final_cut)
    print("\nCortes temporales (todas las verificaciones pasaron):")
    print(cuts_df.iloc[:, :7].to_string(index=False))

    # 3. Búsqueda de hiperparámetros: mismos cortes para todos los modelos
    print(f"\nBúsqueda de hiperparámetros (métrica principal: {PRIMARY_METRIC}):")
    ev = ModelEvaluation(df, cv_cuts, final_cut)
    if models and "Referencia (Dummy)" not in models:
        models = ["Referencia (Dummy)"] + models
    ev.tune_all(models)
    ev.summarize()
    print("\nMejor configuración por modelo (promedio en validación):")
    print(ev.best_per_model()[["modelo", "config", f"{PRIMARY_METRIC}_mean",
                               f"{PRIMARY_METRIC}_std"]].to_string(index=False))

    # 4. Elección y evaluación única en el bloque de prueba reservado
    chosen = ev.choose()
    ev.final_test()
    print(f"\nModelo elegido: {chosen['modelo']} ({chosen['config']})")
    print("Prueba final:", {k: round(v, 3) for k, v in ev.final_metrics.items()})
    print("Matriz de confusión [[VN, FP], [FN, VP]]:", ev.final_cm.tolist())

    # 5. Informe (README + reports/) y MLflow opcional
    note = "" if data.resolve() == CACHE.resolve() else f" · fuente: `{data.name}`"
    write_reports(ev, cuts_df, len(df), update_readme=update_readme, source_note=note)
    if use_mlflow:
        from src.tracking import log_to_mlflow
        log_to_mlflow(ev, cuts_df)
    print(f"\nListo en {time.time() - t0:.0f} s. Resultados en reports/ y README.md")
    return ev


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="NYC 311: ¿se cierra en < 24 h? (validación temporal)")
    p.add_argument("--data", default=CACHE, help="ruta a la caché JSON (por defecto src/data/...)")
    p.add_argument("--models", default=None,
                   help=f"subconjunto separado por comas. Opciones: {', '.join(MODELS)}")
    p.add_argument("--mlflow", action="store_true", help="registrar runs y modelo en MLflow")
    p.add_argument("--no-readme", action="store_true", help="no reescribir las tablas del README")
    a = p.parse_args()
    train(data=a.data, models=[m.strip() for m in a.models.split(",")] if a.models else None,
          use_mlflow=a.mlflow, update_readme=not a.no_readme)

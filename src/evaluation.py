# Búsqueda de hiperparámetros con los MISMOS cortes temporales para todos los modelos
import time

import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, make_scorer, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import GridSearchCV

from src.config import CAT_FEATURES, N_JOBS, NUM_FEATURES, PRIMARY_METRIC, TARGET
from src.models import MODELS, make_pipeline, model_grid

SCORERS = {
    "roc_auc": "roc_auc",
    "balanced_accuracy": "balanced_accuracy",
    "f1": make_scorer(f1_score, zero_division=0),
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "accuracy": "accuracy",
}
METRICS = list(SCORERS)


def _scores(model, X):
    """Puntaje continuo para ROC-AUC: probabilidad si existe, si no decision_function."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def compute_metrics(y_true, y_pred, y_score) -> dict:
    return {
        "roc_auc": roc_auc_score(y_true, y_score),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
    }


def _params_str(params: dict) -> str:
    return ", ".join(f"{k.replace('model__', '')}={v}" for k, v in params.items()) or "—"


class ModelEvaluation:
    """
    Argumentos:
        df       - DataFrame ordenado con features y target
        cv_cuts  - cortes de validación (src.temporal_split)
        final_cut- ventana de entrenamiento final + bloque de prueba
    """

    def __init__(self, df: pd.DataFrame, cv_cuts, final_cut):
        self.X = df[NUM_FEATURES + CAT_FEATURES]
        self.y = df[TARGET]
        self.cv_cuts = cv_cuts
        self.final_cut = final_cut
        # Lista explícita (train_idx, val_idx): GridSearchCV usa exactamente estos cortes
        self.cv = [(c.train_idx, c.val_idx) for c in cv_cuts]

    # ------------------------------------------------------------ validación
    def tune_all(self, model_names=None) -> pd.DataFrame:
        """Devuelve una fila por (modelo, configuración, corte) con todas las métricas."""
        rows = []
        for name in model_names or MODELS:
            t0 = time.time()
            search = GridSearchCV(make_pipeline(clone(MODELS[name]["estimator"])),
                                  param_grid=model_grid(name), scoring=SCORERS,
                                  cv=self.cv, refit=False, n_jobs=N_JOBS, error_score="raise")
            search.fit(self.X, self.y)
            res = search.cv_results_
            for i, params in enumerate(res["params"]):
                for k, cut in enumerate(self.cv_cuts):
                    row = {"modelo": name, "config": _params_str(params),
                           "params": params, "corte": cut.name}
                    for m in METRICS:
                        row[m] = res[f"split{k}_test_{m}"][i]
                    rows.append(row)
            n_cfg = len(res["params"])
            print(f"  {name:<28} {n_cfg:>2} configuraciones x {len(self.cv)} cortes "
                  f"({time.time() - t0:.1f} s)")
        self.results = pd.DataFrame(rows)
        return self.results

    def summarize(self) -> pd.DataFrame:
        """Promedio y desviación por configuración; ordena por la métrica principal."""
        g = self.results.groupby(["modelo", "config"], sort=False)
        summary = g[METRICS].mean().add_suffix("_mean")
        summary[f"{PRIMARY_METRIC}_std"] = g[PRIMARY_METRIC].std()
        summary["params"] = g["params"].first()
        summary = summary.reset_index().sort_values(
            [f"{PRIMARY_METRIC}_mean", f"{PRIMARY_METRIC}_std"], ascending=[False, True])
        self.summary = summary
        return summary

    def best_per_model(self) -> pd.DataFrame:
        return self.summary.groupby("modelo", sort=False).head(1).reset_index(drop=True)

    def choose(self) -> pd.Series:
        """Mejor configuración global (excluye la referencia)."""
        best = self.best_per_model()
        self.chosen = best[~best["modelo"].str.startswith("Referencia")].iloc[0]
        return self.chosen

    # ------------------------------------------------------------ prueba final
    def _fit_eval(self, name, params):
        cut = self.final_cut
        model = make_pipeline(clone(MODELS[name]["estimator"])).set_params(**params)
        Xtr, ytr = self.X.iloc[cut.train_idx], self.y.iloc[cut.train_idx]
        Xte, yte = self.X.iloc[cut.val_idx], self.y.iloc[cut.val_idx]
        model.fit(Xtr, ytr)
        y_pred = model.predict(Xte)
        metrics = compute_metrics(yte, y_pred, _scores(model, Xte))
        cm = confusion_matrix(yte, y_pred, labels=[0, 1])
        return model, metrics, cm

    def final_test(self):
        """Reentrena el modelo elegido (y la referencia) en la ventana final y evalúa en prueba."""
        name, params = self.chosen["modelo"], self.chosen["params"]
        self.final_model, self.final_metrics, self.final_cm = self._fit_eval(name, params)
        _, self.baseline_metrics, self.baseline_cm = self._fit_eval("Referencia (Dummy)", {})
        return self.final_model, self.final_metrics, self.final_cm

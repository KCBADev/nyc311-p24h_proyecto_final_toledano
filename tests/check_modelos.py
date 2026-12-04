"""Verificación de GAEL (modelos). Uso: py tests/check_modelos.py
Entrena cada modelo (configuración por defecto) en el Corte 1 y mide ROC-AUC en su validación."""
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sklearn.metrics import roc_auc_score  # noqa: E402

from src.config import CAT_FEATURES, NUM_FEATURES, TARGET  # noqa: E402
from src.io import Dataset  # noqa: E402
from src.models import MODELS, make_pipeline  # noqa: E402
from src.temporal_split import make_temporal_splits  # noqa: E402

warnings.filterwarnings("ignore")
df = Dataset().load_df_target()
cv, _ = make_temporal_splits(df)
c = cv[0]
X, y = df[NUM_FEATURES + CAT_FEATURES], df[TARGET]
Xtr, ytr, Xva, yva = X.iloc[c.train_idx], y.iloc[c.train_idx], X.iloc[c.val_idx], y.iloc[c.val_idx]

pre = make_pipeline(MODELS["Regresión logística"]["estimator"]).named_steps["preprocessor"].fit(Xtr)
lineas = [f"Columnas después del preprocesamiento (Corte 1): {pre.transform(Xtr).shape[1]}", ""]
for name, spec in MODELS.items():
    t0 = time.time()
    m = make_pipeline(spec["estimator"]).fit(Xtr, ytr)
    s = m.predict_proba(Xva)[:, 1] if hasattr(m, "predict_proba") else m.decision_function(Xva)
    lineas.append(f"{name:<28} ROC-AUC = {roc_auc_score(yva, s):.3f}   ({time.time() - t0:.1f} s)")
print("\n".join(lineas))

out = Path(__file__).resolve().parent.parent / "docs" / "verificacion_modelos.md"
out.write_text(
    f"# Verificación de modelos (Gael)\n\n_Ejecutado el {datetime.now():%Y-%m-%d %H:%M} con `py tests/check_modelos.py`. "
    "Configuración por defecto de cada modelo, entrenado en el Corte 1._\n\n"
    "```\n" + "\n".join(lineas) + "\n```\n\n## Comentario\n\n"
    "_(Escribe aquí 3–5 líneas: qué modelo esperabas que ganara y por qué, por qué KNN sufre con variables "
    "one-hot, y por qué se usa SVM lineal en lugar de SVM con kernel RBF.)_\n", encoding="utf-8")
print(f"\nArchivo generado: {out}")

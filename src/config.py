# Configuración central del experimento (todas las decisiones en un solo lugar)
from pathlib import Path

# ---------------------------------------------------------------- General
SEED = 42
ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"
README = ROOT / "README.md"

# ---------------------------------------------------------------- API (misma consulta que en el tema 05)
API = "https://data.cityofnewyork.us/resource/erm2-nwe9.json"
COLUMNS = ["unique_key", "created_date", "closed_date", "complaint_type",
           "borough", "open_data_channel_type", "location_type"]
QUERY = {
    "$select": ",".join(COLUMNS),
    "$where": "created_date >= '2025-01-01T00:00:00' AND "
              "created_date < '2025-02-01T00:00:00' AND unique_key like '%0'",
    "$order": "created_date ASC, unique_key ASC",
}
# Misma ubicación que en el tema 05: si ya tienen la caché, sólo cópienla aquí.
CACHE = Path(__file__).resolve().parent / "data" / "nyc311_enero2025.json"

# ---------------------------------------------------------------- Target
TARGET = "P_24h"
HORIZON_HOURS = 24          # P_24h = 1 si closed_date - created_date < 24 h
MIN_SECONDS = 150           # filtro de clase: descarta cierres "instantáneos" (<= 150 s)
# En clase se eliminan las solicitudes sin closed_date. Si se pone True, una solicitud
# sin cerrar cuyo plazo de 24 h ya venció se etiqueta como 0 (cierre tardío).
TREAT_OPEN_AS_LATE = False

# ---------------------------------------------------------------- Variables disponibles AL REGISTRAR la solicitud
CAT_FEATURES = ["complaint_type", "borough", "open_data_channel_type", "location_type", "weekday"]
NUM_FEATURES = ["hour"]
# Columnas que NUNCA pueden entrar como predictoras (sólo se conocen después del registro)
FORBIDDEN_FEATURES = ["closed_date", "Diff", TARGET, "label_known_at"]

# ---------------------------------------------------------------- Validación temporal (por días completos)
TEST_DAYS = 7        # último bloque de días reservado como prueba final
N_SPLITS = 3         # cortes de entrenamiento/validación
VAL_DAYS = 4         # días de validación por corte
GAP_DAYS = 1         # embargo entre entrenamiento y validación (= horizonte de 24 h)
TRAIN_DAYS = 10      # ventana deslizante; None = ventana expansiva

# ---------------------------------------------------------------- Preprocesamiento
MIN_CATEGORY_FREQ = 20   # categorías con menos casos en el TRAIN del corte -> "infrequent"

# ---------------------------------------------------------------- Selección de modelo
PRIMARY_METRIC = "roc_auc"   # definida ANTES de ver resultados (ver README)
SECONDARY_METRICS = ["balanced_accuracy", "f1", "precision", "recall", "accuracy"]
N_JOBS = -1

# ---------------------------------------------------------------- MLflow (opcional, se activa con --mlflow)
# MLflow 3 ya no recomienda el backend de archivos ("mlruns/"): se usa SQLite local
MLFLOW_TRACKING_URL = "sqlite:///mlflow.db"
#MLFLOW_TRACKING_URL = "http://mlflow.vanotole-lab.com"   # servidor del curso
MLFLOW_EXPERIMENT_NAME = "nyc311_p24h_temporal"

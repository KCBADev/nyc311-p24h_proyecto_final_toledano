# Catálogo de modelos: pipeline, rejilla de hiperparámetros y justificación
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.config import SEED
from src.preprocessor import build_preprocessor


def make_pipeline(estimator) -> Pipeline:
    return Pipeline([("preprocessor", build_preprocessor()), ("model", estimator)])


# Cada entrada: estimador base, rejilla (claves sin prefijo), ventaja y limitación esperadas.
MODELS = {
    "Referencia (Dummy)": {
        "estimator": DummyClassifier(strategy="prior"),
        "grid": {},
        "ventaja": "Predice siempre la clase mayoritaria del entrenamiento del corte (y su "
                   "proporción como probabilidad). Es el piso: cualquier modelo útil debe superarla.",
        "limitacion": "No usa ninguna variable; su ROC-AUC es 0.5 por construcción.",
    },
    "Regresión logística": {
        "estimator": LogisticRegression(max_iter=2000, solver="lbfgs"),
        "grid": {"C": [0.01, 0.1, 1.0, 10.0], "class_weight": [None, "balanced"]},
        "ventaja": "Con variables casi todas one-hot es rápida, estable y da probabilidades "
                   "bien calibradas; el efecto de cada tipo de queja/canal es interpretable.",
        "limitacion": "Sólo efectos aditivos: no capta interacciones (p. ej. un tipo de queja "
                      "que se cierra rápido sólo en cierto borough u hora) salvo que se creen a mano.",
    },
    "Bosque aleatorio": {
        "estimator": RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1),
        "grid": {"max_depth": [12, None], "min_samples_leaf": [1, 10],
                 "class_weight": [None, "balanced_subsample"]},
        "ventaja": "Captura interacciones no lineales entre tipo de queja, borough, canal y hora "
                   "sin ingeniería manual; robusto a variables irrelevantes.",
        "limitacion": "Con muchas columnas one-hot dispersas cada árbol ve pocas señales útiles; "
                      "tiende a sobreajustar ventanas cortas y sus probabilidades no están calibradas.",
    },
    "Gradient boosting (HistGB)": {
        "estimator": HistGradientBoostingClassifier(max_iter=200, random_state=SEED,
                                                    early_stopping=False),
        "grid": {"learning_rate": [0.05, 0.1], "max_depth": [None, 6],
                 "l2_regularization": [0.0, 1.0]},
        "ventaja": "Suele ser el más fuerte en datos tabulares; modela interacciones y es "
                   "rápido incluso con decenas de miles de filas.",
        "limitacion": "Más hiperparámetros sensibles; si cambia la mezcla de quejas entre "
                      "semanas (deriva), puede sobreajustar patrones de la ventana de entrenamiento.",
    },
    "SVM lineal": {
        "estimator": LinearSVC(random_state=SEED, max_iter=5000),
        "grid": {"C": [0.01, 0.1, 1.0], "class_weight": [None, "balanced"]},
        "ventaja": "Maximiza el margen y escala bien a muchas columnas one-hot; se usa la versión "
                   "lineal porque SVC con kernel RBF es O(n²) y no es viable con este volumen.",
        "limitacion": "Frontera lineal (mismas limitaciones que la logística) y no entrega "
                      "probabilidades; el ROC-AUC se calcula con decision_function.",
    },
    "KNN": {
        "estimator": KNeighborsClassifier(),
        "grid": {"n_neighbors": [15, 51, 151], "weights": ["uniform", "distance"]},
        "ventaja": "No paramétrico: si solicitudes 'parecidas' (mismo tipo, zona, canal) se "
                   "cierran igual, lo aprende sin suponer una forma funcional.",
        "limitacion": "Distancias poco informativas sobre vectores one-hot (todas las categorías "
                      "distintas están 'igual de lejos'); predecir es lento y sensible a la escala.",
    },
}


def model_grid(name: str) -> dict:
    """Rejilla con el prefijo del paso 'model' del pipeline."""
    return {f"model__{k}": v for k, v in MODELS[name]["grid"].items()}

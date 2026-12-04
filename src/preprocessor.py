# Preprocesamiento: se ajusta DENTRO del pipeline, sólo con el entrenamiento de cada corte
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CAT_FEATURES, MIN_CATEGORY_FREQ, NUM_FEATURES


def build_preprocessor() -> ColumnTransformer:
    """
    Cambios respecto al tema 05 (y por qué):
      * Numérica (hour): imputación por mediana en vez de KNNImputer. `hour` se deriva
        de created_date y nunca falta; KNN no aporta y es caro de recalcular en cada
        corte y configuración.
      * Categóricas: OneHotEncoder con min_frequency. complaint_type tiene cientos de
        valores, muchos con muy pocos casos; agruparlos en "infrequent" (calculado
        con el entrenamiento del corte) reduce ruido y dimensión, y las categorías
        nuevas que aparecen en validación se tratan como infrecuentes en lugar de
        romper el modelo.
      * El escalado se mantiene (necesario para LR, SVM y KNN; neutro para árboles).
    """
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="sin_dato")),
        ("encoder", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                  min_frequency=MIN_CATEGORY_FREQ,
                                  sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, NUM_FEATURES),
        ("cat", categorical, CAT_FEATURES),
    ])

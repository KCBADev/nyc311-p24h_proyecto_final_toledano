# Validación temporal: bloque de prueba final + cortes con ventana deslizante
#
# Se usa sklearn.model_selection.TimeSeriesSplit, pero aplicado sobre la lista de DÍAS
# (no sobre filas) para que ningún día quede partido entre entrenamiento y validación.
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from src.config import (FORBIDDEN_FEATURES, GAP_DAYS, N_SPLITS, TARGET, TEST_DAYS,
                        TRAIN_DAYS, VAL_DAYS, CAT_FEATURES, NUM_FEATURES)


@dataclass
class Cut:
    name: str
    train_idx: np.ndarray
    val_idx: np.ndarray
    train_days: tuple       # (primer día, último día)
    val_days: tuple
    cutoff: pd.Timestamp    # instante en que "se hace" el entrenamiento (inicio de validación)


def _rows_in(day: pd.Series, days) -> np.ndarray:
    return np.flatnonzero(day.isin(days).to_numpy())


def make_temporal_splits(df: pd.DataFrame):
    """
    df debe venir ordenado por created_date (Dataset.load_df_target ya lo hace).

    Returns:
        cv_cuts   - lista de Cut para validación (índices posicionales sobre df)
        final_cut - Cut con la ventana de entrenamiento final y el bloque de prueba
    """
    if not df["created_date"].is_monotonic_increasing:
        raise ValueError("df debe estar ordenado por created_date")

    day = df["created_date"].dt.normalize()
    days = np.array(sorted(day.unique()))
    if len(days) < TEST_DAYS + N_SPLITS * VAL_DAYS + GAP_DAYS + 1:
        raise ValueError(f"Sólo hay {len(days)} días; no alcanzan para la configuración elegida.")

    dev_days, test_days = days[:-TEST_DAYS], days[-TEST_DAYS:]

    # TimeSeriesSplit sobre el arreglo de días de desarrollo
    tss = TimeSeriesSplit(n_splits=N_SPLITS, test_size=VAL_DAYS, gap=GAP_DAYS,
                          max_train_size=TRAIN_DAYS)
    cv_cuts = []
    for k, (tr, va) in enumerate(tss.split(dev_days), start=1):
        tr_days, va_days = dev_days[tr], dev_days[va]
        cv_cuts.append(Cut(
            name=f"Corte {k}",
            train_idx=_rows_in(day, tr_days), val_idx=_rows_in(day, va_days),
            train_days=(tr_days[0], tr_days[-1]), val_days=(va_days[0], va_days[-1]),
            cutoff=pd.Timestamp(va_days[0]),
        ))

    # Entrenamiento final: misma longitud de ventana y mismo embargo antes de la prueba
    n_train = TRAIN_DAYS if TRAIN_DAYS else len(dev_days) - GAP_DAYS
    end = len(dev_days) - GAP_DAYS
    final_train_days = dev_days[max(0, end - n_train):end]
    final_cut = Cut(
        name="Prueba final",
        train_idx=_rows_in(day, final_train_days), val_idx=_rows_in(day, test_days),
        train_days=(final_train_days[0], final_train_days[-1]),
        val_days=(test_days[0], test_days[-1]),
        cutoff=pd.Timestamp(test_days[0]),
    )

    for cut in cv_cuts + [final_cut]:
        verify_cut(df, cut)
    return cv_cuts, final_cut


def verify_cut(df: pd.DataFrame, cut: Cut) -> None:
    """
    Comprobaciones anti-fuga para un corte:
      1. Todo el entrenamiento ocurre antes de la validación/prueba.
      2. Cada etiqueta de entrenamiento ya se conocía en el instante del corte:
         label_known_at = created_date + 24 h <= cutoff.
         (Si cerró antes de 24 h la etiqueta es 1 y ya ocurrió; si no, es 0 y
          quedó determinada al cumplirse las 24 h.)
      3. Ninguna variable posterior al registro (closed_date, Diff, ...) es predictora.
    """
    tr, va = df.iloc[cut.train_idx], df.iloc[cut.val_idx]
    assert tr["created_date"].max() < va["created_date"].min(), f"{cut.name}: traslape temporal"
    assert (tr["label_known_at"] <= cut.cutoff).all(), f"{cut.name}: etiqueta aún desconocida"
    positives = tr[tr[TARGET] == 1]
    assert (positives["closed_date"] <= cut.cutoff).all(), f"{cut.name}: cierre posterior al corte"
    assert not set(FORBIDDEN_FEATURES) & set(CAT_FEATURES + NUM_FEATURES), "variable prohibida"


def describe_cuts(df: pd.DataFrame, cv_cuts, final_cut) -> pd.DataFrame:
    """Tabla con fechas, tamaños y tasa de P_24h de cada corte (para el README)."""
    fmt = lambda a, b: f"{pd.Timestamp(a):%Y-%m-%d} → {pd.Timestamp(b):%Y-%m-%d}"
    rows = []
    for cut in cv_cuts + [final_cut]:
        tr, va = df.iloc[cut.train_idx], df.iloc[cut.val_idx]
        rows.append({
            "Corte": cut.name,
            "Entrenamiento (días)": fmt(*cut.train_days),
            "n entrenamiento": len(tr),
            "% P_24h entrenamiento": f"{100 * tr[TARGET].mean():.1f}",
            "Validación / prueba (días)": fmt(*cut.val_days),
            "n validación / prueba": len(va),
            "% P_24h validación / prueba": f"{100 * va[TARGET].mean():.1f}",
            "Última etiqueta de entrenamiento conocida": f"{tr['label_known_at'].max():%Y-%m-%d %H:%M}",
            "Verificación": "OK",
        })
    return pd.DataFrame(rows)

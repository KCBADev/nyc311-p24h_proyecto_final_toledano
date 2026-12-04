# Construcción del target P_24h (como en clase) + momento en que la etiqueta se conoce
import numpy as np
import pandas as pd

from src.config import HORIZON_HOURS, MIN_SECONDS, TARGET, TREAT_OPEN_AS_LATE


def make_target(df: pd.DataFrame, extracted_at: str | None = None) -> pd.DataFrame:
    """
    P_24h = 1 si la solicitud se cerró en menos de 24 h desde su registro, 0 si no.

    Igual que en clase:
      * Diff = closed_date - created_date
      * se descartan registros con Diff <= 150 s (cierres administrativos/duplicados,
        y también cierres con fecha anterior a la de creación)
      * P_24h = 0 si Diff.days > 0 (>= 24 h), 1 en otro caso

    Además se agrega `label_known_at` = created_date + 24 h: es el primer instante en el
    que la etiqueta queda determinada (si a esa hora ya cerró -> 1; si no -> 0 pase lo
    que pase después). Se usa para verificar que en cada corte temporal sólo se entrene
    con etiquetas que ya se conocían.
    """
    df = df.copy()
    df["created_date"] = pd.to_datetime(df["created_date"])
    df["closed_date"] = pd.to_datetime(df["closed_date"])
    df["Diff"] = df["closed_date"] - df["created_date"]

    horizon = pd.Timedelta(hours=HORIZON_HOURS)
    closed_ok = df["Diff"].dt.total_seconds() > MIN_SECONDS

    if TREAT_OPEN_AS_LATE:
        # Variante opcional: sin cerrar y con el plazo vencido al extraer => 0
        # created_date viene en hora local de NY (sin zona); la extracción viene en UTC
        cutoff = (pd.Timestamp(extracted_at).tz_convert("America/New_York").tz_localize(None)
                  if extracted_at else df["created_date"].max())
        open_late = df["closed_date"].isna() & (df["created_date"] + horizon <= cutoff)
        df = df[closed_ok | open_late].copy()
    else:
        df = df[closed_ok].copy()

    df[TARGET] = np.where(df["Diff"].dt.days > 0, 0, 1)   # regla de clase
    df.loc[df["closed_date"].isna(), TARGET] = 0          # sólo aplica con TREAT_OPEN_AS_LATE
    df[TARGET] = df[TARGET].astype(int)

    df["label_known_at"] = df["created_date"] + horizon

    # Variables derivadas que SÍ se conocen al momento del registro
    df["hour"] = df["created_date"].dt.hour
    df["weekday"] = df["created_date"].dt.day_name()
    return df

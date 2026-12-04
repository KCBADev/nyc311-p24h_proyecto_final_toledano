"""Verificación de DIEGO (datos y target). Uso: py tests/check_datos.py"""
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.io import Dataset  # noqa: E402

ds = Dataset()
raw = ds.load_df()
c, d = pd.to_datetime(raw["created_date"]), pd.to_datetime(raw["closed_date"])
secs = (d - c).dt.total_seconds()
df = ds.load_df_target()

lineas = [
    f"Filas descargadas (enero 2025, unique_key termina en 0): {len(raw):,}",
    f"Sin closed_date (se eliminan): {d.isna().sum():,}",
    f"Con Diff <= 150 s (se eliminan): {(secs <= 150).sum():,}  (cierre antes de la creación: {(secs < 0).sum():,})",
    f"Solicitudes finales con target: {len(df):,}",
    f"P_24h = 1: {df['P_24h'].sum():,} ({100 * df['P_24h'].mean():.1f} %)   P_24h = 0: {(df['P_24h'] == 0).sum():,}",
    f"Rango de fechas: {df['created_date'].min()} a {df['created_date'].max()}",
    f"Tipos de queja distintos: {df['complaint_type'].nunique()}",
    f"Faltantes en location_type: {df['location_type'].isna().sum():,}",
    f"label_known_at = created_date + 24 h en todas las filas: "
    f"{bool(((df['label_known_at'] - df['created_date']) == pd.Timedelta(hours=24)).all())}",
]
print("\n".join(lineas))
out = Path(__file__).resolve().parent.parent / "docs" / "verificacion_datos.md"
out.write_text(
    f"# Verificación de datos y target (Diego)\n\n_Ejecutado el {datetime.now():%Y-%m-%d %H:%M} con `py tests/check_datos.py`._\n\n"
    "```\n" + "\n".join(lineas) + "\n```\n\n## Comentario\n\n"
    "_(Escribe aquí 3–5 líneas con tus palabras: qué filas se eliminan y por qué, qué proporción tiene "
    "el target y por qué `label_known_at` sirve para evitar usar etiquetas que aún no se conocían.)_\n", encoding="utf-8")
print(f"\nArchivo generado: {out}")

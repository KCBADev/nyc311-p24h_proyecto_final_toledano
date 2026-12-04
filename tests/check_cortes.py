"""Verificación de FER (validación temporal). Uso: py tests/check_cortes.py"""
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import src.temporal_split as ts  # noqa: E402
from src.io import Dataset  # noqa: E402

df = Dataset().load_df_target()
cv, final = ts.make_temporal_splits(df)
tabla = ts.describe_cuts(df, cv, final).iloc[:, :7].to_string(index=False)
print(tabla)

# Prueba negativa: sin el día de embargo, la verificación anti-fuga DEBE fallar
ts.GAP_DAYS = 0
try:
    ts.make_temporal_splits(df)
    prueba = "NO falló (revisar verify_cut)"
except AssertionError as e:
    prueba = f"Falló como se esperaba -> AssertionError: {e}"
print("\nCon GAP_DAYS = 0:", prueba)

out = Path(__file__).resolve().parent.parent / "docs" / "verificacion_cortes.md"
out.write_text(
    f"# Verificación de la validación temporal (Fer)\n\n_Ejecutado el {datetime.now():%Y-%m-%d %H:%M} con `py tests/check_cortes.py`._\n\n"
    "## Cortes (con GAP_DAYS = 1)\n\n```\n" + tabla + "\n```\n\n"
    "## Prueba negativa (GAP_DAYS = 0)\n\n```\n" + prueba + "\n```\n\n## Comentario\n\n"
    "_(Escribe aquí 3–5 líneas: por qué se usa ventana deslizante de 10 días, por qué el día de embargo "
    "garantiza que las etiquetas de entrenamiento ya se conocían, y qué demuestra la prueba negativa.)_\n", encoding="utf-8")
print(f"\nArchivo generado: {out}")

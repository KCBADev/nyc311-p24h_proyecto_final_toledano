# Genera las tablas/figuras del informe y las inserta en README.md entre marcadores
import json
import re
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import PRIMARY_METRIC, README, REPORTS_DIR
from src.models import MODELS

METRIC_NAMES = {"roc_auc": "ROC-AUC", "balanced_accuracy": "Bal. acc.", "f1": "F1",
                "precision": "Precisión", "recall": "Recall", "accuracy": "Accuracy"}
# Paleta categórica validada (orden fijo); la referencia va en gris
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
GRAY, INK, MUTED = "#8a8985", "#2b2b29", "#6b6a66"


def _md(df: pd.DataFrame) -> str:
    """DataFrame -> tabla Markdown (sin depender de `tabulate`)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |",
             "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def _f(x):
    return f"{x:.3f}"


# ------------------------------------------------------------------ tablas
def table_cuts(cuts_df: pd.DataFrame) -> str:
    return _md(cuts_df)


def table_grids() -> str:
    rows = []
    for name, spec in MODELS.items():
        grid = "; ".join(f"`{k}` ∈ {v}" for k, v in spec["grid"].items()) or "— (sin hiperparámetros)"
        n = int(np.prod([len(v) for v in spec["grid"].values()])) if spec["grid"] else 1
        rows.append({"Modelo": name, "Hiperparámetros probados": grid, "# configs": n,
                     "Ventaja esperada": spec["ventaja"], "Limitación": spec["limitacion"]})
    return _md(pd.DataFrame(rows))


def table_per_cut(ev) -> str:
    """Mejor configuración de cada modelo: métrica principal por corte + promedios."""
    best = ev.best_per_model()
    cuts = [c.name for c in ev.cv_cuts]
    rows = []
    for _, b in best.iterrows():
        r = ev.results[(ev.results["modelo"] == b["modelo"]) & (ev.results["config"] == b["config"])]
        row = {"Modelo": b["modelo"], "Mejor configuración": b["config"]}
        for c in cuts:
            row[f"{METRIC_NAMES[PRIMARY_METRIC]} {c}"] = _f(r.loc[r["corte"] == c, PRIMARY_METRIC].iloc[0])
        row[f"{METRIC_NAMES[PRIMARY_METRIC]} media ± DE"] = (
            f"**{b[f'{PRIMARY_METRIC}_mean']:.3f}** ± {b[f'{PRIMARY_METRIC}_std']:.3f}")
        for m in ["balanced_accuracy", "f1", "recall"]:
            row[f"{METRIC_NAMES[m]} media"] = _f(b[f"{m}_mean"])
        rows.append(row)
    return _md(pd.DataFrame(rows))


def table_all_configs(ev) -> str:
    s = ev.summary.copy()
    out = pd.DataFrame({
        "Modelo": s["modelo"], "Configuración": s["config"],
        f"{METRIC_NAMES[PRIMARY_METRIC]} media": s[f"{PRIMARY_METRIC}_mean"].map(_f),
        "DE": s[f"{PRIMARY_METRIC}_std"].map(_f),
        "Bal. acc.": s["balanced_accuracy_mean"].map(_f),
        "F1": s["f1_mean"].map(_f),
    })
    return _md(out)


def table_final(ev) -> str:
    rows = []
    for name, m in [(f"{ev.chosen['modelo']} ({ev.chosen['config']})", ev.final_metrics),
                    ("Referencia (Dummy)", ev.baseline_metrics)]:
        rows.append({"Modelo": name, **{METRIC_NAMES[k]: _f(v) for k, v in m.items()}})
    return _md(pd.DataFrame(rows))


def table_confusion(cm) -> str:
    (tn, fp), (fn, tp) = cm
    return _md(pd.DataFrame([
        {"": "**Real: no cierra en 24 h (0)**", "Predicho 0": f"VN = {tn:,}", "Predicho 1": f"FP = {fp:,}"},
        {"": "**Real: cierra en < 24 h (1)**", "Predicho 0": f"FN = {fn:,}", "Predicho 1": f"VP = {tp:,}"},
    ]))


def conclusion(ev) -> str:
    c, fm, bm = ev.chosen, ev.final_metrics, ev.baseline_metrics
    (tn, fp), (fn, tp) = ev.final_cm
    val = c[f"{PRIMARY_METRIC}_mean"]
    test = fm[PRIMARY_METRIC]
    drift = test - val
    return (
        f"El modelo elegido por validación temporal es **{c['modelo']}** con `{c['config']}` "
        f"({METRIC_NAMES[PRIMARY_METRIC]} medio en validación = {val:.3f} ± {c[f'{PRIMARY_METRIC}_std']:.3f}). "
        f"En el bloque de prueba reservado obtiene {METRIC_NAMES[PRIMARY_METRIC]} = {test:.3f} "
        f"(diferencia con validación: {drift:+.3f}), frente a {bm[PRIMARY_METRIC]:.3f} de la referencia; "
        f"balanced accuracy {fm['balanced_accuracy']:.3f} vs {bm['balanced_accuracy']:.3f}. "
        f"De {fp + tp:,} solicitudes que el modelo anuncia como 'cierre en < 24 h', {fp:,} "
        f"({100 * fp / max(fp + tp, 1):.1f} %) en realidad tardaron más (falsos positivos), y "
        f"{fn:,} de {fn + tp:,} cierres rápidos reales no fueron detectados (falsos negativos)."
    )


# ------------------------------------------------------------------ figuras
def _style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#d6d5d0")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color="#ecebe7", linewidth=0.8)
    ax.set_axisbelow(True)


def plot_per_cut(ev, path):
    best = ev.best_per_model()
    cuts = [c.name for c in ev.cv_cuts]
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    _style(ax)
    k = 0
    for _, b in best.iterrows():
        r = ev.results[(ev.results["modelo"] == b["modelo"]) & (ev.results["config"] == b["config"])]
        vals = [r.loc[r["corte"] == c, PRIMARY_METRIC].iloc[0] for c in cuts]
        is_ref = b["modelo"].startswith("Referencia")
        color = GRAY if is_ref else SERIES[k % len(SERIES)]
        k += 0 if is_ref else 1
        ax.plot(cuts, vals, color=color, linewidth=2, linestyle="--" if is_ref else "-",
                marker="o", markersize=6, markeredgecolor="white", markeredgewidth=1.5,
                label=b["modelo"])
    ax.set_ylabel(METRIC_NAMES[PRIMARY_METRIC], color=MUTED, fontsize=9)
    ax.set_title(f"{METRIC_NAMES[PRIMARY_METRIC]} por corte temporal (mejor configuración de cada modelo)",
                 loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(cm, title, path):
    fig, ax = plt.subplots(figsize=(4.6, 4), dpi=150)
    ax.imshow(cm, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "blue", ["#cde2fb", "#2a78d6", "#0d366b"]))
    labels = [["VN", "FP"], ["FN", "VP"]]
    for i in range(2):
        for j in range(2):
            frac = cm[i, j] / cm.sum()
            dark = cm[i, j] / cm.max() > 0.45          # texto blanco sólo sobre celdas oscuras
            ax.text(j, i, f"{labels[i][j]}\n{cm[i, j]:,}\n({100 * frac:.1f} %)", ha="center",
                    va="center", fontsize=10, color="white" if dark else INK)
    ax.set_xticks([0, 1], ["Predicho 0\n(≥ 24 h)", "Predicho 1\n(< 24 h)"], fontsize=9)
    ax.set_yticks([0, 1], ["Real 0\n(≥ 24 h)", "Real 1\n(< 24 h)"], fontsize=9)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ escritura
def inject(readme_text: str, key: str, content: str) -> str:
    pattern = re.compile(rf"(<!-- AUTO:{key} -->)(.*?)(<!-- /AUTO:{key} -->)", re.S)
    if not pattern.search(readme_text):
        raise ValueError(f"No se encontró el marcador AUTO:{key} en README.md")
    return pattern.sub(lambda m: f"{m.group(1)}\n{content}\n{m.group(3)}", readme_text)


def write_reports(ev, cuts_df, n_rows, update_readme=True, source_note=""):
    REPORTS_DIR.mkdir(exist_ok=True)
    plot_per_cut(ev, REPORTS_DIR / "metrica_por_corte.png")
    plot_confusion(ev.final_cm, f"{ev.chosen['modelo']} — bloque de prueba",
                   REPORTS_DIR / "matriz_confusion.png")

    ev.results.drop(columns="params").to_csv(REPORTS_DIR / "resultados_por_corte.csv", index=False)
    cuts_df.to_csv(REPORTS_DIR / "cortes.csv", index=False)
    (REPORTS_DIR / "todas_las_configuraciones.md").write_text(
        "# Todas las configuraciones evaluadas\n\n" + table_all_configs(ev) + "\n", encoding="utf-8")
    json.dump({"modelo": ev.chosen["modelo"], "config": ev.chosen["config"],
               "validacion": {k.replace("_mean", ""): float(ev.chosen[k])
                              for k in ev.chosen.index if k.endswith("_mean")},
               "prueba": ev.final_metrics, "referencia_prueba": ev.baseline_metrics,
               "matriz_confusion": ev.final_cm.tolist()},
              open(REPORTS_DIR / "resultado_final.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    stamp = f"_Generado por `train.py` el {datetime.now():%Y-%m-%d %H:%M} · {n_rows:,} solicitudes{source_note}._"
    blocks = {
        "cortes": stamp + "\n\n" + table_cuts(cuts_df),
        "grids": table_grids(),
        "por_corte": (table_per_cut(ev) +
                      "\n\n![Métrica por corte](reports/metrica_por_corte.png)\n\n"
                      "Todas las configuraciones: [`reports/todas_las_configuraciones.md`]"
                      "(reports/todas_las_configuraciones.md)"),
        "final": table_final(ev),
        "confusion": table_confusion(ev.final_cm) + "\n\n![Matriz de confusión](reports/matriz_confusion.png)",
        "conclusion": conclusion(ev),
    }
    if update_readme and README.exists():
        text = README.read_text(encoding="utf-8")
        for key, content in blocks.items():
            text = inject(text, key, content)
        README.write_text(text, encoding="utf-8")
    return blocks

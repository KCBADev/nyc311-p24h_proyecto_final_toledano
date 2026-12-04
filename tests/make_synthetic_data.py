"""
Genera un archivo SINTÉTICO con el mismo esquema que la caché de NYC 311.
Sólo sirve para probar que el código corre de punta a punta sin acceso a la API.
Los resultados obtenidos con este archivo NO son resultados del proyecto.

Uso:  python tests/make_synthetic_data.py   ->  tests/data/synthetic_nyc311.json
      python train.py --data tests/data/synthetic_nyc311.json --no-readme
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import API, QUERY  # noqa: E402

rng = np.random.default_rng(0)
# (tipo de queja, peso, prob. base de cerrar en < 24 h)
TYPES = [("Noise - Residential", 18, .85), ("Illegal Parking", 14, .80), ("HEAT/HOT WATER", 16, .35),
         ("Blocked Driveway", 8, .82), ("Noise - Street/Sidewalk", 6, .80), ("UNSANITARY CONDITION", 4, .10),
         ("Street Condition", 4, .25), ("Water System", 3, .55), ("PLUMBING", 3, .12),
         ("Abandoned Vehicle", 3, .30), ("Noise - Commercial", 3, .78), ("Rodent", 2, .08),
         ("Sewer", 2, .45), ("Snow or Ice", 2, .40), ("Dead Animal", 1, .60)]
TYPES += [(f"Raro {i}", .05, .5) for i in range(30)]
BORO = ["BROOKLYN", "QUEENS", "MANHATTAN", "BRONX", "STATEN ISLAND", "Unspecified"]
BORO_W = [.30, .24, .20, .19, .05, .02]
BORO_FX = {"BROOKLYN": 0, "QUEENS": -.2, "MANHATTAN": .2, "BRONX": -.3, "STATEN ISLAND": .1, "Unspecified": 0}
CHAN = ["PHONE", "ONLINE", "MOBILE", "UNKNOWN", "OTHER"]
CHAN_W = [.40, .30, .22, .06, .02]
LOC = ["RESIDENTIAL BUILDING", "Street/Sidewalk", "Store/Commercial", "Residential Building/House", None]
LOC_W = [.38, .32, .08, .07, .15]

rows = []
start = pd.Timestamp("2025-01-01")
for d in range(31):
    n = int(rng.normal(880, 90) * (0.85 if (start + pd.Timedelta(days=d)).weekday() >= 5 else 1))
    w = np.array([t[1] for t in TYPES], float)
    if 18 <= d <= 22:                     # "ola de frío": más HEAT/HOT WATER
        w[2] *= 2.2
    idx = rng.choice(len(TYPES), n, p=w / w.sum())
    secs = np.sort(rng.integers(0, 86400, n))
    for i, s in zip(idx, secs):
        created = start + pd.Timedelta(days=d, seconds=int(s))
        ctype, _, p = TYPES[i]
        boro = rng.choice(BORO, p=BORO_W)
        chan = rng.choice(CHAN, p=CHAN_W)
        hour = created.hour
        logit = np.log(p / (1 - p)) + BORO_FX[boro] + (.3 if chan == "MOBILE" else 0) \
            + (-.4 if 0 <= hour < 6 else 0) - .02 * max(d - 20, 0)
        fast = rng.random() < 1 / (1 + np.exp(-logit))
        r = rng.random()
        if r < .04:
            closed = None                                      # sigue abierta
        elif r < .07:
            closed = created + pd.Timedelta(seconds=int(rng.integers(-60, 150)))   # cierre instantáneo
        elif fast:
            closed = created + pd.Timedelta(minutes=float(rng.gamma(2, 180)) % 1430 + 3)
        else:
            closed = created + pd.Timedelta(hours=24 + float(rng.exponential(72)))
        rows.append({"unique_key": str(60000000 + len(rows) * 10), "created_date": created.strftime("%Y-%m-%dT%H:%M:%S.000"),
                     "closed_date": None if closed is None else closed.strftime("%Y-%m-%dT%H:%M:%S.000"),
                     "complaint_type": ctype, "borough": boro, "open_data_channel_type": chan,
                     "location_type": rng.choice(LOC, p=LOC_W)})
rows = [{k: v for k, v in r.items() if v is not None} for r in rows]   # Socrata omite nulos

out = Path(__file__).resolve().parent / "data" / "synthetic_nyc311.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps({"api": API, "query": QUERY, "downloaded_at": "2026-01-01T00:00:00+00:00",
                           "rows": rows, "SINTETICO": True}), encoding="utf-8")
print(f"{len(rows):,} filas sintéticas -> {out}")

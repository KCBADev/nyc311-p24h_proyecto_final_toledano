# Importación de datos (misma lógica del tema 05: API de Socrata + caché local)
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.config import API, CACHE, COLUMNS, QUERY, TARGET
from src.target import make_target


class Dataset:
    """
    Carga las solicitudes de NYC 311 y construye el target P_24h.

    Argumentos:
        cache - ruta del archivo JSON de caché (por defecto, la del tema 05)
    """

    def __init__(self, cache: Path = CACHE):
        self.cache = Path(cache)

    def load_data(self) -> dict:
        """Lee la caché si existe; si no, descarga de la API y la guarda."""
        if self.cache.exists():
            payload = json.loads(self.cache.read_text(encoding="utf-8"))
            if payload["query"] != QUERY or payload["api"] != API:
                raise ValueError("La caché no corresponde a esta consulta. "
                                 "Renómbrala para descargar de nuevo.")
            return payload

        session = requests.Session()
        session.mount("https://", HTTPAdapter(max_retries=Retry(
            total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])))
        token = os.environ.get("SOCRATA_APP_TOKEN")
        if token:
            session.headers["X-App-Token"] = token

        rows = []
        for offset in range(0, 100000, 5000):
            response = session.get(API, params={**QUERY, "$limit": 5000,
                                                "$offset": offset}, timeout=90)
            response.raise_for_status()
            page = response.json()
            if not isinstance(page, list):
                raise ValueError("Respuesta inesperada de Socrata.")
            rows.extend(page)
            if len(page) < 5000:
                break
        else:
            raise ValueError("Se alcanzó el límite de seguridad; no se guarda una muestra truncada.")
        if not rows:
            raise ValueError("La API no devolvió filas. Revisa la consulta.")

        payload = {"api": API, "query": QUERY,
                   "downloaded_at": datetime.now(timezone.utc).isoformat(), "rows": rows}
        self.cache.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.cache.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        temporary.replace(self.cache)
        return payload

    def load_df(self) -> pd.DataFrame:
        payload = self.load_data()
        self.downloaded_at = payload.get("downloaded_at")
        return pd.DataFrame(payload["rows"]).reindex(columns=COLUMNS)

    def load_df_target(self) -> pd.DataFrame:
        """DataFrame ordenado cronológicamente, con target y variables de registro."""
        df = make_target(self.load_df(), extracted_at=self.downloaded_at)
        return (df.sort_values(["created_date", "unique_key"])
                  .reset_index(drop=True))

    def target_rate(self) -> float:
        return float(self.load_df_target()[TARGET].mean())

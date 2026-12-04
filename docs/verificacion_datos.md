# Verificación de datos y target (Diego)

_Ejecutado el 2026-12-03 22:18 con `py tests/check_datos.py`._

```
Filas descargadas (enero 2025, unique_key termina en 0): 34,812
Sin closed_date (se eliminan): 273
Con Diff <= 150 s (se eliminan): 631  (cierre antes de la creación: 9)
Solicitudes finales con target: 33,908
P_24h = 1: 19,193 (56.6 %)   P_24h = 0: 14,715
Rango de fechas: 2025-01-01 00:00:17 a 2025-01-31 23:59:00
Tipos de queja distintos: 131
Faltantes en location_type: 3,058
label_known_at = created_date + 24 h en todas las filas: True
```

## Comentario

#Se eliminan 273 solicitudes sin closed_date y 631 cerradas en 150 s o menos (cierres #administrativos o con fecha errónea; 9 cerraron antes de crearse). Quedan 33,908 solicitudes, #con 56.6 % de P_24h = 1, así que las clases están casi balanceadas. label_known_at = #created_date + 24 h marca cuándo la etiqueta queda decidida: a esa hora ya se sabe si cerró a #tiempo o no. Sirve para comprobar que en cada corte sólo se entrena con etiquetas que ya se #conocían.
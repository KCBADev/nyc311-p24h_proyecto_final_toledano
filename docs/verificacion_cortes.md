# Verificación de la validación temporal (Fer)

_Ejecutado el 2026-12-03 22:19 con `py tests/check_cortes.py`._

## Cortes (con GAP_DAYS = 1)

```
       Corte    Entrenamiento (días)  n entrenamiento % P_24h entrenamiento Validación / prueba (días)  n validación / prueba % P_24h validación / prueba
     Corte 1 2025-01-02 → 2025-01-11            12969                  61.0    2025-01-13 → 2025-01-16                   4243                        55.1
     Corte 2 2025-01-06 → 2025-01-15            12478                  59.5    2025-01-17 → 2025-01-20                   3362                        53.8
     Corte 3 2025-01-10 → 2025-01-19            10340                  60.1    2025-01-21 → 2025-01-24                   4961                        43.9
Prueba final 2025-01-14 → 2025-01-23            10099                  47.6    2025-01-25 → 2025-01-31                   6141                        57.1
```

## Prueba negativa (GAP_DAYS = 0)

```
Falló como se esperaba -> AssertionError: Corte 1: etiqueta aún desconocida
```

## Comentario

#La ventana deslizante de 10 días hace que todos los cortes entrenen con un volumen parecido, #así que se pueden comparar, y sigue los cambios recientes: la proporción de P_24h pasó de 61 % #a 44–57 % entre cortes. El día de embargo es igual al horizonte del target: una solicitud del #último día de entrenamiento sólo tiene etiqueta 24 h después, y ese día queda libre antes de #validar. La prueba con GAP_DAYS = 0 falla, lo que demuestra que la verificación sí detecta el #uso de etiquetas que todavía no se conocían.
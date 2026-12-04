# Verificación de modelos (Gael)

_Ejecutado el 2026-12-03 22:20 con `py tests/check_modelos.py`. Configuración por defecto de cada modelo, entrenado en el Corte 1._

```
Columnas después del preprocesamiento (Corte 1): 93

Referencia (Dummy)           ROC-AUC = 0.500   (0.4 s)
Regresión logística          ROC-AUC = 0.933   (0.6 s)
Bosque aleatorio             ROC-AUC = 0.921   (2.8 s)
Gradient boosting (HistGB)   ROC-AUC = 0.935   (3.2 s)
SVM lineal                   ROC-AUC = 0.933   (0.2 s)
KNN                          ROC-AUC = 0.911   (1.0 s)
```

## Comentario

_(Escribe aquí 3–5 líneas: qué modelo esperabas que ganara y por qué, por qué KNN sufre con variables one-hot, y por qué se usa SVM lineal en lugar de SVM con kernel RBF.)_

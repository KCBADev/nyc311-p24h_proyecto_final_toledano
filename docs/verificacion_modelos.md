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

_(Esperábamos que ganara gradient boosting por ser fuerte en datos tabulares, y así fue (0.935), pero la regresión logística quedó a 0.002. La señal está sobre todo en el tipo de queja, no en la complejidad del modelo. KNN es el más bajo porque, con variables one-hot, todas las categorías distintas quedan a la misma distancia y la cercanía casi no informa. Se usó SVM lineal porque SVM con kernel RBF cuesta ~O(n²) con más de 10,000 filas por corte..)_

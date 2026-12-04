# NYC 311 · ¿Se cerrará la solicitud en menos de 24 horas?

**Materia:** Introducción a la IA y Machine Learning — CUGDL, UdeG
**Actividad:** validación temporal y selección de modelos (continuación del ejercicio modular del tema 05)
**Equipo:** _(nombre del equipo)_

> Las secciones marcadas con 🔄 las genera automáticamente `python train.py` (quedan entre
> comentarios `<!-- AUTO:... -->`). El resto del texto lo escribe y revisa el equipo.

---

## 1. Objetivo

Determinar qué modelo de clasificación predice mejor si una solicitud al sistema **NYC 311** se
cerrará en **menos de 24 horas**, haciendo la predicción **en el momento en que se registra la
solicitud** y entrenando sólo con información que ya estaba disponible en esa fecha.

## 2. Fuente de datos

* **Conjunto:** *311 Service Requests from 2010 to Present* — NYC Open Data
  (`https://data.cityofnewyork.us/resource/erm2-nwe9.json`, API Socrata).
* **Consulta (idéntica a la del tema 05):** solicitudes creadas del **1 al 31 de enero de 2025**,
  muestra sistemática de las que tienen `unique_key` terminado en `0` (≈ 10 %), ordenadas por
  `created_date`.
* **Columnas descargadas:** `unique_key, created_date, closed_date, complaint_type, borough,
  open_data_channel_type, location_type`.
* La descarga se guarda en `src/data/nyc311_enero2025.json` (caché) con la fecha de extracción;
  si la caché existe no se vuelve a llamar a la API.

## 3. Definición del target `P_24h`

Se construye igual que en clase (`src/target.py`):

1. `Diff = closed_date − created_date`
2. Se descartan registros con `Diff ≤ 150 s` (cierres administrativos o duplicados, y fechas de
   cierre anteriores a la creación). Las solicitudes sin `closed_date` también quedan fuera.
3. `P_24h = 0` si `Diff.days > 0` (tardó 24 h o más); `P_24h = 1` en otro caso.

Clase positiva = **1: se cierra en menos de 24 h**.

**Con los datos de esta corrida** (caché descargada el 2026-12-04): la consulta trae **34,812**
solicitudes; se descartan **273** sin `closed_date` y **631** con `Diff ≤ 150 s` (9 de ellas con cierre
anterior a la creación). Quedan **33,908** solicitudes, de las cuales el **56.6 %** tiene `P_24h = 1`.
Hay 131 tipos de queja distintos.

Además se calcula `label_known_at = created_date + 24 h`: el primer instante en que la etiqueta
queda **determinada**. Si a esa hora la solicitud ya cerró, es 1; si no, es 0 sin importar lo que
pase después. Ese campo se usa para verificar la disponibilidad de etiquetas en cada corte (§6).

> **Variante opcional** (`TREAT_OPEN_AS_LATE = True` en `src/config.py`): en vez de eliminar las
> solicitudes que siguen abiertas, se etiquetan como 0 cuando su plazo de 24 h ya venció. Es más
> fiel a un escenario de producción porque eliminar las abiertas usa información del futuro
> (saber que nunca cerraron). Por defecto se mantiene la regla de clase.

## 4. Estructura del repositorio

```
├── train.py                 # punto de entrada: ejecuta todo el experimento
├── src/
│   ├── config.py            # TODAS las decisiones: consulta, target, cortes, métrica, MLflow
│   ├── io.py                # Dataset: API Socrata + caché (tema 05)
│   ├── target.py            # P_24h, label_known_at, hour, weekday
│   ├── temporal_split.py    # cortes con TimeSeriesSplit por días + verificación anti-fuga
│   ├── preprocessor.py      # imputación, one-hot y escalado (dentro del pipeline)
│   ├── models.py            # modelos, rejillas, ventajas y limitaciones
│   ├── evaluation.py        # GridSearchCV con los cortes fijos, elección y prueba final
│   ├── report.py            # tablas/figuras -> reports/ y README.md
│   └── tracking.py          # registro opcional en MLflow
├── reports/                 # salidas generadas (csv, json, png, md)
├── tests/make_synthetic_data.py   # datos falsos con el mismo esquema (sólo prueba de humo)
└── docs/PROTOCOLO_EQUIPO.md # reparto de trabajo y flujo de Git del equipo
```

## 5. Dependencias y reproducción

Python ≥ 3.10. Dependencias en `requirements.txt` (`pandas`, `numpy`, `scikit-learn ≥ 1.4`,
`matplotlib`, `requests`; `mlflow` es opcional).

```bash
git clone <URL-del-repo> && cd <repo>
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# (opcional) token de Socrata para evitar límites de la API
export SOCRATA_APP_TOKEN=xxxxxxxx

python train.py              # descarga (o lee la caché), valida, compara modelos y actualiza README
python train.py --mlflow     # además registra todos los runs y el modelo final en MLflow
mlflow ui --backend-store-uri sqlite:///mlflow.db   # ver los runs en http://127.0.0.1:5000
```

Opciones: `--data RUTA` (otra caché), `--models "Regresión logística,KNN"` (subconjunto de modelos),
`--no-readme` (no reescribir el README). Con `uv`: `uv pip install -r requirements.txt && uv run train.py`.

**Cómo obtener los datos:** `train.py` los descarga automáticamente la primera vez. Si ya tienen la
caché del tema 05 (`05_ml_processing_modules/src/data/nyc311_enero2025.json`), basta con copiarla a
`src/data/`. La caché se versiona en el repo para que todos usen exactamente los mismos registros,
porque la base de 311 se actualiza y una descarga posterior puede traer fechas de cierre distintas.

**Prueba sin internet:** `python tests/make_synthetic_data.py && python train.py --data
tests/data/synthetic_nyc311.json --no-readme` (datos inventados; sólo verifica que el código corre).

## 6. Diseño de la validación temporal

**Decisión.** Las solicitudes se ordenan por `created_date` y se trabaja con **días completos**:

| Parámetro | Valor | Por qué |
|---|---|---|
| Bloque de prueba final | últimos **7 días** | una semana completa (incluye fin de semana); no se toca hasta elegir el modelo |
| Cortes de validación | **3** | lo mínimo pedido y lo que cabe en un mes con ventanas de tamaño útil |
| Días de validación por corte | **4** | 3 400–5 000 solicitudes por corte: métricas estables |
| Ventana de entrenamiento | **10 días, deslizante** | todos los cortes entrenan con el mismo volumen (comparables) y la ventana sigue los cambios recientes (deriva) |
| Embargo (`gap`) | **1 día** | igual al horizonte del target: garantiza que todas las etiquetas de entrenamiento ya se conocían al iniciar la validación |

Se usa `sklearn.model_selection.TimeSeriesSplit(n_splits=3, test_size=4, gap=1, max_train_size=10)`
**aplicado sobre la lista de días** en vez de sobre filas, para que un mismo día nunca quede partido
entre entrenamiento y validación. El modelo final se reentrena con los 10 días previos a la prueba,
dejando el mismo día de embargo.

**¿Por qué no `train_test_split` con `shuffle=True` como en el tema 05?** Porque mezclar fechas
permite que el modelo aprenda de solicitudes *posteriores* a las que predice (por ejemplo, de una
ola de frío que dispara quejas de calefacción), lo que infla las métricas respecto a lo que pasaría
en operación. **¿Por qué deslizante y no expansiva?** Con un solo mes, una ventana expansiva daría
al último corte casi el doble de datos que al primero, y no se podría saber si mejora el modelo o
sólo el volumen. Se puede cambiar con `TRAIN_DAYS = None` en `config.py`.

### Fechas y tamaño de cada corte 🔄

<!-- AUTO:cortes -->
_Generado por `train.py` el 2026-12-03 22:24 · 33,908 solicitudes._

| Corte | Entrenamiento (días) | n entrenamiento | % P_24h entrenamiento | Validación / prueba (días) | n validación / prueba | % P_24h validación / prueba | Última etiqueta de entrenamiento conocida | Verificación |
|---|---|---|---|---|---|---|---|---|
| Corte 1 | 2025-01-02 → 2025-01-11 | 12969 | 61.0 | 2025-01-13 → 2025-01-16 | 4243 | 55.1 | 2025-01-12 23:59 | OK |
| Corte 2 | 2025-01-06 → 2025-01-15 | 12478 | 59.5 | 2025-01-17 → 2025-01-20 | 3362 | 53.8 | 2025-01-16 23:59 | OK |
| Corte 3 | 2025-01-10 → 2025-01-19 | 10340 | 60.1 | 2025-01-21 → 2025-01-24 | 4961 | 43.9 | 2025-01-20 23:56 | OK |
| Prueba final | 2025-01-14 → 2025-01-23 | 10099 | 47.6 | 2025-01-25 → 2025-01-31 | 6141 | 57.1 | 2025-01-24 23:59 | OK |
<!-- /AUTO:cortes -->

## 7. Información disponible al registrar la solicitud y verificación anti-fuga

**Variables predictoras** (todas se conocen en el instante de `created_date`):

| Variable | Tipo | Origen |
|---|---|---|
| `complaint_type` | categórica | capturada al registrar |
| `borough` | categórica | capturada al registrar |
| `open_data_channel_type` | categórica | canal de entrada (teléfono, web, app…) |
| `location_type` | categórica | capturada al registrar (con faltantes → `sin_dato`) |
| `hour` | numérica | derivada de `created_date` |
| `weekday` | categórica | derivada de `created_date` |

**Excluidas:** `closed_date`, `Diff`, `P_24h`, `label_known_at` (sólo se conocen después). El
código lo verifica con una aserción (`FORBIDDEN_FEATURES` en `config.py`).

**Verificación de etiquetas** (`verify_cut` en `src/temporal_split.py`, se ejecuta en cada corte y
en la prueba final; si algo falla, `train.py` se detiene):

1. La última `created_date` de entrenamiento es anterior a la primera de validación.
2. Toda etiqueta de entrenamiento ya estaba determinada al corte: `created_date + 24 h ≤ inicio de validación`.
3. Toda solicitud de entrenamiento con `P_24h = 1` tiene `closed_date ≤ inicio de validación`.
4. Ninguna columna posterior al registro se usa como predictora.

La columna «Última etiqueta de entrenamiento conocida» de la tabla de cortes muestra el instante
más tardío en que se resolvió una etiqueta de entrenamiento; siempre es anterior al inicio de la
validación gracias al día de embargo.

**Preprocesamiento por corte.** Imputación, codificación y escalado viven dentro del `Pipeline`, así
que en cada corte se ajustan **sólo con el entrenamiento de ese corte**. Cambios respecto al tema 05:
imputación por mediana para `hour` (nunca falta; `KNNImputer` era innecesario y costoso) y
`OneHotEncoder(min_frequency=20, handle_unknown="infrequent_if_exist")` para agrupar los tipos de
queja raros y absorber categorías nuevas que aparezcan en validación.

## 8. Modelos e hiperparámetros

Todos los modelos usan **los mismos 3 cortes** (se pasan como lista explícita `cv=[(train, val), …]`
a `GridSearchCV`), el mismo preprocesamiento y la misma métrica.

### Modelos, rejillas, ventajas y limitaciones 🔄

<!-- AUTO:grids -->
| Modelo | Hiperparámetros probados | # configs | Ventaja esperada | Limitación |
|---|---|---|---|---|
| Referencia (Dummy) | — (sin hiperparámetros) | 1 | Predice siempre la clase mayoritaria del entrenamiento del corte (y su proporción como probabilidad). Es el piso: cualquier modelo útil debe superarla. | No usa ninguna variable; su ROC-AUC es 0.5 por construcción. |
| Regresión logística | `C` ∈ [0.01, 0.1, 1.0, 10.0]; `class_weight` ∈ [None, 'balanced'] | 8 | Con variables casi todas one-hot es rápida, estable y da probabilidades bien calibradas; el efecto de cada tipo de queja/canal es interpretable. | Sólo efectos aditivos: no capta interacciones (p. ej. un tipo de queja que se cierra rápido sólo en cierto borough u hora) salvo que se creen a mano. |
| Bosque aleatorio | `max_depth` ∈ [12, None]; `min_samples_leaf` ∈ [1, 10]; `class_weight` ∈ [None, 'balanced_subsample'] | 8 | Captura interacciones no lineales entre tipo de queja, borough, canal y hora sin ingeniería manual; robusto a variables irrelevantes. | Con muchas columnas one-hot dispersas cada árbol ve pocas señales útiles; tiende a sobreajustar ventanas cortas y sus probabilidades no están calibradas. |
| Gradient boosting (HistGB) | `learning_rate` ∈ [0.05, 0.1]; `max_depth` ∈ [None, 6]; `l2_regularization` ∈ [0.0, 1.0] | 8 | Suele ser el más fuerte en datos tabulares; modela interacciones y es rápido incluso con decenas de miles de filas. | Más hiperparámetros sensibles; si cambia la mezcla de quejas entre semanas (deriva), puede sobreajustar patrones de la ventana de entrenamiento. |
| SVM lineal | `C` ∈ [0.01, 0.1, 1.0]; `class_weight` ∈ [None, 'balanced'] | 6 | Maximiza el margen y escala bien a muchas columnas one-hot; se usa la versión lineal porque SVC con kernel RBF es O(n²) y no es viable con este volumen. | Frontera lineal (mismas limitaciones que la logística) y no entrega probabilidades; el ROC-AUC se calcula con decision_function. |
| KNN | `n_neighbors` ∈ [15, 51, 151]; `weights` ∈ ['uniform', 'distance'] | 6 | No paramétrico: si solicitudes 'parecidas' (mismo tipo, zona, canal) se cierran igual, lo aprende sin suponer una forma funcional. | Distancias poco informativas sobre vectores one-hot (todas las categorías distintas están 'igual de lejos'); predecir es lento y sensible a la escala. |
<!-- /AUTO:grids -->

**Justificación de las rejillas.**
* *Logística / SVM lineal:* `C` en escala logarítmica controla la regularización (hay muchas
  columnas one-hot con pocos casos). `class_weight="balanced"` prueba si conviene compensar el leve
  desbalance de clases.
* *Bosque aleatorio:* `max_depth` y `min_samples_leaf` controlan el sobreajuste a una ventana de 10 días.
* *HistGB:* `learning_rate`, profundidad y `l2_regularization` son los parámetros con más efecto en
  boosting; 200 iteraciones fijas para que todos los cortes sean comparables.
* *KNN:* `n_neighbors` de local (15) a muy suavizado (151) y ponderación uniforme o por distancia.
* *SVC con kernel RBF* se descartó porque su costo crece ~O(n²) y no es viable con decenas de miles de
  filas por las 3 × configuraciones requeridas; se usa la versión lineal.

## 9. Métrica principal (definida antes de comparar)

**ROC-AUC promedio en los 3 cortes de validación.** Desempate: menor desviación estándar entre cortes.

* No depende de un umbral: mide si el modelo **ordena** bien las solicitudes de más a menos probable
  de cerrarse a tiempo. Ese ordenamiento es lo útil para priorizar o para avisar al ciudadano.
* Es poco sensible a que la proporción de `P_24h` cambie de un corte a otro (cambia día con día).
* La referencia vale 0.5 por construcción, así que la mejora sobre el azar se lee directamente.
* Se descarta *accuracy* como principal porque con ≈ 55–60 % de positivos un modelo trivial ya
  alcanza esa cifra. Como secundarias se reportan *balanced accuracy*, F1, precisión y recall con
  umbral 0.5, que son las que explican la matriz de confusión.

## 10. Resultados por corte 🔄

Mejor configuración de cada modelo (según la métrica principal) y su desempeño en cada corte:

<!-- AUTO:por_corte -->
| Modelo | Mejor configuración | ROC-AUC Corte 1 | ROC-AUC Corte 2 | ROC-AUC Corte 3 | ROC-AUC media ± DE | Bal. acc. media | F1 media | Recall media |
|---|---|---|---|---|---|---|---|---|
| Gradient boosting (HistGB) | l2_regularization=1.0, learning_rate=0.05, max_depth=None | 0.938 | 0.944 | 0.923 | **0.935** ± 0.011 | 0.876 | 0.869 | 0.809 |
| Bosque aleatorio | class_weight=None, max_depth=None, min_samples_leaf=10 | 0.936 | 0.937 | 0.921 | **0.931** ± 0.009 | 0.871 | 0.861 | 0.789 |
| Regresión logística | C=10.0, class_weight=None | 0.933 | 0.937 | 0.919 | **0.930** ± 0.010 | 0.872 | 0.864 | 0.803 |
| SVM lineal | C=1.0, class_weight=None | 0.933 | 0.937 | 0.918 | **0.929** ± 0.010 | 0.872 | 0.864 | 0.804 |
| KNN | n_neighbors=51, weights=uniform | 0.928 | 0.930 | 0.909 | **0.922** ± 0.011 | 0.859 | 0.850 | 0.793 |
| Referencia (Dummy) | — | 0.500 | 0.500 | 0.500 | **0.500** ± 0.000 | 0.500 | 0.674 | 1.000 |

![Métrica por corte](reports/metrica_por_corte.png)

Todas las configuraciones: [`reports/todas_las_configuraciones.md`](reports/todas_las_configuraciones.md)
<!-- /AUTO:por_corte -->

## 11. Resultado final en el bloque de prueba 🔄

El modelo elegido se reentrena con la ventana final y se evalúa **una sola vez** en el bloque reservado:

<!-- AUTO:final -->
| Modelo | ROC-AUC | Bal. acc. | F1 | Precisión | Recall | Accuracy |
|---|---|---|---|---|---|---|
| Gradient boosting (HistGB) (l2_regularization=1.0, learning_rate=0.05, max_depth=None) | 0.935 | 0.864 | 0.865 | 0.933 | 0.806 | 0.856 |
| Referencia (Dummy) | 0.500 | 0.500 | 0.000 | 0.000 | 0.000 | 0.429 |
<!-- /AUTO:final -->

### Matriz de confusión 🔄

<!-- AUTO:confusion -->
|  | Predicho 0 | Predicho 1 |
|---|---|---|
| **Real: no cierra en 24 h (0)** | VN = 2,429 | FP = 204 |
| **Real: cierra en < 24 h (1)** | FN = 679 | VP = 2,829 |

![Matriz de confusión](reports/matriz_confusion.png)
<!-- /AUTO:confusion -->

**Qué significa cada error en este problema** (positivo = se cierra en < 24 h):

| Resultado | Significado operativo | Costo |
|---|---|---|
| **VP** | se predijo cierre rápido y así fue | — |
| **VN** | se predijo que tardaría y tardó: la solicitud se puede marcar para seguimiento desde el registro | — |
| **FP** (falso positivo) | se prometió cierre rápido pero tardó ≥ 24 h: el ciudadano recibe una expectativa falsa y la solicitud **no se marca** para seguimiento. Cuando el retraso es en servicios como agua o condiciones sanitarias, afecta directamente a quien reportó | **alto** |
| **FN** (falso negativo) | se predijo retraso pero cerró rápido: se reservan recursos o se manda un aviso pesimista sin necesidad | bajo-moderado |

Si el modelo se usara para priorizar, convendría subir el umbral de decisión por encima de 0.5 para
reducir FP a costa de algunos FN. El ROC-AUC permite elegir ese umbral sin reentrenar.

## 12. Conclusión

🔄 Resumen automático:

<!-- AUTO:conclusion -->
El modelo elegido por validación temporal es **Gradient boosting (HistGB)** con `l2_regularization=1.0, learning_rate=0.05, max_depth=None` (ROC-AUC medio en validación = 0.935 ± 0.011). En el bloque de prueba reservado obtiene ROC-AUC = 0.935 (diferencia con validación: -0.000), frente a 0.500 de la referencia; balanced accuracy 0.864 vs 0.500. De 3,033 solicitudes que el modelo anuncia como 'cierre en < 24 h', 204 (6.7 %) en realidad tardaron más (falsos positivos), y 679 de 3,508 cierres rápidos reales no fueron detectados (falsos negativos).
<!-- /AUTO:conclusion -->

**Análisis del equipo.**

* **Elección.** Gradient boosting (HistGB) gana en **los tres cortes**, no sólo en el promedio. Pero la
  ventaja es pequeña: 0.935 contra 0.930 de la regresión logística, menos que la variación entre cortes
  (DE ≈ 0.01). Todos los modelos con variables (0.92–0.935) quedan muy por encima de la referencia (0.50).
  Eso indica que casi toda la señal está en *qué* se reporta (tipo de queja, canal) y no en la
  complejidad del modelo. La regresión logística sería una alternativa casi igual de buena y más fácil
  de interpretar.
* **Validación vs prueba.** El ROC-AUC en la prueba (0.935) es igual al de validación, así que la
  validación temporal estimó bien el desempeño fuera de muestra. Lo confirma la deriva que hubo: la
  ventana de entrenamiento final tenía 47.6 % de positivos y la prueba 57.1 %. Por eso la referencia
  cambió de clase mayoritaria y su F1 cayó a 0. Con `shuffle=True` (tema 05) la exactitud era 0.88;
  aquí, con fechas respetadas, es 0.856.
* **Errores.** Hay 679 FN contra 204 FP: el modelo es conservador. Cuando promete cierre en menos de
  24 h acierta el 93.3 % de las veces (precisión). **El 48 % de los FN (325) son quejas de
  HEAT/HOT WATER**: el modelo predice «tarda» para todas ellas, aunque el 32 % se cerró a tiempo. Las
  variables disponibles al registrar (tipo, borough, canal, hora) no distinguen qué quejas de
  calefacción se resuelven rápido. Además, su peso cambió mucho entre cortes (18 % → 30 % de las
  solicitudes de validación), lo que explica el corte 3 más bajo.
* **Umbral.** El FP es el error caro (§11), así que el umbral 0.5 ya es razonable. Subirlo a 0.6 deja
  157 FP con precisión de 0.946 a cambio de 82 FN más:

  | Umbral | VN | FP | FN | VP | Precisión | Recall |
  |---|---|---|---|---|---|---|
  | 0.4 | 2,340 | 293 | 591 | 2,917 | 0.909 | 0.832 |
  | 0.5 | 2,429 | 204 | 679 | 2,829 | 0.933 | 0.806 |
  | 0.6 | 2,476 | 157 | 761 | 2,747 | 0.946 | 0.783 |
  | 0.7 | 2,543 | 90 | 868 | 2,640 | 0.967 | 0.753 |

  _Nota: esta tabla se calculó sobre la prueba sólo como análisis. La elección del modelo se hizo con
  la validación, y el umbral para producción debería fijarse con los cortes de validación._

**Limitaciones.** Un solo mes de datos (no captura estacionalidad); muestra del 10 % por `unique_key`;
las variables son sólo categóricas de registro (sin texto de la descripción, sin carga de trabajo de
la agencia); la regla de clase descarta las solicitudes abiertas (ver variante en §3).

## 13. Versionamiento con MLflow (opcional)

`python train.py --mlflow` crea el experimento `nyc311_p24h_temporal` en `mlflow.db` (SQLite; los artefactos quedan en `mlruns/`): un run por
configuración (parámetros + métricas de cada corte como `step`) y un run `FINAL` con las métricas de
prueba, la tabla de cortes y el modelo serializado (`mlflow.sklearn`). Para usar el servidor del curso,
cambiar `MLFLOW_TRACKING_URL` en `src/config.py`.

## 14. Contribuciones

| Integrante | Rol | Contribución sustantiva | Rama / PR |
|---|---|---|---|
| Kevin Bautista | Coordinación · Evaluación e informe | estructura del repo y `config.py`; `src/evaluation.py`, `src/report.py`, `src/tracking.py`, `train.py`; métrica principal; corrida final y análisis (§9–§12); revisión del PR de Diego | `feat/evaluacion` · PR #_ |
| Diego | Datos y target | `src/io.py`, `src/target.py`, caché de datos; verificación de conteos y del target ([`docs/verificacion_datos.md`](docs/verificacion_datos.md)); revisión del PR de Fer | `feat/datos` · PR #_ |
| Fer | Validación temporal | `src/temporal_split.py`; tabla de cortes y prueba de que la verificación anti-fuga falla sin embargo ([`docs/verificacion_cortes.md`](docs/verificacion_cortes.md)); revisión del PR de Gael | `feat/validacion` · PR #_ |
| Gael | Modelos | `src/preprocessor.py`, `src/models.py`; prueba de todos los modelos en el corte 1 ([`docs/verificacion_modelos.md`](docs/verificacion_modelos.md)); revisión del PR de Kevin | `feat/modelos` · PR #_ |

_Generar el historial con:_ `git shortlog -sne` _y_ `git log --pretty="%h %an %s"`.

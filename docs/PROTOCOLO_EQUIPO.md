# Protocolo de trabajo del equipo

Actividad: NYC 311, P_24h con validación temporal. Equipo: **Kevin (coordinación), Diego, Fer y Gael**. Las instrucciones paso a paso de cada
integrante están en [`docs/INSTRUCCIONES_EQUIPO.pdf`](INSTRUCCIONES_EQUIPO.pdf).

Este repositorio ya trae una implementación base que corre de punta a punta. El protocolo reparte su
**integración, verificación, experimentación y redacción** para que cada quien haga una contribución
sustantiva y real, visible en el historial de Git. Nadie debe subir un módulo que no entienda: cada
responsable debe poder explicar en clase cada línea de su parte.

---

## 1. Roles

| Rol | Responsable | Archivos que integra | Secciones del README |
|---|---|---|---|
| **A · Datos y target** | Diego | `src/io.py`, `src/target.py`, `src/data/nyc311_enero2025.json` | §2, §3 |
| **B · Validación temporal** | Fer | `src/temporal_split.py` | §6, §7 |
| **C · Modelos** | Gael | `src/preprocessor.py`, `src/models.py` | §8 |
| **D · Evaluación e informe** (coordinación) | Kevin | `src/evaluation.py`, `src/report.py`, `src/tracking.py`, `train.py` | §9–§14 |

**3 integrantes:** B absorbe el rol C (validación + modelos).
**5 integrantes:** se agrega **E · MLflow y reproducibilidad**: se queda con `src/tracking.py`,
prueba la instalación desde cero en otra computadora y escribe §5 y §13.

## 2. Tareas sustantivas de cada rol (además de integrar su código)

### A · Datos y target
1. Descargar los datos reales con `python train.py` (o copiar la caché del tema 05) y **versionar la caché**.
2. Reportar en §3 cuántas filas trae la consulta, cuántas se eliminan por `Diff ≤ 150 s`, cuántas
   por `closed_date` vacío y la proporción final de `P_24h`.
3. Probar la variante `TREAT_OPEN_AS_LATE = True` y escribir en §3 si cambia la proporción del
   target y por qué importa para la fuga de información.

### B · Validación temporal
1. Revisar que la tabla de cortes (fechas, tamaños, % de P_24h) tenga sentido con los datos reales.
2. Comparar la **ventana deslizante** (`TRAIN_DAYS = 10`) contra la **expansiva** (`TRAIN_DAYS = None`)
   y documentar en §6 cuál se queda y por qué. Debe quedar fijada **antes** de comparar modelos.
3. Explicar con sus palabras en §7 por qué el día de embargo garantiza que las etiquetas ya se
   conocían, y comprobar que `verify_cut` falla si se pone `GAP_DAYS = 0` (prueba de que la verificación funciona).

### C · Modelos
1. Revisar las rejillas de hiperparámetros y ajustar al menos una con criterio propio (por ejemplo,
   ampliar `C` si el mejor valor sale en un extremo de la rejilla).
2. Redactar o ajustar, para cada modelo, la ventaja esperada y la limitación (están en `MODELS`
   dentro de `src/models.py` y se copian solas al README).
3. Opcional: probar una variable adicional disponible al registro o un cambio de codificación, y
   reportar si mejora o no.

### D · Evaluación e informe (coordina)
1. Fijar y justificar la **métrica principal antes de ver resultados** (§9). Hacer el commit de
   `config.py` con `PRIMARY_METRIC` **antes** de la corrida final; así queda la evidencia en Git.
2. Hacer la corrida final, revisar la tabla por corte y redactar el análisis de §12.
3. Interpretar la matriz de confusión con los números reales (FP vs FN) y proponer un umbral.
4. Llenar la tabla de contribuciones (§14) con nombres, commits y PRs.

## 3. Flujo de Git

```bash
# D crea el repo en GitHub (público, o privado con el profesor como colaborador)
# y agrega a los integrantes en Settings → Collaborators.

# Commit inicial (lo hace D): estructura y configuración
git init && git checkout -b main
git add README.md requirements.txt .gitignore src/__init__.py src/config.py docs/
git commit -m "chore: estructura del proyecto, config y protocolo de equipo"
git remote add origin https://github.com/<usuario>/<repo>.git && git push -u origin main

# Cada integrante trabaja en su rama
git clone https://github.com/<usuario>/<repo>.git && cd <repo>
git checkout -b feat/datos            # feat/validacion, feat/modelos, feat/evaluacion
# ... editar, probar ...
git add src/io.py src/target.py src/data/nyc311_enero2025.json
git commit -m "feat(datos): carga con caché y target P_24h con label_known_at"
git push -u origin feat/datos
# Abrir Pull Request en GitHub -> lo revisa OTRO integrante -> merge a main
```

**Orden de merge** (cada módulo depende del anterior): **A → B → C → D**. Mientras falten módulos,
`train.py` no corre completo; para probar la rama propia se puede usar la prueba sintética
(`python tests/make_synthetic_data.py`), copiando localmente los módulos que aún no estén en `main`
sin hacerles commit.

**Reglas:**
* Nadie hace push directo a `main` después del commit inicial; todo entra por PR.
* Cada PR lo revisa alguien distinto al autor (deja al menos un comentario; también cuenta como contribución).
* Mensajes de commit: `feat(...)`, `fix(...)`, `docs(...)`, `exp(...)` para experimentos.
* Cada quien hace commits **desde su propia cuenta** (`git config user.name` / `user.email`)
  para que aparezcan en `git shortlog -sne`.
* No subir `mlflow.db`, `mlruns/` ni `.venv/` (ya están en `.gitignore`).

## 4. Calendario sugerido (ajustar a la fecha de entrega)

| Día | A · Datos | B · Validación | C · Modelos | D · Evaluación |
|---|---|---|---|---|
| 1 | Descarga, caché y conteos | Leer `temporal_split.py` | Leer `models.py` | Repo, roles, commit inicial, fija métrica |
| 2 | PR datos | Deslizante vs expansiva; prueba `GAP_DAYS=0` | Ajuste de rejillas | Revisa PR de A |
| 3 | Revisa PR de B | PR validación | PR modelos | Integra `evaluation.py`, `report.py` |
| 4 | Redacta §2–3 | Redacta §6–7 | Redacta §8 | **Corrida final** `python train.py --mlflow` |
| 5 | Revisión cruzada del README | ← | ← | Análisis §11–12, contribuciones, entrega |

## 5. Corrida final (la hace D, una sola vez, ya con todo en `main`)

```bash
git pull
python train.py --mlflow
git add README.md reports/
git commit -m "exp: corrida final con validación temporal y prueba en bloque reservado"
git push
```

Después de esta corrida **no se cambian rejillas ni métrica** con base en el resultado de la prueba.
Si algo se corrige, se documenta en el README como «cambio posterior» y se explica el motivo.

## 6. Lista de verificación antes de entregar

- [ ] El repo abre sin iniciar sesión (o el profesor tiene acceso).
- [ ] `pip install -r requirements.txt && python train.py` funciona en una computadora limpia.
- [ ] La caché de datos está versionada en `src/data/`.
- [ ] README: objetivo, fuente, definición de `P_24h`, dependencias y comando.
- [ ] Tabla de cortes con fechas y tamaños, incluida la prueba final (se genera sola).
- [ ] Modelos, hiperparámetros probados y justificación.
- [ ] Métrica principal justificada **antes** de los resultados (commit anterior a la corrida final).
- [ ] Tabla de métricas por corte, resultado final, matriz de confusión e interpretación FP/FN.
- [ ] Conclusión escrita por el equipo (no sólo el resumen automático).
- [ ] Tabla de contribuciones con nombre, rol y commit/PR de **cada** integrante.
- [ ] (Opcional) captura de `mlflow ui` en `reports/`.
- [ ] Enlace al repo entregado en Classroom.

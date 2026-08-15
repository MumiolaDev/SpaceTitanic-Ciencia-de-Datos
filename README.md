# Spaceship Titanic — Predicción de pasajeros transportados

Solución a la competencia de Kaggle [Spaceship Titanic](https://www.kaggle.com/competitions/spaceship-titanic): predecir, a partir de los datos de cada pasajero, si fue transportado a una dimensión alterna durante la colisión de la nave con una anomalía espacio-temporal. Es un ejercicio de clasificación binaria que cubre un pipeline completo de ciencia de datos: análisis exploratorio, feature engineering, comparación de modelos, ajuste de hiperparámetros y envío a Kaggle.

> Nota: el nombre del repositorio proviene de una versión anterior del proyecto. El contenido actual trabaja íntegramente sobre el dataset de Spaceship Titanic, no sobre el "Titanic" clásico de Kaggle.

## Resultado

Pipeline final (Hist Gradient Boosting, ajustado por `GridSearchCV`): **0.8120 de accuracy** sobre un conjunto de validación separado (20% de `train.csv`, nunca usado en el ajuste de hiperparámetros) y **0.80079 en el leaderboard público de Kaggle** — dentro del rango que logran las soluciones bien construidas para esta competencia (~0.80–0.81), sin explotar el data leak conocido del Titanic original.

## Estructura del proyecto

```
Data/                          # train.csv, test.csv, sample_submission.csv (dataset de Kaggle)
Analisis_Exploratorio.ipynb    # EDA: exploración de cada variable, hallazgos y features candidatas
Tratamiento.ipynb              # Pipeline de preprocesamiento, comparación de modelos, tuning y submission
TransformadoresLocales.py      # Transformadores sklearn (feature engineering) usados por el pipeline
generar_submission.py          # Genera submission.csv desde el pipeline final, sin abrir Jupyter
scripts/submit_kaggle.py       # Regenera la submission y la envía a la API de Kaggle
requirements.txt
```

## Enfoque

1. **Análisis exploratorio** (`Analisis_Exploratorio.ipynb`): se estudia cada columna original (`PassengerId`, `HomePlanet`/`Destination`, `Cabin`, `Age`, `Name`, gastos a bordo, `CryoSleep`, `VIP`) buscando relación con `Transported`, y de ahí se derivan las variables candidatas para el modelo (tamaño de grupo, itinerario tierra→TRAPPIST-1e, zona de cabina, número de familiares a bordo, gasto total, etc.).

2. **Preprocesamiento** (`TransformadoresLocales.py`): cada grupo de columnas se transforma con un `TransformerMixin` de sklearn independiente, combinados en un `ColumnTransformer` + `Pipeline`. Las estadísticas de imputación (mediana de edad, mediana de gasto, umbral de VIP, frecuencia de apellidos) se **aprenden en `fit()`** sobre el set de entrenamiento y se reutilizan en `transform()`, para no filtrar información del set de test hacia el preprocesamiento. El feature engineering se mantiene deliberadamente simple: `Age`, `N_cabina` y los 5 canales de gasto se dejan como números crudos en vez de agruparlos a mano en categorías, ya que un modelo de árboles/boosting encuentra mejores cortes que los que se puedan elegir a ojo.

3. **Modelado** (`Tratamiento.ipynb`): comparación de 7 familias de modelos (regresión logística, árbol de decisión, random forest, gradient boosting, hist gradient boosting, KNN, SVM) con validación cruzada de 5 folds sobre todas las características ya codificadas (One-Hot para categóricas, escalado para numéricas). El modelo ganador (Hist Gradient Boosting) se ajusta con `GridSearchCV` y se evalúa sobre un conjunto de validación separado (accuracy, classification report, matriz de confusión, importancia de variables por permutación). El pipeline final se reentrena sobre todo `train.csv` y genera `submission.csv` para Kaggle.

## Cómo correrlo

```bash
pip install -r requirements.txt
jupyter notebook
```

Abrir `Analisis_Exploratorio.ipynb` para el EDA y `Tratamiento.ipynb` para el pipeline de modelado (es autocontenido, corre de punta a punta por sí solo).

Para regenerar la submission sin abrir Jupyter, o para enviarla directamente a Kaggle (requiere credenciales de la API de Kaggle, ver comentarios en el script):

```bash
python generar_submission.py                              # sólo regenera submission.csv
python scripts/submit_kaggle.py -m "mensaje del intento"   # regenera y envía a Kaggle
```

## Notas técnicas

- El pipeline usa `set_output(transform="pandas")` de sklearn para conservar nombres de columna reales en cada paso, en vez de reconstruirlos a mano.
- La importancia de variables se calcula por permutación (`sklearn.inspection.permutation_importance`) sobre el conjunto de validación, para que sea comparable sin importar qué familia de modelo termine ganando.

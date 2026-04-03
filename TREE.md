repo/
│
├── configs/
│   ├── data.yaml
│   ├── model.yaml
│   ├── train.yaml
│   └── experiment.yaml
│
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
│
├── src/
│   ├── data/
│   │   ├── load.py
│   │   ├── clean.py
│   │   ├── impute.py
│   │   ├── scale.py
│   │   └── features.py
│   │
│   ├── models/
│   │   ├── architecture.py
│   │   ├── losses.py
│   │   └── metrics.py
│   │
│   ├── training/
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   └── loops.py
│   │
│   ├── utils/
│   │   ├── config.py
│   │   ├── logger.py
│   │   └── seed.py
│   │
│   └── pipelines/
│       └── full_pipeline.py
│
├── experiments/
│   ├── exp_001/
│   ├── exp_002/
│   └── ...
│
├── notebooks/
│
├── tests/
│
├── requirements.txt
└── README.md

# GLOSA

## `configs/`

Define **todo lo variable**. No contiene lógica.

* `data.yaml`

  * rutas (`raw_path`, `processed_path`)
  * columnas target/features
  * estrategia de split
  * parámetros de imputación/escalado

* `model.yaml`

  * arquitectura (capas, dimensiones, activaciones)
  * regularización (dropout, weight decay)

* `train.yaml`

  * batch size, epochs
  * optimizer, learning rate
  * scheduler
  * early stopping

* `experiment.yaml`

  * referencia a otros configs
  * seed
  * nombre del experimento

---

## `data/`

Solo datos. Sin código.

* `raw/`
  datos originales inmutables

* `interim/`
  outputs intermedios (ej: cleaned sin features)

* `processed/`
  dataset final listo para entrenamiento

---

## `src/data/`

Transformaciones puras y reutilizables.

* `load.py`

  * lectura de datos (`csv`, `parquet`, etc.)
  * validación básica (columnas, tipos)

* `clean.py`

  * eliminación de duplicados
  * normalización de nombres
  * filtros básicos

* `impute.py`

  * estrategias: mean, median, model-based
  * idealmente clases tipo `Imputer.fit/transform`

* `scale.py`

  * StandardScaler, MinMaxScaler
  * guardar parámetros (mean/std)

* `features.py`

  * creación de nuevas variables
  * encoding (one-hot, ordinal)
  * interacciones

Cada archivo define funciones o clases independientes:

```python
def clean_data(df): ...
def impute_missing(cfg): ...
```

---

## `src/models/`

Definición matemática del modelo.

* `architecture.py`

  * clases `Model(nn.Module)`
  * construcción dinámica desde config

* `losses.py`

  * funciones de pérdida custom

* `metrics.py`

  * accuracy, F1, RMSE, etc.

Ningún archivo aquí conoce el pipeline de datos ni entrenamiento.

---

## `src/training/`

Control del proceso de optimización.

* `train.py`

  * loop principal de entrenamiento
  * forward → loss → backward → step

* `evaluate.py`

  * evaluación en validation/test
  * cálculo de métricas

* `loops.py`

  * lógica reutilizable (train_step, eval_step)
  * evita duplicación

Ejemplo separación:

```python
def train_step(model, batch, optimizer): ...
def eval_step(model, batch): ...
```

---

## `src/utils/`

Infraestructura transversal.

* `config.py`

  * carga de YAML
  * merge de configs

* `logger.py`

  * logging estructurado (stdout, archivo)

* `seed.py`

  * fijar semillas (`numpy`, `torch`, etc.)

No contiene lógica de dominio.

---

## `src/pipelines/`

Orquestación completa.

* `full_pipeline.py`

  * ejecuta flujo end-to-end
  * conecta módulos sin lógica interna compleja

Estructura típica:

```python
data = load(...)
data = clean(...)
data = impute(...)
...
model = build_model(...)
train(...)
evaluate(...)
```

Aquí ocurre la composición, no la implementación.

---

## `experiments/`

Outputs versionados por corrida.

* `exp_001/`

  * `config.yaml` (snapshot exacto usado)
  * `model.pt` (pesos)
  * `metrics.json`
  * `logs.txt`

Cada experimento es inmutable.

---

## `notebooks/`

Exploración. No producción.

* EDA
* prototipos de features
* visualización

Nada crítico vive aquí.

---

## `tests/`

Verificación mínima.

* test de cada transformación (`clean`, `impute`, etc.)
* test de shapes
* test de consistencia train/test

---

## `README.md`

Contrato del repositorio:

* cómo ejecutar pipeline
* estructura
* dependencias

---

## Flujo real mapeado a archivos

```text
load.py        → carga
clean.py       → limpieza
impute.py      → imputación
scale.py       → escalamiento
features.py    → feature engineering
architecture.py→ modelo
train.py       → entrenamiento
evaluate.py    → testing
```

Orquestado por:

```text
full_pipeline.py
```

---

## Invariante estructural

* `src/data/` transforma datos
* `src/models/` define funciones
* `src/training/` optimiza parámetros
* `configs/` define comportamiento
* `pipelines/` conecta todo

Romper esa separación introduce acoplamiento y desorden inmediato.

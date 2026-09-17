# INF577: Can Dwarfs Help Giants?

Framework modular para el preprocesamiento, extracción de características y clasificación de espectros estelar 1D mediante Redes Neuronales Convolucionales (1D CNN).

## Descripcion General

Este proyecto implementa una canalización (pipeline) end-to-end orientada a la clasificación de clases espectrales estelares a partir de señales de flujo de luz discretizadas en función de la longitud de onda (\(\lambda \in [4503, 7374]\) Å).

Debido a la naturaleza continua y redundante de la señal espectral, el sistema aplica procesamiento de señales 1D (estimación de continuo espectral mediante filtro Savitzky-Golay, cálculo de derivadas espectrales y normalización por flujo máximo) seguido de la evaluación mediante una arquitectura convolucional 1D multicanal (`SpectrumCNN`).

## Arquitectura del Proyecto

El proyecto sigue una separación estricta de responsabilidades entre configuración, lógica de procesamiento, definición de modelo y orquestación de entrenamiento:

```text
INF577-Can-Dwarfs-help-Giants/
├── configs/               # Archivos de configuración YAML (datos, modelo, entrenamiento)
│   ├── data.yaml
│   └── train.yaml
├── data/                  # Almacenamiento de datos (inmutables y procesados)
│   ├── interim/
│   ├── processed/
│   └── raw/
├── experiments/           # Artefactos y checkpoints versionados por corrida
├── notebooks/             # Análisis exploratorio de datos (EDA) e investigaciones
├── src/                   # Código fuente principal
│   ├── data/              # Módulos de carga, limpieza, imputación y transformaciones
│   │   ├── clean.py
│   │   ├── features.py
│   │   ├── full_process.py
│   │   ├── impute.py
│   │   ├── load.py
│   │   └── scale.py
│   ├── models/            # Arquitectura del modelo, funciones de pérdida y métricas
│   │   ├── architecture.py
│   │   ├── losses.py
│   │   └── metrics.py
│   └── training/          # Lógica del loop de entrenamiento y evaluación
│       ├── evaluate.py
│       ├── loops.py
│       └── train.py
├── TREE.md                # Glosa técnica detallada de la estructura
└── README.md
```

## Pipeline de Preprocesamiento de Datos

El archivo `src/data/full_process.py` orquesta la transformación del espectro base en una representación multicanal balanceada:

1. **Re-muestreo (Resampling)**: Reducción dimensional de la grilla de flujo original a 480 bins por espectro.
2. **Estimación del Continuo**: Aplicación del filtro Savitzky-Golay (polinomio de orden 3, ventana de 111 bins) para aislar la forma global de emisión térmica del continuo espectral.
3. **Espectro Diferencial**: Estimación del gradiente de la señal para resaltar líneas espectrales de absorción y emisión (e.g., líneas de Balmer, He I, He II).
4. **Normalización**: Escalamiento mediante normalización por valor máximo absoluto (`max_abs_normalize`).
5. **Construcción de Canales**: Formación del tensor de entrada de forma `(N, 480, 3)`, integrando el flujo escalado, la componente ajustada y su primera derivada.

Los arreglos procesados finales se guardan en formato NumPy en `data/processed/X.npy` y `data/processed/y.npy`.

## Modelo y Entrenamiento

### Arquitectura (`SpectrumCNN`)
- **Entrada**: Tensor 3D de forma `(Batch, 480, 3)` o `(Batch, 3, 480)`.
- **Bloque Convolucional 1D**: 4 capas de convolución unidimensional (`in_channels=3 -> 32 -> 64 -> 128 -> 256`) con activación ReLU y `MaxPool1d`.
- **Pooling**: `AdaptiveAvgPool1d(1)` para reducir la dimensión espacial a un vector de características invariante a traslación.
- **Clasificador**: Capa densa (`Linear(256, 64)`), regularización por Dropout (\(p = 0.4\)) y capa de salida sigmoide para clasificación binaria/multiclase.

### Proceso de Entrenamiento
- **Estrategia de Split**: División estratificada (`train_val_test`, por defecto 70%/15%/15%).
- **Optimización**: Soporte para `Adam` y `AdamW` con decaimiento de tasa de aprendizaje mediante `ReduceLROnPlateau`.
- **Control de Invarianza y Parada**: Implementación de `EarlyStopping` basada en la pérdida del conjunto de validación (`val_loss`) y guardado automático de checkpoints (`best_model.pt` y `last_model.pt`).

## Instalación y Requisitos

### Requisitos Previos
- Python 3.10+
- PyTorch 2.0+
- NumPy, SciPy, Pandas, PyYAML, Scikit-Learn

### Instalación de Dependencias

```bash
pip install torch numpy scipy pandas pyyaml scikit-learn
```

## Modo de Uso

### 1. Ejecución del Pipeline de Preprocesamiento

Procesa los archivos crudos definidos en `configs/data.yaml` y genera las matrices `X.npy` y `y.npy`:

```bash
python -m src.data.full_process
```

### 2. Entrenamiento del Modelo

Entrena la arquitectura convolucional según los parámetros especificados en `configs/train.yaml`:

```bash
python -m src.training.train
```

Los checkpoints del modelo y los registros de entrenamiento se almacenarán en la ruta configurada en `configs/train.yaml` (ejemplo: `experiments/exp_001/`).

## Configuración

Toda la parametrización se encuentra centralizada en la carpeta `configs/`:

- `configs/data.yaml`: Controla las rutas de datos, la configuración del filtro Savitzky-Golay, las estrategias de escalamiento, división estratificada de datos y esquema de validación.
- `configs/train.yaml`: Controla el tamaño de lote (batch size), épocas, hiperparámetros de optimización, scheduler de tasa de aprendizaje y política de early stopping.

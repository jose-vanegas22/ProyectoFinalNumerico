# Redes neuronales en PyTorch: generalización, validación y dropout

Proyecto de la asignatura **Fundamentos de Análisis y Cálculo Numérico** – Universidad del Valle.
**Entrega 2:** guías 4 (*Fashion-MNIST Exercise*) y 5 (*Inference and Validation*) del curso *Deep Learning with PyTorch* de Udacity, aplicadas a dos conjuntos de datos:

- **Fashion-MNIST**: el conjunto propuesto en las guías originales.
- **Grape Disease Dataset**: el conjunto elegido por el grupo. Son hojas de uva en 4 clases: Black Rot, ESCA, Healthy y Leaf Blight.

**Integrantes**
- José David Vanegas Martínez
- Alejandro Medina García
- Alejandro Arias Gaviria

---

## Estructura del repositorio

```
├── MNIST/
│   ├── guia4MNIST.ipynb              # Guía 4: clasificador para Fashion-MNIST
│   ├── guia5MNIST.ipynb              # Guía 5: validación y dropout en Fashion-MNIST
│   └── helper.py                     # Funciones de visualización (adaptadas de Udacity)
├── nuevoDataset/
│   ├── guia4DatasetUvas.ipynb        # Guía 4 aplicada a Grape Disease
│   ├── guia5DatasetUvas.ipynb        # Guía 5 aplicada a Grape Disease
│   └── helper.py                     # helper.py con soporte para imágenes RGB y clases de uva
├── requirements.txt
└── .gitignore
```

---

## Requisitos e instalación

- Python 3.12
- No se requiere GPU: todo el entrenamiento se hizo en CPU.

```bash
# 1. Clonar el repositorio
git clone <URL-del-repositorio>
cd ProyectoFinalNumerico

# 2. Crear y activar el entorno virtual
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Abrir Jupyter
jupyter notebook
```

## Datos

Los conjuntos de datos **no se incluyen en el repositorio**: los notebooks los descargan automáticamente la primera vez que se ejecutan.

| Conjunto | Origen | Carpeta local |
|---|---|---|
| Fashion-MNIST | `torchvision.datasets.FashionMNIST` | `MNIST/F_MNIST_data/` |
| Grape Disease Dataset | Kaggle (`rm1000/grape-disease-dataset-original`), descargado con `kagglehub` | `nuevoDataset/data/grape-disease-dataset/` |

## Orden de ejecución

Cada notebook es independiente. Se recomienda ejecutarlos con **Kernel → Restart & Run All** en este orden:

1. `MNIST/guia4MNIST.ipynb`
2. `MNIST/guia5MNIST.ipynb`
3. `nuevoDataset/guia4DatasetUvas.ipynb`
4. `nuevoDataset/guia5DatasetUvas.ipynb`

Los resultados pueden variar ligeramente entre ejecuciones por tres fuentes de aleatoriedad: la inicialización de pesos, el orden aleatorio de los lotes y el dropout.

---

## Configuraciones

| Parámetro | Fashion-MNIST G4 | Fashion-MNIST G5 | Grape Disease G4 | Grape Disease G5 |
|---|---|---|---|---|
| Entradas | 784 | 784 | 150.528 (224×224×3) | 150.528 |
| Capas ocultas | 256, 128, 64 | 516, 256 | 256, 128, 64 | 256, 128, 64 |
| Dropout | No | 0,5 | No | 0,5 |
| Función de pérdida | CrossEntropyLoss | NLLLoss | CrossEntropyLoss | NLLLoss |
| Optimizador | Adam | Adam | Adam | Adam |
| Tasa de aprendizaje | 0,003 | 0,001 | 0,001 | 0,001 |
| Épocas | 3 | 2 | 3 | 3 |

## Resultados principales

| Experimento | Precisión en prueba | Brecha entrenamiento − prueba |
|---|---|---|
| Fashion-MNIST – Guía 4 | 86,31 % | 2,03 puntos |
| Fashion-MNIST – Guía 5 | 84,67 % | 1,49 puntos |
| Grape Disease – Guía 4 | 86,04 % | 4,02 puntos |
| Grape Disease – Guía 5 | 77,40 % | 1,61 puntos |
**Conclusiones principales**
- El dropout redujo la brecha entre entrenamiento y prueba en ambos conjuntos.
- Con pocas épocas, el dropout produjo subajuste.

En el informe se presentan además pruebas adicionales que muestran que entrenar más épocas y optimizar la arquitectura mejora la generalización: 86,97 % en Fashion-MNIST con 6 épocas y 90,4 % en Grape Disease con una red optimizada. El notebook de esas pruebas está enlazado en el informe.

## Adaptaciones respecto a las guías originales

Las guías de Udacity fueron escritas para PyTorch 1.x. Para ejecutarlas con PyTorch 2.14 se hicieron estos cambios:

- `transforms.Normalize((0.5,), (0.5,))` para las imágenes de un canal.
- `next(dataiter)` en lugar de `dataiter.next()`.
- `view` en lugar de `resize_` para aplanar las imágenes.
- `helper.py` adaptado para imágenes en escala de grises y RGB, y para nombres de clase personalizados.

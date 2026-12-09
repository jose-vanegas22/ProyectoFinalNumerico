"""Funciones auxiliares de graficación para las guías de Udacity (DL_PyTorch).

Versión adaptada para PyTorch 2.x: misma interfaz que el helper.py original
(imshow y view_classify), pero funciona con imágenes de 1 canal (MNIST /
Fashion-MNIST) y de 3 canales (RGB).
"""
import matplotlib.pyplot as plt
import numpy as np

FASHION_CLASSES = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                   'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle Boot']

# Mismo orden que asigna ImageFolder (orden alfabético de las carpetas)
GRAPE_CLASSES = ['Black Rot', 'ESCA', 'Healthy', 'Leaf Blight']


def imshow(image, ax=None, title=None, normalize=True):
    """Muestra una imagen (tensor de forma [C, H, W])."""
    if ax is None:
        fig, ax = plt.subplots()

    image = image.detach().cpu().numpy()
    if image.ndim == 3:
        image = image.transpose((1, 2, 0))      # [C, H, W] -> [H, W, C]
    if normalize:
        image = image * 0.5 + 0.5                # deshace Normalize(0.5, 0.5)
        image = np.clip(image, 0, 1)
    if image.ndim == 3 and image.shape[2] == 1:
        image = image.squeeze(2)                 # imagen en escala de grises

    ax.imshow(image, cmap='gray' if image.ndim == 2 else None)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.tick_params(axis='both', length=0)
    ax.set_xticklabels('')
    ax.set_yticklabels('')
    if title:
        ax.set_title(title)
    return ax


def view_classify(img, ps, version="MNIST", class_names=None):
    """Muestra una imagen junto con las probabilidades predichas por clase.

    version: 'MNIST' (dígitos 0-9) o 'Fashion' (prendas). Para otro dataset
    (por ejemplo, uvas) se pasa la lista de clases en class_names.
    """
    ps = ps.detach().cpu().numpy().squeeze()
    if class_names is None:
        class_names = FASHION_CLASSES if version == "Fashion" else [str(i) for i in range(10)]

    fig, (ax1, ax2) = plt.subplots(figsize=(6, 9), ncols=2)
    imshow(img.squeeze(0) if img.dim() == 4 else img, ax=ax1)
    ax1.axis('off')

    ax2.barh(np.arange(len(class_names)), ps)
    ax2.set_aspect(0.1)
    ax2.set_yticks(np.arange(len(class_names)))
    ax2.set_yticklabels(class_names, size='small')
    ax2.set_title('Class Probability')
    ax2.set_xlim(0, 1.1)
    plt.tight_layout()

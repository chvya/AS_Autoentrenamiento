"""Carga y preparación de datos para los experimentos.

Todos los conjuntos se generan con código o vienen incluidos en scikit-learn,
por lo que no se necesita conexión a internet. scikit-learn se usa aquí
únicamente para cargar o generar datos y para dividirlos, como permite la guía
(sección 4); el modelo propio no depende de él.
"""
from __future__ import annotations

import numpy as np
from sklearn.datasets import (load_breast_cancer, load_digits, make_blobs,
                              make_circles, make_moons)
from sklearn.model_selection import train_test_split

from .modelo_propio import SIN_ETIQUETA, EstandarizadorPropio

NOMBRES_DATASETS = ("breast_cancer", "moons", "circles", "blobs", "digits")


def cargar_dataset(nombre, semilla=0, ruido=0.2, n_muestras=600, separacion=3.0):
    """Devuelve ``(X, y)`` del conjunto indicado.

    ``ruido`` se aplica a ``moons`` y ``circles`` (desviación del ruido
    gaussiano) y ``separacion`` a ``blobs`` (distancia entre los centros).
    """
    if nombre == "breast_cancer":
        X, y = load_breast_cancer(return_X_y=True)
    elif nombre == "digits":
        X, y = load_digits(return_X_y=True)
    elif nombre == "moons":
        X, y = make_moons(n_samples=n_muestras, noise=ruido, random_state=semilla)
    elif nombre == "circles":
        X, y = make_circles(n_samples=n_muestras, noise=ruido, factor=0.5, random_state=semilla)
    elif nombre == "blobs":
        centros = np.array([[-separacion / 2, 0.0], [separacion / 2, 0.0]])
        X, y = make_blobs(n_samples=n_muestras, centers=centros, cluster_std=1.0, random_state=semilla)
    else:
        raise ValueError(f"Conjunto desconocido: {nombre!r}. Opciones: {NOMBRES_DATASETS}.")
    return np.asarray(X, dtype=float), np.asarray(y)


def ocultar_etiquetas(y, fraccion, semilla=0, minimo_por_clase=1):
    """Devuelve una copia de ``y`` con ``-1`` en las muestras sin etiqueta.

    Se conserva una fracción ``fraccion`` de etiquetas, elegida al azar de
    forma estratificada, y siempre al menos ``minimo_por_clase`` por clase.
    """
    y = np.asarray(y)
    rng = np.random.default_rng(semilla)
    clases = np.unique(y)
    n_total = max(int(round(fraccion * len(y))), minimo_por_clase * len(clases))
    elegidos = []
    for c in clases:
        idx = np.flatnonzero(y == c)
        cuota = max(minimo_por_clase, int(round(n_total * len(idx) / len(y))))
        cuota = min(cuota, len(idx))
        elegidos.append(rng.choice(idx, size=cuota, replace=False))
    elegidos = np.concatenate(elegidos)
    parcial = np.full_like(y, SIN_ETIQUETA)
    parcial[elegidos] = y[elegidos]
    return parcial


def desbalancear(X, y, proporcion_minoritaria, semilla=0):
    """Reduce la clase 1 hasta que represente ``proporcion_minoritaria`` del total.

    Se conservan todas las muestras de la clase 0 y se elige al azar un
    subconjunto de la clase 1. Solo aplica a problemas de dos clases.
    """
    rng = np.random.default_rng(semilla)
    i0, i1 = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    n1 = int(round(proporcion_minoritaria * len(i0) / (1.0 - proporcion_minoritaria)))
    n1 = max(2, min(n1, len(i1)))
    mantener = np.sort(np.concatenate([i0, rng.choice(i1, size=n1, replace=False)]))
    return X[mantener], y[mantener]


def preparar_particion(nombre, fraccion_etiquetada, semilla=0, ruido=0.2, n_muestras=600,
                       prueba=0.3, separacion=3.0, minimo_por_clase=1, desbalance=None,
                       n_etiquetadas=None):
    """Crea una partición reproducible para un experimento.

    Pasos: (1) cargar el conjunto; (2) separar un conjunto de prueba
    estratificado que nunca se usa para entrenar; (3) estandarizar con las
    estadísticas del conjunto de entrenamiento completo (solo características,
    sin usar etiquetas); (4) ocultar etiquetas del conjunto de entrenamiento.

    ``desbalance`` (proporción de la clase 1) y ``n_etiquetadas`` (número
    absoluto de etiquetas, en lugar de la fracción) son opcionales.

    Devuelve un diccionario con ``X_ent``, ``y_ent`` (verdadera, solo para
    medir), ``y_parcial`` (con ``-1``), ``X_prueba`` y ``y_prueba``.
    """
    X, y = cargar_dataset(nombre, semilla=semilla, ruido=ruido, n_muestras=n_muestras,
                          separacion=separacion)
    if desbalance is not None:
        X, y = desbalancear(X, y, desbalance, semilla=semilla)
    X_ent, X_pru, y_ent, y_pru = train_test_split(X, y, test_size=prueba, stratify=y,
                                                  random_state=semilla)
    esc = EstandarizadorPropio().fit(X_ent)
    X_ent, X_pru = esc.transform(X_ent), esc.transform(X_pru)
    if n_etiquetadas is not None:
        fraccion_etiquetada = n_etiquetadas / len(y_ent)
    y_parcial = ocultar_etiquetas(y_ent, fraccion_etiquetada, semilla=semilla,
                                  minimo_por_clase=minimo_por_clase)
    return {"X_ent": X_ent, "y_ent": y_ent, "y_parcial": y_parcial,
            "X_prueba": X_pru, "y_prueba": y_pru, "escalador": esc}


def voltear_etiquetas(y_parcial, y_verdadera, proporcion, semilla=0):
    """Invierte (cambia por otra clase) una proporción de las etiquetas conocidas.

    Se usa para estudiar la propagación de errores por pseudoetiquetas
    (ruido en las etiquetas iniciales). Solo modifica muestras ya etiquetadas.
    """
    rng = np.random.default_rng(semilla)
    y_nuevo = y_parcial.copy()
    conocidas = np.flatnonzero(y_parcial != SIN_ETIQUETA)
    n_cambio = int(round(proporcion * len(conocidas)))
    if n_cambio == 0:
        return y_nuevo
    cambiar = rng.choice(conocidas, size=n_cambio, replace=False)
    clases = np.unique(y_verdadera)
    for i in cambiar:
        otras = clases[clases != y_nuevo[i]]
        y_nuevo[i] = rng.choice(otras)
    return y_nuevo

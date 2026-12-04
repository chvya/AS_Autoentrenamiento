"""Muestreo por incertidumbre (aprendizaje activo) para comparar con el autoentrenamiento.

El aprendizaje activo elige qué muestras debe etiquetar una persona; el
autoentrenamiento decide qué etiquetas asigna el propio modelo. Ambos usan la
confianza del clasificador, pero con criterios opuestos: el autoentrenamiento
toma las predicciones más seguras y el muestreo por incertidumbre consulta las
más dudosas.
"""
from __future__ import annotations

import numpy as np

from .modelo_propio import RegresionLogisticaPropia


def puntaje_incertidumbre(proba, estrategia="menor_confianza"):
    """Puntaje de incertidumbre por muestra: mayor valor significa más duda."""
    proba = np.asarray(proba, dtype=float)
    if estrategia == "menor_confianza":
        return 1.0 - proba.max(axis=1)
    if estrategia == "margen":
        orden = np.sort(proba, axis=1)
        return -(orden[:, -1] - orden[:, -2])
    if estrategia == "entropia":
        return -np.sum(proba * np.log(proba + 1e-12), axis=1)
    raise ValueError("estrategia debe ser 'menor_confianza', 'margen' o 'entropia'.")


def seleccionar_consultas(modelo, X_pool, n, estrategia="menor_confianza"):
    """Índices (dentro de ``X_pool``) de las ``n`` muestras más inciertas."""
    puntaje = puntaje_incertidumbre(modelo.predict_proba(X_pool), estrategia)
    return np.argsort(-puntaje, kind="stable")[:n]


def curva_activa(X_ent, y_ent, X_prueba, y_prueba, n_inicial, presupuesto, paso,
                 metodo="incertidumbre", semilla=0, **kw_modelo):
    """Exactitud de prueba frente al número de etiquetas pedidas.

    ``metodo`` es ``"incertidumbre"`` (consulta las muestras más dudosas) o
    ``"aleatorio"`` (consulta muestras al azar). Comienza con ``n_inicial``
    etiquetas, con al menos una por clase, y pide ``paso`` etiquetas por ronda
    hasta llegar a ``presupuesto``. Devuelve ``(n_etiquetas, exactitudes)``.
    """
    rng = np.random.default_rng(semilla)
    clases = np.unique(y_ent)
    elegidos = [int(rng.choice(np.flatnonzero(y_ent == c))) for c in clases]
    resto = np.setdiff1d(np.arange(len(y_ent)), elegidos)
    elegidos += [int(i) for i in rng.choice(resto, size=max(0, n_inicial - len(elegidos)), replace=False)]
    conteos, exactitudes = [], []
    while True:
        modelo = RegresionLogisticaPropia(**kw_modelo).fit(X_ent[elegidos], y_ent[elegidos])
        conteos.append(len(elegidos))
        exactitudes.append(modelo.score(X_prueba, y_prueba))
        if len(elegidos) >= presupuesto:
            break
        pool = np.setdiff1d(np.arange(len(y_ent)), elegidos)
        n = min(paso, presupuesto - len(elegidos))
        if metodo == "incertidumbre":
            nuevos = pool[seleccionar_consultas(modelo, X_ent[pool], n)]
        elif metodo == "aleatorio":
            nuevos = rng.choice(pool, size=n, replace=False)
        else:
            raise ValueError("metodo debe ser 'incertidumbre' o 'aleatorio'.")
        elegidos += [int(i) for i in nuevos]
    return np.array(conteos), np.array(exactitudes)

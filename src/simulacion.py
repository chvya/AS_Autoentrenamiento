"""Lógica del simulador: ejecuta el autoentrenamiento y calcula las métricas por iteración.

Se mantiene separada de la interfaz (``simulador/app.py``) para poder probarla
sin Streamlit. Solo se admiten conjuntos de dos características (se dibujan en
el plano) y dos clases.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .datos import preparar_particion, voltear_etiquetas
from .modelo_propio import SIN_ETIQUETA, AutoEntrenamientoPropio, RegresionLogisticaPropia
from .visualizacion import probabilidad_clase1

DATASETS_SIMULADOR = ("moons", "circles", "blobs")


def _base(learning_rate=0.5, max_iter=500, l2=0.01, semilla=0):
    return RegresionLogisticaPropia(learning_rate=learning_rate, max_iter=max_iter, tol=1e-6, l2=l2,
                                    random_state=semilla)


def exactitud_de_foto(foto, X, y):
    """Exactitud de los parámetros guardados en una iteración sobre (X, y)."""
    return float(np.mean((probabilidad_clase1(foto, X) >= 0.5).astype(int) == y))


def simular(dataset="moons", fraccion=0.05, umbral=0.9, semilla=0, ruido=0.2, n_muestras=600,
            criterio="threshold", k_best=10, max_iter=10, ruido_etiquetas=0.0, separacion=3.0, l2=0.01):
    """Ejecuta una simulación completa y devuelve un diccionario con todo lo necesario para dibujarla."""
    if dataset not in DATASETS_SIMULADOR:
        raise ValueError(f"Conjunto no admitido en el simulador: {dataset}")
    d = preparar_particion(dataset, fraccion, semilla=semilla, ruido=ruido, n_muestras=n_muestras,
                           separacion=separacion)
    X, y_ver, yp = d["X_ent"], d["y_ent"], d["y_parcial"]
    if ruido_etiquetas > 0:
        yp = voltear_etiquetas(yp, y_ver, ruido_etiquetas, semilla=semilla)
    etiq = yp != SIN_ETIQUETA
    solo = _base(l2=l2, semilla=semilla).fit(X[etiq], yp[etiq])
    total = _base(l2=l2, semilla=semilla).fit(X, y_ver)
    auto = AutoEntrenamientoPropio(base_estimator=_base(l2=l2, semilla=semilla), threshold=umbral,
                                   criterion=criterio, k_best=k_best, max_iter=max_iter,
                                   random_state=semilla).fit(X, yp)
    Xp, yt = d["X_prueba"], d["y_prueba"]
    filas = []
    for h in auto.historial_:
        nuevos = h["indices_nuevos"]
        prec = float(np.mean(auto.transduction_[nuevos] == y_ver[nuevos])) if len(nuevos) else np.nan
        filas.append({
            "iteración": h["iteracion"], "etiquetadas": h["n_etiquetadas"], "sin etiqueta": h["n_sin_etiqueta"],
            "nuevas pseudoetiquetas": int(len(nuevos)), "precisión de las nuevas": prec,
            "exactitud de prueba": exactitud_de_foto(h, Xp, yt),
        })
    pseudo = auto.labeled_iter_ > 0
    return {
        "X": X, "y_verdadera": y_ver, "y_parcial": yp, "X_prueba": Xp, "y_prueba": yt,
        "auto": auto, "solo": solo, "total": total,
        "tabla": pd.DataFrame(filas),
        "resumen": {
            "exactitud_solo_etiquetadas": float(solo.score(Xp, yt)),
            "exactitud_autoentrenamiento": float(auto.score(Xp, yt)),
            "exactitud_todas_las_etiquetas": float(total.score(Xp, yt)),
            "n_etiquetadas": int(etiq.sum()), "n_pseudoetiquetas": int(pseudo.sum()),
            "precision_pseudoetiquetas": float(np.mean(auto.transduction_[pseudo] == y_ver[pseudo]))
            if pseudo.any() else float("nan"),
            "iteraciones": int(auto.n_iter_), "terminacion": auto.termination_condition_,
        },
    }

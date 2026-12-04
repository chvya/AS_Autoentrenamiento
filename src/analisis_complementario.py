"""Análisis complementarios que respaldan el informe (no son experimentos de C5).

Genera tres archivos CSV en la carpeta de salida:

* ``particiones.csv``: tamaños de entrenamiento y prueba y número de muestras
  etiquetadas para cada porcentaje de etiquetas.
* ``costo_computacional.csv``: tiempo de ajuste, iteraciones y pasos de descenso
  por gradiente de los tres modelos de la comparación.
* ``verificacion_numerica.csv``: error del gradiente analítico frente al numérico
  y diferencia con la regresión logística de scikit-learn (solo como referencia).
* ``terminaciones_e1.csv``: iteraciones y condición de parada del autoentrenamiento
  en e1 (requiere ``e1_porcentaje_etiquetas.csv``).

Uso::

    python -m src.analisis_complementario --salida resultados
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd

from .datos import cargar_dataset, preparar_particion
from .modelo_propio import (SIN_ETIQUETA, AutoEntrenamientoPropio, EstandarizadorPropio,
                            RegresionLogisticaPropia)

CONJUNTOS = ["breast_cancer", "digits", "moons", "circles", "blobs"]
PORCENTAJES = [0.01, 0.05, 0.10, 0.20]


def particiones(semilla=0):
    filas = []
    for nombre in CONJUNTOS:
        fila = {"dataset": nombre}
        for f in PORCENTAJES:
            d = preparar_particion(nombre, f, semilla=semilla)
            fila["n_entrenamiento"] = len(d["y_ent"])
            fila["n_prueba"] = len(d["y_prueba"])
            fila["n_clases"] = len(np.unique(d["y_ent"]))
            fila["prop_clase_mayoritaria"] = float(np.bincount(d["y_ent"]).max() / len(d["y_ent"]))
            fila[f"etiquetadas_{int(f * 100)}pct"] = int((d["y_parcial"] != SIN_ETIQUETA).sum())
        filas.append(fila)
    return pd.DataFrame(filas)


def costo(semillas=range(10), fraccion=0.05):
    filas = []
    # Ajuste de calentamiento para que la primera medición no incluya la carga de bibliotecas.
    d0 = preparar_particion("moons", fraccion, semilla=0)
    RegresionLogisticaPropia(learning_rate=0.5, max_iter=50).fit(d0["X_ent"], d0["y_ent"])
    for nombre in CONJUNTOS:
        reg = []
        for s in semillas:
            d = preparar_particion(nombre, fraccion, semilla=s)
            X, yp, ye = d["X_ent"], d["y_parcial"], d["y_ent"]
            etiq = yp != SIN_ETIQUETA
            base = dict(learning_rate=0.5, max_iter=500, tol=1e-6, l2=0.01)
            t0 = time.perf_counter()
            solo = RegresionLogisticaPropia(**base).fit(X[etiq], yp[etiq])
            t1 = time.perf_counter()
            auto = AutoEntrenamientoPropio(RegresionLogisticaPropia(**base), threshold=0.9,
                                           max_iter=10).fit(X, yp)
            t2 = time.perf_counter()
            total = RegresionLogisticaPropia(**base).fit(X, ye)
            t3 = time.perf_counter()
            reg.append(dict(t_solo=t1 - t0, t_auto=t2 - t1, t_total=t3 - t2,
                            iter_auto=auto.n_iter_, pasos_solo=solo.n_iter_,
                            pasos_total=total.n_iter_, pasos_final_auto=auto.estimator_.n_iter_,
                            n_entrenamiento=len(yp), n_etiquetadas=int(etiq.sum())))
        r = pd.DataFrame(reg)
        filas.append(dict(
            dataset=nombre, n_entrenamiento=int(r.n_entrenamiento.iloc[0]),
            n_etiquetadas=int(r.n_etiquetadas.iloc[0]),
            t_solo_ms=1e3 * r.t_solo.mean(), t_auto_ms=1e3 * r.t_auto.mean(),
            t_total_ms=1e3 * r.t_total.mean(), iter_auto=r.iter_auto.mean(),
            pasos_solo=r.pasos_solo.mean(), pasos_final_auto=r.pasos_final_auto.mean(),
            pasos_total=r.pasos_total.mean()))
    return pd.DataFrame(filas)


def verificacion_numerica():
    filas = []
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3))
    y = (X[:, 0] - 0.5 * X[:, 1] + rng.normal(scale=0.5, size=40) > 0).astype(int)
    for l2 in (0.0, 0.01, 0.1):
        m = RegresionLogisticaPropia(l2=l2)
        m.classes_ = np.array([0, 1])
        Y = m._objetivos(y)
        W, b = rng.normal(size=(3, 1)), np.array([0.3])
        gW, gb = m._gradiente(X, Y, W, b)
        eps, errores = 1e-6, []
        for i in range(3):
            mas, menos = W.copy(), W.copy()
            mas[i, 0] += eps
            menos[i, 0] -= eps
            num = (m._perdida(X, Y, mas, b) - m._perdida(X, Y, menos, b)) / (2 * eps)
            errores.append(abs(gW[i, 0] - num))
        num_b = (m._perdida(X, Y, W, b + eps) - m._perdida(X, Y, W, b - eps)) / (2 * eps)
        errores.append(abs(gb[0] - num_b))
        filas.append(dict(prueba=f"gradiente, lambda={l2}", valor=max(errores),
                          descripcion="error absoluto máximo frente a diferencias finitas centrales"))
    # Referencia externa (scikit-learn solo en la prueba)
    from sklearn.linear_model import LogisticRegression
    Xc, yc = cargar_dataset("breast_cancer")
    Xc = EstandarizadorPropio().fit_transform(Xc)
    l2 = 0.01
    propio = RegresionLogisticaPropia(learning_rate=0.5, max_iter=20000, tol=1e-13, l2=l2).fit(Xc, yc)
    ref = LogisticRegression(C=1.0 / (len(yc) * l2), tol=1e-12, max_iter=10000).fit(Xc, yc)
    filas.append(dict(prueba="coeficientes frente a scikit-learn",
                      valor=float(np.abs(propio.coef_ - ref.coef_).max()),
                      descripcion="diferencia absoluta máxima en los 30 coeficientes"))
    filas.append(dict(prueba="sesgo frente a scikit-learn",
                      valor=float(abs(propio.intercept_[0] - ref.intercept_[0])),
                      descripcion="diferencia absoluta del sesgo"))
    filas.append(dict(prueba="predicciones frente a scikit-learn",
                      valor=float((propio.predict(Xc) == ref.predict(Xc)).mean()),
                      descripcion="proporción de predicciones iguales (569 muestras)"))
    filas.append(dict(prueba="pasos de descenso hasta converger",
                      valor=float(propio.n_iter_),
                      descripcion="tolerancia 1e-13, tasa 0.5, tope de 20000 pasos"))
    return pd.DataFrame(filas)


def terminaciones(carpeta="resultados"):
    """Iteraciones y condición de parada del autoentrenamiento en e1 (a partir de los CSV)."""
    df = pd.read_csv(os.path.join(carpeta, "e1_porcentaje_etiquetas.csv"))
    filas = []
    for (ds, f), g in df.groupby(["dataset", "fraccion"]):
        filas.append(dict(dataset=ds, fraccion=f, corridas=len(g), iter_media=g.n_iter.mean(),
                          pct_no_change=100 * (g.terminacion == "no_change").mean(),
                          pct_all_labeled=100 * (g.terminacion == "all_labeled").mean(),
                          pct_max_iter=100 * (g.terminacion == "max_iter").mean(),
                          pct_sin_pseudo=100 * (g.n_pseudo == 0).mean()))
    return pd.DataFrame(filas)


def principal(salida="resultados"):
    os.makedirs(salida, exist_ok=True)
    particiones().to_csv(os.path.join(salida, "particiones.csv"), index=False)
    costo().to_csv(os.path.join(salida, "costo_computacional.csv"), index=False)
    verificacion_numerica().to_csv(os.path.join(salida, "verificacion_numerica.csv"), index=False)
    terminaciones(salida).to_csv(os.path.join(salida, "terminaciones_e1.csv"), index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--salida", default="resultados")
    principal(ap.parse_args().salida)

"""Experimentos controlados de la sección C5.

Reglas de diseño (guía, sección 3, C5)
--------------------------------------
* Cada experimento parte de una pregunta.
* En cada barrido cambia una sola variable; las demás se mantienen en los
  valores de ``CONFIG_BASE``.
* Cada configuración se repite con varias semillas y se reporta la media y la
  desviación estándar.
* Para cada semilla se comparan tres modelos sobre el mismo conjunto de
  prueba, que nunca se usa para entrenar: regresión logística solo con las
  etiquetadas, autoentrenamiento y regresión logística con todas las etiquetas.

Uso desde la línea de comandos::

    python -m src.experimentos --semillas 20 --salida resultados
    python -m src.experimentos --rapido            # 3 semillas, sin dígitos
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score, f1_score

from .aprendizaje_activo import curva_activa
from .datos import preparar_particion, voltear_etiquetas
from .modelo_propio import (SIN_ETIQUETA, AutoEntrenamientoPropio,
                            RegresionLogisticaPropia, sigmoide)

CONFIG_BASE = dict(
    dataset="moons", fraccion=0.05, ruido=0.2, n_muestras=600, separacion=3.0,
    desbalance=None, n_etiquetadas=None, ruido_etiquetas=0.0,
    umbral=0.9, criterio="threshold", k_best=10, max_iter_auto=10,
    learning_rate=0.5, max_iter_base=500, tol=1e-6, l2=0.01,
)


# ---------------------------------------------------------------------------
# Una corrida: un conjunto de datos, una semilla, tres modelos
# ---------------------------------------------------------------------------
def _modelo_base(cfg, semilla):
    return RegresionLogisticaPropia(learning_rate=cfg["learning_rate"], max_iter=cfg["max_iter_base"],
                                    tol=cfg["tol"], l2=cfg["l2"], random_state=semilla)


def corrida(cfg, semilla):
    """Ejecuta los tres modelos para una configuración y una semilla."""
    cfg = {**CONFIG_BASE, **cfg}
    d = preparar_particion(cfg["dataset"], cfg["fraccion"], semilla=semilla, ruido=cfg["ruido"],
                           n_muestras=cfg["n_muestras"], separacion=cfg["separacion"],
                           desbalance=cfg["desbalance"], n_etiquetadas=cfg["n_etiquetadas"])
    X, y_ver, yp = d["X_ent"], d["y_ent"], d["y_parcial"]
    if cfg["ruido_etiquetas"] > 0:
        yp = voltear_etiquetas(yp, y_ver, cfg["ruido_etiquetas"], semilla=semilla)
    etiq = yp != SIN_ETIQUETA

    solo = _modelo_base(cfg, semilla).fit(X[etiq], yp[etiq])
    total = _modelo_base(cfg, semilla).fit(X, y_ver)
    auto = AutoEntrenamientoPropio(base_estimator=_modelo_base(cfg, semilla), threshold=cfg["umbral"],
                                   criterion=cfg["criterio"], k_best=cfg["k_best"],
                                   max_iter=cfg["max_iter_auto"], random_state=semilla).fit(X, yp)
    Xp, yt = d["X_prueba"], d["y_prueba"]
    pseudo = auto.labeled_iter_ > 0
    binario = len(np.unique(y_ver)) == 2
    fila = {**cfg, "semilla": semilla, "n_entrenamiento": len(yp), "n_etiquetadas": int(etiq.sum()),
            "n_pseudo": int(pseudo.sum()), "n_iter": auto.n_iter_, "terminacion": auto.termination_condition_,
            "prec_pseudo": float(np.mean(auto.transduction_[pseudo] == y_ver[pseudo])) if pseudo.any() else np.nan,
            "n_parametros": auto.n_parametros_}
    for nombre, m in (("sup_etiq", solo), ("auto", auto), ("sup_total", total)):
        pred = m.predict(Xp)
        fila[f"acc_{nombre}"] = float(np.mean(pred == yt))
        fila[f"bal_{nombre}"] = float(balanced_accuracy_score(yt, pred))
        if binario:
            fila[f"f1_{nombre}"] = float(f1_score(yt, pred, pos_label=1, zero_division=0))
    return fila


def barrido(configs, semillas, n_jobs=2):
    """Ejecuta ``corrida`` para cada configuración y semilla; devuelve un DataFrame."""
    tareas = [(c, s) for c in configs for s in semillas]
    filas = Parallel(n_jobs=n_jobs)(delayed(corrida)(c, s) for c, s in tareas)
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# Definición de los experimentos
# ---------------------------------------------------------------------------
def e1_porcentaje_etiquetas(semillas, datasets=("breast_cancer", "moons", "circles", "digits")):
    """¿Cuánto mejora el autoentrenamiento al variar el porcentaje de etiquetas?"""
    cfgs = [dict(dataset=d, fraccion=f) for d in datasets for f in (0.01, 0.05, 0.10, 0.20)]
    return barrido(cfgs, semillas)


def e2_umbral(semillas):
    """¿Cómo cambia el resultado con el umbral de confianza?"""
    cfgs = [dict(dataset=d, umbral=u) for d in ("breast_cancer", "moons")
            for u in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)]
    return barrido(cfgs, semillas)


def e3_ruido_etiquetas(semillas):
    """¿Se propagan los errores de las etiquetas iniciales?"""
    cfgs = [dict(dataset=d, fraccion=0.10, ruido_etiquetas=r) for d in ("breast_cancer", "moons")
            for r in (0.0, 0.10, 0.20)]
    return barrido(cfgs, semillas)


def e4_forma(semillas):
    """¿Importa que los datos sean linealmente separables?"""
    cfgs = [dict(dataset="blobs", separacion=5.0, etiqueta_forma="Separables (blobs, d=5.0)"),
            dict(dataset="blobs", separacion=2.0, etiqueta_forma="Solapados (blobs, d=2.0)"),
            dict(dataset="moons", ruido=0.2, etiqueta_forma="No lineal (moons)"),
            dict(dataset="circles", ruido=0.1, etiqueta_forma="No lineal (circles)")]
    return barrido(cfgs, semillas)


def e5_ruido_caracteristicas(semillas):
    """¿Qué efecto tiene el ruido en las características?"""
    cfgs = [dict(dataset="moons", ruido=r) for r in (0.05, 0.2, 0.4)]
    return barrido(cfgs, semillas)


def e6_tamano(semillas):
    """¿Qué efecto tiene el tamaño del conjunto sin etiqueta con 10 etiquetas fijas?"""
    cfgs = [dict(dataset=d, n_muestras=n, n_etiquetadas=10, separacion=3.0)
            for d in ("moons", "blobs") for n in (150, 300, 600, 1200)]
    return barrido(cfgs, semillas)


def e7_desbalance(semillas):
    """¿Qué efecto tiene el desbalance de clases?"""
    cfgs = [dict(dataset=d, fraccion=0.10, desbalance=p, separacion=3.0)
            for d in ("moons", "blobs") for p in (0.5, 0.3, 0.1)]
    return barrido(cfgs, semillas)


def e8_criterio_y_parada(semillas):
    """¿Qué efecto tienen el criterio de selección y el número de iteraciones?"""
    cfgs = [dict(dataset=d, etiqueta_ajuste=a, **kw) for d in ("breast_cancer", "moons") for a, kw in (
        ("umbral 0.9, 1 iteración", dict(umbral=0.9, max_iter_auto=1)),
        ("umbral 0.9, 3 iteraciones", dict(umbral=0.9, max_iter_auto=3)),
        ("umbral 0.9, 10 iteraciones", dict(umbral=0.9, max_iter_auto=10)),
        ("umbral 0.9, 30 iteraciones", dict(umbral=0.9, max_iter_auto=30)),
        ("k mejores = 1, 10 iteraciones", dict(criterio="k_best", k_best=1, max_iter_auto=10)),
        ("k mejores = 5, 10 iteraciones", dict(criterio="k_best", k_best=5, max_iter_auto=10)),
        ("k mejores = 20, 10 iteraciones", dict(criterio="k_best", k_best=20, max_iter_auto=10)),
    )]
    return barrido(cfgs, semillas)


def e9_regularizacion(semillas):
    """¿Qué efecto tiene la regularización L2 del clasificador base?"""
    cfgs = [dict(dataset=d, l2=l) for d in ("breast_cancer", "moons") for l in (0.0, 0.01, 0.1, 1.0)]
    return barrido(cfgs, semillas)


def e10_activo(semillas, datasets=("moons", "breast_cancer")):
    """Relación con el aprendizaje activo: etiquetas pedidas por incertidumbre o al azar."""
    filas = []
    for nombre in datasets:
        for s in semillas:
            d = preparar_particion(nombre, 0.05, semilla=s)
            kw = dict(learning_rate=0.5, max_iter=300, tol=1e-6, l2=0.01)
            for metodo in ("aleatorio", "incertidumbre"):
                n, acc = curva_activa(d["X_ent"], d["y_ent"], d["X_prueba"], d["y_prueba"],
                                      n_inicial=4, presupuesto=40, paso=4, metodo=metodo, semilla=s, **kw)
                filas += [dict(dataset=nombre, metodo=metodo, semilla=s, n_etiquetas=int(a), exactitud=float(b))
                          for a, b in zip(n, acc)]
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# Estudio de caso: evolución por iteración y propagación de errores
# ---------------------------------------------------------------------------
def _exactitud_desde_foto(foto, clases, X, y):
    """Exactitud de prueba con los parámetros guardados en una iteración."""
    Z = X @ foto["coef"].T + foto["intercepto"]
    if Z.shape[1] == 1:
        p1 = sigmoide(Z[:, 0])
        pred = clases[(p1 >= 0.5).astype(int)]
    else:
        pred = clases[np.argmax(Z, axis=1)]
    return float(np.mean(pred == y))


def estudio_por_iteracion(dataset, semilla, fraccion=0.10, umbral=0.9, ruido_etiquetas=0.0,
                          max_iter_auto=15, **kw):
    """Serie por iteración: pseudoetiquetas acumuladas, precisión y exactitud de prueba."""
    cfg = {**CONFIG_BASE, "dataset": dataset, "fraccion": fraccion, "umbral": umbral,
           "ruido_etiquetas": ruido_etiquetas, "max_iter_auto": max_iter_auto, **kw}
    d = preparar_particion(cfg["dataset"], cfg["fraccion"], semilla=semilla, ruido=cfg["ruido"],
                           n_muestras=cfg["n_muestras"], separacion=cfg["separacion"])
    X, y_ver, yp = d["X_ent"], d["y_ent"], d["y_parcial"]
    if ruido_etiquetas > 0:
        yp = voltear_etiquetas(yp, y_ver, ruido_etiquetas, semilla=semilla)
    auto = AutoEntrenamientoPropio(base_estimator=_modelo_base(cfg, semilla), threshold=umbral,
                                   max_iter=max_iter_auto, random_state=semilla).fit(X, yp)
    filas = []
    for h in auto.historial_:
        k = h["iteracion"]
        pseudo = (auto.labeled_iter_ > 0) & (auto.labeled_iter_ <= k)
        filas.append({"dataset": dataset, "semilla": semilla, "ruido_etiquetas": ruido_etiquetas,
                      "umbral": umbral, "iteracion": k, "n_pseudo": int(pseudo.sum()),
                      "prec_pseudo": float(np.mean(auto.transduction_[pseudo] == y_ver[pseudo])) if pseudo.any() else np.nan,
                      "acc_prueba": _exactitud_desde_foto(h, auto.classes_, d["X_prueba"], d["y_prueba"])})
    return pd.DataFrame(filas)


def e11_propagacion(semillas):
    """Serie por iteración con 0 %, 10 % y 20 % de etiquetas iniciales erróneas."""
    series = [estudio_por_iteracion(ds, s, ruido_etiquetas=r, fraccion=0.10, umbral=0.9)
              for ds in ("breast_cancer", "moons") for r in (0.0, 0.10, 0.20) for s in semillas]
    return pd.concat(series, ignore_index=True)


EXPERIMENTOS = {
    "e1_porcentaje_etiquetas": e1_porcentaje_etiquetas,
    "e2_umbral": e2_umbral,
    "e3_ruido_etiquetas": e3_ruido_etiquetas,
    "e4_forma": e4_forma,
    "e5_ruido_caracteristicas": e5_ruido_caracteristicas,
    "e6_tamano": e6_tamano,
    "e7_desbalance": e7_desbalance,
    "e8_criterio_y_parada": e8_criterio_y_parada,
    "e9_regularizacion": e9_regularizacion,
    "e10_activo": e10_activo,
    "e11_propagacion": e11_propagacion,
}


# ---------------------------------------------------------------------------
# Resúmenes
# ---------------------------------------------------------------------------
def media_desviacion(df, agrupar, metricas):
    """Media y desviación estándar muestral (ddof = 1) por grupo."""
    g = df.groupby(agrupar, dropna=False, sort=False)[list(metricas)]
    media, desv = g.mean(), g.std(ddof=1)
    media.columns = [f"{c}_media" for c in media.columns]
    desv.columns = [f"{c}_desv" for c in desv.columns]
    return pd.concat([media, desv], axis=1).reset_index()


def ejecutar_todo(semillas, salida, nombres=None, omitir_digitos=False, verbose=True):
    """Ejecuta los experimentos y guarda un CSV por experimento en ``salida``."""
    os.makedirs(salida, exist_ok=True)
    resultados = {}
    for nombre, f in EXPERIMENTOS.items():
        if nombres and nombre not in nombres:
            continue
        t = time.time()
        if nombre == "e1_porcentaje_etiquetas" and omitir_digitos:
            df = f(semillas, datasets=("breast_cancer", "moons", "circles"))
        elif nombre == "e1_porcentaje_etiquetas":
            df = f(semillas, datasets=("breast_cancer", "moons", "circles"))
            semillas_d = semillas[: max(3, len(semillas) // 3)]
            dd = f(semillas_d, datasets=("digits",))
            df = pd.concat([df, dd], ignore_index=True)
        else:
            df = f(semillas)
        df.to_csv(os.path.join(salida, f"{nombre}.csv"), index=False)
        resultados[nombre] = df
        if verbose:
            print(f"{nombre}: {len(df)} filas en {time.time() - t:.1f} s", flush=True)
    return resultados


def principal():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--semillas", type=int, default=20, help="número de semillas (0, 1, ..., n-1)")
    ap.add_argument("--salida", default="resultados", help="carpeta de salida de los CSV")
    ap.add_argument("--rapido", action="store_true", help="3 semillas y sin el conjunto de dígitos")
    ap.add_argument("--solo", nargs="*", help="nombres de los experimentos a ejecutar")
    a = ap.parse_args()
    n = 3 if a.rapido else a.semillas
    ejecutar_todo(list(range(n)), a.salida, nombres=a.solo, omitir_digitos=a.rapido)


if __name__ == "__main__":
    principal()

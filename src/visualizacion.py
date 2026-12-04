"""Figuras del informe y funciones de dibujo compartidas con el simulador.

Se usa una paleta apta para daltonismo (Okabe-Ito) y se evita depender solo del
color: los modelos se distinguen también por el tipo de línea y de marcador.
"""
from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .modelo_propio import SIN_ETIQUETA, sigmoide

AZUL, NARANJA, VERDE, GRIS, ROJO = "#0072B2", "#D55E00", "#009E73", "#7f7f7f", "#CC3333"
COLORES_CLASE = {0: AZUL, 1: NARANJA}
ESTILO = {
    "sup_etiq": dict(color=GRIS, marker="s", ls="--", label="Solo etiquetadas"),
    "auto": dict(color=AZUL, marker="o", ls="-", label="Autoentrenamiento"),
    "sup_total": dict(color=VERDE, marker="^", ls=":", label="Todas las etiquetas"),
}
NOMBRE_DATASET = {"breast_cancer": "Breast Cancer", "moons": "Moons", "circles": "Circles",
                  "digits": "Digits", "blobs": "Blobs"}

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    "figure.dpi": 120, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def guardar(fig, ruta_sin_extension):
    """Guarda la figura en PDF (para LaTeX) y en PNG (para README y presentación)."""
    os.makedirs(os.path.dirname(ruta_sin_extension) or ".", exist_ok=True)
    fig.savefig(ruta_sin_extension + ".pdf")
    fig.savefig(ruta_sin_extension + ".png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Dibujo del estado del autoentrenamiento (también usado por el simulador)
# ---------------------------------------------------------------------------
def probabilidad_clase1(foto, malla):
    """Probabilidad de la clase 1 con los parámetros guardados en una iteración."""
    z = malla @ foto["coef"].T + foto["intercepto"]
    return sigmoide(z[:, 0])


def dibujar_iteracion(ax, X, y_parcial, auto, k, y_verdadera=None, resolucion=200, titulo=True):
    """Dibuja el estado del autoentrenamiento tras la iteración ``k`` (datos de 2 dimensiones).

    * Fondo: probabilidad de la clase 1 y frontera de decisión (nivel 0.5).
    * Círculos grandes con borde negro: etiquetas originales.
    * Cuadrados: pseudoetiquetas asignadas hasta la iteración ``k``; los de la
      iteración ``k`` llevan borde negro.
    * Círculos huecos grises: muestras todavía sin etiqueta.
    """
    h = auto.historial_[k]
    x0, x1 = X[:, 0], X[:, 1]
    mx, my = 0.1 * np.ptp(x0), 0.1 * np.ptp(x1)
    gx, gy = np.meshgrid(np.linspace(x0.min() - mx, x0.max() + mx, resolucion),
                         np.linspace(x1.min() - my, x1.max() + my, resolucion))
    p1 = probabilidad_clase1(h, np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
    ax.contourf(gx, gy, p1, levels=[0, 0.5, 1], colors=[AZUL, NARANJA], alpha=0.10)
    ax.contour(gx, gy, p1, levels=[0.5], colors="k", linewidths=1.2)

    original = y_parcial != SIN_ETIQUETA
    pseudo = (auto.labeled_iter_ > 0) & (auto.labeled_iter_ <= k)
    pendiente = ~(original | pseudo)
    ax.scatter(x0[pendiente], x1[pendiente], s=14, facecolors="none", edgecolors=GRIS, linewidths=0.7,
               label=f"Sin etiqueta ({pendiente.sum()})")
    for c in (0, 1):
        m = pseudo & (auto.transduction_ == c) & (auto.labeled_iter_ < k)
        ax.scatter(x0[m], x1[m], s=16, marker="s", color=COLORES_CLASE[c], alpha=0.75, linewidths=0)
        m = pseudo & (auto.transduction_ == c) & (auto.labeled_iter_ == k)
        ax.scatter(x0[m], x1[m], s=26, marker="s", color=COLORES_CLASE[c], edgecolors="k", linewidths=0.9)
    for c in (0, 1):
        m = original & (y_parcial == c)
        ax.scatter(x0[m], x1[m], s=70, marker="o", color=COLORES_CLASE[c], edgecolors="k", linewidths=1.4)
    ax.set_xlim(gx.min(), gx.max())
    ax.set_ylim(gy.min(), gy.max())
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    if titulo:
        ax.set_title(f"Iteración {k}: {h['n_etiquetadas']} etiquetadas", fontsize=8)
    return ax


# ---------------------------------------------------------------------------
# Figuras de los experimentos
# ---------------------------------------------------------------------------
def _barras_error(ax, x, df, col, clave):
    g = df.groupby(x)[col].agg(["mean", "std"])
    ax.errorbar(g.index * 100 if x == "fraccion" else g.index, g["mean"], yerr=g["std"], capsize=2,
                lw=1.2, ms=4, **ESTILO[clave])


def fig_porcentaje_etiquetas(df):
    datasets = [d for d in ("breast_cancer", "moons", "circles", "digits") if d in set(df.dataset)]
    fig, axes = plt.subplots(1, len(datasets), figsize=(7.0, 2.2), sharey=False)
    for ax, ds in zip(np.atleast_1d(axes), datasets):
        sub = df[df.dataset == ds]
        for clave in ("sup_etiq", "auto", "sup_total"):
            g = sub.groupby("fraccion")[f"acc_{clave}"].agg(["mean", "std"])
            ax.errorbar(g.index * 100, g["mean"], yerr=g["std"], capsize=2, lw=1.2, ms=4, **ESTILO[clave])
        ax.set_title(NOMBRE_DATASET[ds])
        ax.set_xlabel("Etiquetas (%)")
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 10, 20])
        ax.set_xticklabels(["1", "5", "10", "20"])
    np.atleast_1d(axes)[0].set_ylabel("Exactitud de prueba")
    manejadores, etiquetas = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(manejadores, etiquetas, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    return fig


def fig_umbral(df):
    fig, axes = plt.subplots(2, 2, figsize=(4.6, 4.2), sharex=True)
    for j, ds in enumerate(("breast_cancer", "moons")):
        sub = df[df.dataset == ds]
        ax = axes[0, j]
        for clave in ("sup_etiq", "auto"):
            g = sub.groupby("umbral")[f"acc_{clave}"].agg(["mean", "std"])
            ax.errorbar(g.index, g["mean"], yerr=g["std"], capsize=2, lw=1.1, ms=3.5, **ESTILO[clave])
        ax.set_title(NOMBRE_DATASET[ds])
        ax2 = axes[1, j]
        g = sub.groupby("umbral")[["prec_pseudo", "n_pseudo"]].agg(["mean", "std"])
        n_pool = sub["n_entrenamiento"].iloc[0] - sub["n_etiquetadas"].iloc[0]
        ax2.errorbar(g.index, g[("prec_pseudo", "mean")], yerr=g[("prec_pseudo", "std")], capsize=2,
                     color=VERDE, marker="o", ms=3.5, lw=1.1, label="Precisión pseudoetiq.")
        ax2.errorbar(g.index, g[("n_pseudo", "mean")] / n_pool, yerr=g[("n_pseudo", "std")] / n_pool,
                     capsize=2, color=NARANJA, marker="s", ls="--", ms=3.5, lw=1.1, label="Fracción pseudoetiq.")
        ax2.set_xlabel("Umbral")
    axes[0, 0].set_ylabel("Exactitud de prueba")
    axes[1, 0].set_ylabel("Proporción")
    for fila, ubicacion in ((0, "upper right"), (1, "lower left")):
        mh, et = axes[fila, 0].get_legend_handles_labels()
        axes[fila, 1].legend(mh, et, loc=ubicacion, fontsize=5.5, framealpha=0.9)
    axes[0, 1].set_ylim(top=axes[0, 1].get_ylim()[1] + 0.025)
    fig.tight_layout()
    return fig


def _rellenar_series(df):
    """Completa cada serie por semilla con su último valor hasta la iteración máxima."""
    piezas = []
    maximo = df.iteracion.max()
    for _, g in df.groupby(["dataset", "ruido_etiquetas", "semilla"]):
        g = g.sort_values("iteracion").set_index("iteracion").reindex(range(maximo + 1)).ffill()
        g["dataset"], g["ruido_etiquetas"], g["semilla"] = g["dataset"].iloc[0], g["ruido_etiquetas"].iloc[0], g["semilla"].iloc[0]
        piezas.append(g.reset_index())
    return pd.concat(piezas, ignore_index=True)


def fig_propagacion(df):
    df = _rellenar_series(df)
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 3.6), sharex=True)
    estilos = {0.0: (AZUL, "o", "-"), 0.1: (NARANJA, "s", "--"), 0.2: (ROJO, "^", ":")}
    for j, ds in enumerate(("breast_cancer", "moons")):
        for r, (c, m, ls) in estilos.items():
            sub = df[(df.dataset == ds) & (np.isclose(df.ruido_etiquetas, r))]
            g = sub.groupby("iteracion")[["acc_prueba", "prec_pseudo"]].mean()
            axes[0, j].plot(g.index, g["acc_prueba"], color=c, marker=m, ls=ls, ms=3, lw=1.1,
                            label=f"{int(r * 100)} % de etiquetas erróneas")
            axes[1, j].plot(g.index[1:], g["prec_pseudo"].iloc[1:], color=c, marker=m, ls=ls, ms=3, lw=1.1)
        axes[0, j].set_title(NOMBRE_DATASET[ds])
        axes[1, j].set_xlabel("Iteración de autoentrenamiento")
    axes[0, 0].set_ylabel("Exactitud de prueba")
    axes[1, 0].set_ylabel("Precisión pseudoetiq.")
    axes[0, 0].legend(loc="lower right", fontsize=6)
    fig.tight_layout()
    return fig


def fig_forma(df):
    orden = ["Separables (blobs, d=5.0)", "Solapados (blobs, d=2.0)", "No lineal (moons)", "No lineal (circles)"]
    corto = ["Separables\n(blobs d=5)", "Solapados\n(blobs d=2)", "No lineal\n(moons)", "No lineal\n(circles)"]
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ancho = 0.26
    for i, clave in enumerate(("sup_etiq", "auto", "sup_total")):
        g = df.groupby("etiqueta_forma")[f"acc_{clave}"].agg(["mean", "std"]).loc[orden]
        ax.bar(np.arange(4) + (i - 1) * ancho, g["mean"], ancho, yerr=g["std"], capsize=2,
               color=ESTILO[clave]["color"], label=ESTILO[clave]["label"],
               hatch=["//", "", ".."][i], edgecolor="white", linewidth=0.5)
    ax.axhline(0.5, color="k", lw=0.6, ls=":")
    ax.set_xticks(range(4))
    ax.set_xticklabels(corto, fontsize=6.5)
    ax.set_ylabel("Exactitud de prueba")
    ax.set_ylim(0.3, 1.05)
    ax.legend(loc="upper center", ncol=3, fontsize=5.5, bbox_to_anchor=(0.5, 1.14), frameon=False,
              handlelength=1.5, columnspacing=1.0)
    fig.tight_layout()
    return fig


def fig_activo(df):
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.2), sharey=False)
    for ax, ds in zip(axes, ("breast_cancer", "moons")):
        for metodo, color, mk, ls, lab in (("aleatorio", GRIS, "s", "--", "Aleatorio"),
                                           ("incertidumbre", AZUL, "o", "-", "Incertidumbre")):
            g = df[(df.dataset == ds) & (df.metodo == metodo)].groupby("n_etiquetas").exactitud.agg(["mean", "std"])
            ax.plot(g.index, g["mean"], color=color, marker=mk, ls=ls, ms=3, lw=1.1, label=lab)
            ax.fill_between(g.index, g["mean"] - g["std"], g["mean"] + g["std"], color=color, alpha=0.12)
        ax.set_title(NOMBRE_DATASET[ds])
        ax.set_xlabel("Etiquetas solicitadas")
    axes[0].set_ylabel("Exactitud de prueba")
    axes[0].legend(loc="lower right", fontsize=6)
    fig.tight_layout()
    return fig


def fig_sigmoide_y_perdida(historial_perdida):
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.9))
    z = np.linspace(-8, 8, 200)
    axes[0].plot(z, sigmoide(z), color=AZUL, lw=1.5)
    axes[0].axhline(0.5, color=GRIS, lw=0.7, ls=":")
    axes[0].axvline(0, color=GRIS, lw=0.7, ls=":")
    axes[0].set_xlabel("$z$")
    axes[0].set_ylabel("$\\sigma(z)$")
    axes[0].set_title("Función sigmoide")
    axes[1].plot(np.arange(len(historial_perdida)), historial_perdida, color=NARANJA, lw=1.5)
    axes[1].set_xlabel("Iteración")
    axes[1].set_ylabel("Entropía cruzada")
    axes[1].set_title("Descenso por gradiente")
    fig.tight_layout()
    return fig


def fig_progreso_autoentrenamiento(X, y_parcial, auto, iteraciones):
    fig, axes = plt.subplots(1, len(iteraciones), figsize=(7.0, 1.9))
    for ax, k in zip(axes, iteraciones):
        dibujar_iteracion(ax, X, y_parcial, auto, k)
    fig.tight_layout()
    return fig


def fig_ejemplo_a_mano(x_etiq, y_etiq, x_pseudo, y_pseudo, x_sin, w, b, w2, b2):
    """Ejemplo de seis puntos: curva sigmoide del primer y del segundo ajuste."""
    fig, ax = plt.subplots(figsize=(3.4, 2.0))
    xs = np.linspace(-3, 3.2, 200)
    ax.plot(xs, sigmoide(w * xs + b), color=GRIS, ls="--", lw=1.3, label="Ajuste 1 (2 puntos)")
    ax.plot(xs, sigmoide(w2 * xs + b2), color=AZUL, lw=1.5, label="Ajuste 2 (4 puntos)")
    ax.axhline(0.8, color=ROJO, lw=0.7, ls=":")
    ax.axhline(0.2, color=ROJO, lw=0.7, ls=":")
    ax.text(3.15, 0.81, "0.80", color=ROJO, fontsize=6, ha="right", va="bottom")
    ax.text(3.15, 0.19, "0.20", color=ROJO, fontsize=6, ha="right", va="top")
    ax.scatter(x_etiq, y_etiq, s=60, c=[COLORES_CLASE[int(c)] for c in y_etiq], edgecolors="k", zorder=3, label="Etiquetados")
    ax.scatter(x_pseudo, y_pseudo, s=40, marker="s", c=[COLORES_CLASE[int(c)] for c in y_pseudo],
               edgecolors="k", zorder=3, label="Pseudoetiquetados")
    ax.scatter(x_sin, np.full(len(x_sin), 0.5), s=30, facecolors="none", edgecolors=GRIS, zorder=3, label="Sin etiqueta")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$P(y=1\\mid x)$")
    ax.legend(loc="lower right", fontsize=5.5)
    fig.tight_layout()
    return fig


def dibujar_por_iteracion(ax, X, y_parcial, auto, k, resolucion=200, cmap="viridis"):
    """Dibuja el estado tras la iteración ``k`` coloreando cada pseudoetiqueta por la
    iteración en que se asignó (el color indica CUÁNDO; la forma indica la clase).

    * Círculo grande con borde negro: etiqueta original (iteración 0).
    * Triángulo / cuadrado de color: pseudoetiqueta de clase 0 / clase 1.
    * Círculo hueco gris: sin etiqueta.
    Devuelve el objeto ``scatter`` para poder agregar una barra de color.
    """
    x0, x1 = X[:, 0], X[:, 1]
    original = y_parcial != SIN_ETIQUETA
    pseudo = (auto.labeled_iter_ > 0) & (auto.labeled_iter_ <= k)
    pendiente = ~(original | pseudo)
    maximo = max(auto.n_iter_, 1)
    h = auto.historial_[k]
    mx, my = 0.1 * np.ptp(x0), 0.1 * np.ptp(x1)
    gx, gy = np.meshgrid(np.linspace(x0.min() - mx, x0.max() + mx, resolucion),
                         np.linspace(x1.min() - my, x1.max() + my, resolucion))
    p1 = probabilidad_clase1(h, np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
    ax.contour(gx, gy, p1, levels=[0.5], colors="k", linewidths=1.2)
    ax.scatter(x0[pendiente], x1[pendiente], s=14, facecolors="none", edgecolors=GRIS, linewidths=0.7)
    mapa = None
    for c, marca in ((0, "^"), (1, "s")):
        m = pseudo & (auto.transduction_ == c)
        if m.any():
            mapa = ax.scatter(x0[m], x1[m], s=22, marker=marca, c=auto.labeled_iter_[m], cmap=cmap,
                              vmin=1, vmax=maximo, linewidths=0)
    for c, marca in ((0, "^"), (1, "s")):
        m = original & (y_parcial == c)
        ax.scatter(x0[m], x1[m], s=70, marker="o", color=COLORES_CLASE[c], edgecolors="k", linewidths=1.4)
    ax.set_xlim(gx.min(), gx.max())
    ax.set_ylim(gy.min(), gy.max())
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    return mapa


# ---------------------------------------------------------------------------
# Figuras de e5 a e9 (las tablas correspondientes están en el informe)
# ---------------------------------------------------------------------------
def _lineas(ax, df, x, prefijo="acc", escala_x=None):
    for clave in ("sup_etiq", "auto", "sup_total"):
        g = df.groupby(x)[f"{prefijo}_{clave}"].agg(["mean", "std"])
        ax.errorbar(g.index, g["mean"], yerr=g["std"], capsize=2, lw=1.2, ms=4, **ESTILO[clave])
    if escala_x:
        ax.set_xscale(escala_x)


def fig_ruido_tamano(df_e5, df_e6):
    """e5 (ruido en las características, Moons) y e6 (tamaño del conjunto, Moons y Blobs)."""
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.2))
    _lineas(axes[0], df_e5[df_e5.dataset == "moons"], "ruido")
    axes[0].set_title("e5. Moons")
    axes[0].set_xlabel("Ruido en las características")
    axes[0].set_xticks([0.05, 0.2, 0.4])
    axes[0].set_ylabel("Exactitud de prueba")
    for ax, ds in zip(axes[1:], ("moons", "blobs")):
        _lineas(ax, df_e6[df_e6.dataset == ds], "n_muestras", escala_x="log")
        ax.set_title(f"e6. {NOMBRE_DATASET[ds]}")
        ax.set_xlabel("Muestras (10 etiquetas fijas)")
        ax.set_xticks([150, 300, 600, 1200])
        ax.set_xticklabels(["150", "300", "600", "1200"])
        ax.minorticks_off()
    manejadores, etiquetas = axes[0].get_legend_handles_labels()
    fig.legend(manejadores, etiquetas, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    return fig


def fig_desbalance_regularizacion(df_e7, df_e9):
    """e7 (exactitud balanceada según la clase minoritaria) y e9 (regularización L2)."""
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.2))
    for ax, ds in zip(axes[:2], ("moons", "blobs")):
        _lineas(ax, df_e7[df_e7.dataset == ds], "desbalance", prefijo="bal")
        ax.set_title(f"e7. {NOMBRE_DATASET[ds]}")
        ax.set_xlabel("Clase minoritaria")
        ax.set_xticks([0.1, 0.3, 0.5])
    axes[0].set_ylabel("Exactitud balanceada")
    for ax, ds in zip(axes[2:], ("breast_cancer", "moons")):
        sub = df_e9[df_e9.dataset == ds].copy()
        sub["l2_pos"] = sub.l2.map({0.0: 0, 0.01: 1, 0.1: 2, 1.0: 3})
        _lineas(ax, sub, "l2_pos")
        ax.set_title(f"e9. {NOMBRE_DATASET[ds]}")
        ax.set_xlabel(r"Coeficiente $\lambda$ de L2")
        ax.set_xticks([0, 1, 2, 3])
        ax.set_xticklabels(["0", "0.01", "0.1", "1"])
    axes[2].set_ylabel("Exactitud de prueba")
    manejadores, etiquetas = axes[0].get_legend_handles_labels()
    fig.legend(manejadores, etiquetas, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    return fig


def generar_figuras_complementarias(carpeta="resultados"):
    """Crea las figuras de e5 a e9 en ``<carpeta>/figuras`` (PDF y PNG)."""
    leer = lambda n: pd.read_csv(os.path.join(carpeta, f"{n}.csv"))
    destino = os.path.join(carpeta, "figuras")
    guardar(fig_ruido_tamano(leer("e5_ruido_caracteristicas"), leer("e6_tamano")),
            os.path.join(destino, "fig_ruido_tamano"))
    guardar(fig_desbalance_regularizacion(leer("e7_desbalance"), leer("e9_regularizacion")),
            os.path.join(destino, "fig_desbalance_regularizacion"))


if __name__ == "__main__":
    import sys
    generar_figuras_complementarias(sys.argv[1] if len(sys.argv) > 1 else "resultados")

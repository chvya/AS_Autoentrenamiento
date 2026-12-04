"""Simulador interactivo del autoentrenamiento (Streamlit).

Ejecución (desde la raíz del repositorio):

    streamlit run simulador/app.py

Muestra, para un conjunto de datos de dos características, cómo el modelo asigna
pseudoetiquetas iteración por iteración. Los puntos sin etiqueta se pintan por la
iteración en que reciben su pseudoetiqueta.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt  # noqa: E402
import streamlit as st  # noqa: E402

from src.simulacion import DATASETS_SIMULADOR, simular  # noqa: E402
from src.visualizacion import dibujar_iteracion, dibujar_por_iteracion  # noqa: E402

TERMINACION = {
    "no_change": "ninguna muestra superó el umbral",
    "all_labeled": "todas las muestras quedaron etiquetadas",
    "max_iter": "se alcanzó el máximo de iteraciones",
}
NOMBRES = {"moons": "Lunas (moons)", "circles": "Círculos (circles)", "blobs": "Nubes (blobs)"}


@st.cache_data(show_spinner=False)
def _simular(**parametros):
    return simular(**parametros)


def main():
    st.set_page_config(page_title="Autoentrenamiento", layout="wide")
    st.title("Aprendizaje semisupervisado: autoentrenamiento")
    st.caption("Regresión logística propia + pseudoetiquetas con umbral de confianza. "
               "Grupo 5 · Base de Conocimiento · ESPOCH")

    with st.sidebar:
        st.header("Parámetros")
        dataset = st.selectbox("Conjunto de datos", DATASETS_SIMULADOR, format_func=NOMBRES.get)
        fraccion = st.slider("Porcentaje de etiquetas (%)", 1, 30, 5, 1) / 100
        criterio = st.radio("Criterio de selección", ["threshold", "k_best"],
                            format_func=lambda c: "Umbral de confianza" if c == "threshold" else "k mejores por iteración")
        umbral = st.slider("Umbral de confianza", 0.50, 0.99, 0.90, 0.01, disabled=criterio != "threshold")
        k_best = st.slider("k (muestras por iteración)", 1, 50, 10, disabled=criterio != "k_best")
        max_iter = st.slider("Máximo de iteraciones", 1, 30, 10)
        semilla = st.number_input("Semilla", 0, 9999, 0, 1)
        with st.expander("Datos y ruido"):
            n_muestras = st.select_slider("Muestras", [150, 300, 600, 1200], value=600)
            ruido = st.slider("Ruido de las características", 0.0, 0.5, 0.2, 0.05)
            ruido_etiquetas = st.slider("Etiquetas iniciales erróneas (%)", 0, 30, 0, 5) / 100

    res = _simular(dataset=dataset, fraccion=fraccion, umbral=umbral, semilla=int(semilla), ruido=ruido,
                   n_muestras=n_muestras, criterio=criterio, k_best=k_best, max_iter=max_iter,
                   ruido_etiquetas=ruido_etiquetas)
    auto, r = res["auto"], res["resumen"]

    # Navegación entre iteraciones (el valor se conserva al cambiar de parámetros si es posible)
    if "iteracion" not in st.session_state:
        st.session_state.iteracion = 0
    st.session_state.iteracion = min(st.session_state.iteracion, auto.n_iter_)
    c1, c2, c3 = st.columns([1, 1, 6])
    if c1.button("◀ Anterior", disabled=st.session_state.iteracion == 0):
        st.session_state.iteracion -= 1
        st.rerun()
    if c2.button("Siguiente ▶", disabled=st.session_state.iteracion >= auto.n_iter_):
        st.session_state.iteracion += 1
        st.rerun()
    if auto.n_iter_ > 0:
        k = c3.slider("Iteración mostrada", 0, auto.n_iter_, key="iteracion")
    else:
        k = 0
        c3.info("No hubo iteraciones: ninguna muestra superó el umbral con el primer modelo.")

    izq, der = st.columns(2)
    with izq:
        st.subheader("Clases y pseudoetiquetas")
        fig, ax = plt.subplots(figsize=(4.6, 4.2))
        dibujar_iteracion(ax, res["X"], res["y_parcial"], auto, k)
        st.pyplot(fig, clear_figure=True)
        st.caption("Círculos con borde negro: etiquetas originales. Cuadrados: pseudoetiquetas "
                   "(borde negro = asignadas en esta iteración). Círculos huecos: sin etiqueta. "
                   "Línea negra: frontera de decisión (probabilidad 0.5).")
    with der:
        st.subheader("Color = iteración en que se etiquetó")
        fig, ax = plt.subplots(figsize=(4.6, 4.2))
        mapa = dibujar_por_iteracion(ax, res["X"], res["y_parcial"], auto, k)
        if mapa is not None:
            cb = fig.colorbar(mapa, ax=ax, fraction=0.046, pad=0.02)
            cb.set_label("Iteración")
            cb.set_ticks(range(1, max(auto.n_iter_, 1) + 1))
        st.pyplot(fig, clear_figure=True)
        st.caption("Triángulos: pseudoetiqueta de clase 0. Cuadrados: clase 1.")

    st.subheader("Resultados")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Exactitud solo etiquetadas", f"{r['exactitud_solo_etiquetadas']:.3f}")
    m2.metric("Exactitud autoentrenamiento", f"{r['exactitud_autoentrenamiento']:.3f}",
              f"{r['exactitud_autoentrenamiento'] - r['exactitud_solo_etiquetadas']:+.3f}")
    m3.metric("Exactitud todas las etiquetas", f"{r['exactitud_todas_las_etiquetas']:.3f}")
    prec = r["precision_pseudoetiquetas"]
    m4.metric("Precisión de las pseudoetiquetas", "—" if prec != prec else f"{prec:.3f}")
    st.write(f"Se usaron **{r['n_etiquetadas']}** etiquetas originales y se asignaron **{r['n_pseudoetiquetas']}** "
             f"pseudoetiquetas en **{r['iteraciones']}** iteraciones. Parada: {TERMINACION[r['terminacion']]}.")

    cg, ct = st.columns([2, 3])
    with cg:
        fig, ax = plt.subplots(figsize=(4.4, 2.6))
        t = res["tabla"]
        ax.plot(t["iteración"], t["exactitud de prueba"], marker="o", color="#0072B2", label="Exactitud de prueba")
        ax.axvline(k, color="#7f7f7f", ls=":", lw=1)
        ax.set_xlabel("Iteración")
        ax.set_ylabel("Exactitud")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
        st.pyplot(fig, clear_figure=True)
    with ct:
        st.dataframe(res["tabla"], hide_index=True, width="stretch", column_config={
            "precisión de las nuevas": st.column_config.NumberColumn(format="%.3f"),
            "exactitud de prueba": st.column_config.NumberColumn(format="%.3f"),
        })

main()

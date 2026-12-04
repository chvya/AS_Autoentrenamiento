"""Pruebas del simulador: la lógica (sin Streamlit) y la aplicación completa (AppTest)."""
import os

import numpy as np
import pytest

from src.simulacion import simular

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_simular_devuelve_tabla_coherente():
    r = simular(dataset="moons", fraccion=0.05, umbral=0.9, semilla=0)
    t = r["tabla"]
    assert list(t["iteración"]) == list(range(r["auto"].n_iter_ + 1))
    assert t["etiquetadas"].is_monotonic_increasing
    assert t["etiquetadas"].iloc[-1] == r["resumen"]["n_etiquetadas"] + r["resumen"]["n_pseudoetiquetas"]
    # la exactitud de la última iteración coincide con la del modelo final
    assert t["exactitud de prueba"].iloc[-1] == pytest.approx(r["resumen"]["exactitud_autoentrenamiento"])


def test_simular_es_reproducible():
    a = simular(dataset="blobs", fraccion=0.1, semilla=3)
    b = simular(dataset="blobs", fraccion=0.1, semilla=3)
    assert np.array_equal(a["auto"].transduction_, b["auto"].transduction_)


def test_conjunto_no_admitido():
    with pytest.raises(ValueError):
        simular(dataset="digits")


def test_app_se_ejecuta_sin_errores():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(os.path.join(RAIZ, "simulador", "app.py"), default_timeout=60).run()
    assert not at.exception
    # cambiar el porcentaje de etiquetas y el umbral vuelve a ejecutar sin errores
    at.slider[0].set_value(10).run()
    assert not at.exception
    at.slider[1].set_value(0.8).run()
    assert not at.exception
    assert len(at.metric) == 4

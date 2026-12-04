"""Reproducción del ejemplo resuelto a mano del informe (sección de fundamento teórico).

Seis puntos con una característica: dos etiquetados y cuatro sin etiqueta.

    etiquetados:   x = -2 (clase 0),  x = 1 (clase 1)
    sin etiqueta:  x = -1.5, -0.5, 0.5, 2.0
    descenso por gradiente: tasa 1.0, exactamente 3 pasos, pesos iniciales en 0
    umbral de confianza: 0.80

Los valores esperados se calcularon de forma independiente con la biblioteca
estándar (``math``) y se redondearon a cuatro decimales, como en el informe.
"""
import numpy as np
import pytest

from src.modelo_propio import AutoEntrenamientoPropio, RegresionLogisticaPropia

X = np.array([[-2.0], [1.0], [-1.5], [-0.5], [0.5], [2.0]])
Y_PARCIAL = np.array([0, 1, -1, -1, -1, -1])
TOL = 5e-5   # coincidencia a 4 decimales


def base():
    return RegresionLogisticaPropia(learning_rate=1.0, max_iter=3, tol=0.0)


def test_primer_entrenamiento_paso_a_paso():
    esperado = [  # (gradiente_w, gradiente_b, w, b, perdida)
        (-0.75, 0.0, 0.75, 0.0, 0.2941),
        (-0.3428, -0.0692, 1.0928, 0.0692, 0.1930),
        (-0.2267, -0.0654, 1.3195, 0.1346, 0.1443),
    ]
    m = base().fit(X[:2], Y_PARCIAL[:2])
    assert m.n_iter_ == 3
    for t, (gw, gb, w, b, perdida) in enumerate(esperado, start=1):
        assert m.historial_[t]["perdida"] == pytest.approx(perdida, abs=TOL)
    assert m.coef_[0, 0] == pytest.approx(1.3195, abs=TOL)
    assert m.intercept_[0] == pytest.approx(0.1346, abs=TOL)


def test_probabilidades_de_las_muestras_sin_etiqueta_iteracion_1():
    m = base().fit(X[:2], Y_PARCIAL[:2])
    p1 = m.predict_proba(X[2:])[:, 1]
    assert p1 == pytest.approx([0.1365, 0.3716, 0.6888, 0.9412], abs=TOL)


def test_autoentrenamiento_completo():
    auto = AutoEntrenamientoPropio(base_estimator=base(), threshold=0.80, max_iter=10)
    auto.fit(X, Y_PARCIAL)
    # Iteración 1: se pseudoetiquetan x = -1.5 (clase 0, confianza 0.8635) y x = 2.0 (clase 1, 0.9412)
    h1 = auto.historial_[1]
    assert list(h1["indices_nuevos"]) == [2, 5]
    assert h1["confianza_nuevos"] == pytest.approx([0.8635, 0.9412], abs=TOL)
    assert list(auto.transduction_) == [0, 1, 0, -1, -1, 1]
    assert list(auto.labeled_iter_) == [0, 0, 1, -1, -1, 1]
    # Reentrenamiento con cuatro puntos
    assert h1["coef"][0, 0] == pytest.approx(1.3505, abs=TOL)
    assert h1["intercepto"][0] == pytest.approx(0.0397, abs=TOL)
    # Iteración 2: las confianzas restantes (0.6537 y 0.6715) no alcanzan 0.80 -> parada
    p = auto.predict_proba(X[[3, 4]])
    assert p.max(axis=1) == pytest.approx([0.6537, 0.6715], abs=TOL)
    assert auto.termination_condition_ == "no_change"
    assert auto.n_iter_ == 1

"""Pruebas de las propiedades básicas de AutoEntrenamientoPropio (C4)."""
import numpy as np
import pytest

from src.datos import preparar_particion
from src.modelo_propio import AutoEntrenamientoPropio, RegresionLogisticaPropia


@pytest.fixture(scope="module")
def datos():
    return preparar_particion("moons", 0.05, semilla=3, ruido=0.2)


def test_las_etiquetas_originales_no_se_modifican(datos):
    yp = datos["y_parcial"]
    m = AutoEntrenamientoPropio(threshold=0.8).fit(datos["X_ent"], yp)
    conocidas = yp != -1
    assert np.array_equal(m.transduction_[conocidas], yp[conocidas])
    assert np.all(m.labeled_iter_[conocidas] == 0)


def test_registro_de_la_iteracion_de_etiquetado(datos):
    yp = datos["y_parcial"]
    m = AutoEntrenamientoPropio(threshold=0.8, max_iter=10).fit(datos["X_ent"], yp)
    sin_etiqueta_final = m.transduction_ == -1
    assert np.array_equal(sin_etiqueta_final, m.labeled_iter_ == -1)
    assert m.labeled_iter_.max() <= m.n_iter_
    for h in m.historial_[1:]:
        assert np.all(m.labeled_iter_[h["indices_nuevos"]] == h["iteracion"])


def test_la_confianza_de_las_pseudoetiquetas_respeta_el_umbral(datos):
    m = AutoEntrenamientoPropio(threshold=0.9).fit(datos["X_ent"], datos["y_parcial"])
    for h in m.historial_[1:]:
        assert np.all(h["confianza_nuevos"] >= 0.9)


def test_el_numero_de_etiquetadas_no_disminuye(datos):
    m = AutoEntrenamientoPropio(threshold=0.7).fit(datos["X_ent"], datos["y_parcial"])
    n = [h["n_etiquetadas"] for h in m.historial_]
    assert all(b >= a for a, b in zip(n, n[1:]))
    assert all(h["n_etiquetadas"] + h["n_sin_etiqueta"] == len(datos["y_parcial"]) for h in m.historial_)


def test_umbral_muy_alto_equivale_al_modelo_supervisado(datos):
    X, yp = datos["X_ent"], datos["y_parcial"]
    auto = AutoEntrenamientoPropio(threshold=0.999999).fit(X, yp)
    base = RegresionLogisticaPropia().fit(X[yp != -1], yp[yp != -1])
    assert auto.termination_condition_ == "no_change" and auto.n_iter_ == 0
    assert np.allclose(auto.estimator_.coef_, base.coef_)
    assert np.allclose(auto.estimator_.intercept_, base.intercept_)


def test_umbral_cero_etiqueta_todo_en_la_primera_iteracion(datos):
    m = AutoEntrenamientoPropio(threshold=0.0, max_iter=5).fit(datos["X_ent"], datos["y_parcial"])
    assert m.n_iter_ == 1 and m.termination_condition_ == "all_labeled"
    assert not np.any(m.labeled_iter_ == -1)


def test_criterio_k_mejores(datos):
    m = AutoEntrenamientoPropio(criterion="k_best", k_best=7, max_iter=3).fit(datos["X_ent"], datos["y_parcial"])
    for h in m.historial_[1:]:
        assert len(h["indices_nuevos"]) == 7
    assert m.termination_condition_ == "max_iter" and m.n_iter_ == 3


def test_max_iter_se_respeta(datos):
    m = AutoEntrenamientoPropio(threshold=0.5, criterion="k_best", k_best=1, max_iter=4)
    m.fit(datos["X_ent"], datos["y_parcial"])
    assert m.n_iter_ == 4 and len(m.historial_) == 5


def test_sin_muestras_sin_etiqueta_no_hay_iteraciones(datos):
    y = datos["y_ent"]
    m = AutoEntrenamientoPropio().fit(datos["X_ent"], y)
    assert m.n_iter_ == 0 and m.termination_condition_ == "all_labeled"


def test_probabilidades_y_parametros(datos):
    m = AutoEntrenamientoPropio().fit(datos["X_ent"], datos["y_parcial"])
    P = m.predict_proba(datos["X_prueba"])
    assert np.allclose(P.sum(axis=1), 1.0)
    assert m.predict(datos["X_prueba"]).shape == datos["y_prueba"].shape
    assert m.n_parametros_ == 2 + 1          # dos características más el sesgo


def test_el_clasificador_base_es_la_regresion_logistica_propia(datos):
    m = AutoEntrenamientoPropio().fit(datos["X_ent"], datos["y_parcial"])
    assert isinstance(m.estimator_, RegresionLogisticaPropia)


def test_reproducible_con_la_misma_semilla(datos):
    kw = dict(threshold=0.8, random_state=5)
    a = AutoEntrenamientoPropio(**kw).fit(datos["X_ent"], datos["y_parcial"])
    b = AutoEntrenamientoPropio(**kw).fit(datos["X_ent"], datos["y_parcial"])
    assert np.array_equal(a.labeled_iter_, b.labeled_iter_)
    assert np.allclose(a.estimator_.coef_, b.estimator_.coef_)


def test_errores_de_validacion(datos):
    X = datos["X_ent"]
    with pytest.raises(ValueError):
        AutoEntrenamientoPropio().fit(X, np.full(len(X), -1))
    with pytest.raises(ValueError):
        AutoEntrenamientoPropio(threshold=1.0).fit(X, datos["y_parcial"])
    with pytest.raises(ValueError):
        AutoEntrenamientoPropio(criterion="otro").fit(X, datos["y_parcial"])
    with pytest.raises(RuntimeError):
        AutoEntrenamientoPropio().predict(X)

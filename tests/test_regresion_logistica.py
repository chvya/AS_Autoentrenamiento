"""Pruebas de las propiedades básicas de RegresionLogisticaPropia (C4)."""
import numpy as np
import pytest

from src.datos import cargar_dataset
from src.modelo_propio import EstandarizadorPropio, RegresionLogisticaPropia, sigmoide


@pytest.fixture(scope="module")
def cancer():
    X, y = cargar_dataset("breast_cancer")
    return EstandarizadorPropio().fit_transform(X), y


@pytest.fixture(scope="module")
def digitos():
    X, y = cargar_dataset("digits")
    return EstandarizadorPropio().fit_transform(X), y


# --- sigmoide -------------------------------------------------------------
def test_sigmoide_valores_conocidos():
    assert sigmoide(0.0) == pytest.approx(0.5)
    assert sigmoide(np.log(3.0)) == pytest.approx(0.75)


def test_sigmoide_simetria_y_rango():
    z = np.linspace(-30, 30, 121)
    s = sigmoide(z)
    assert np.all((s > 0) & (s < 1))
    assert np.allclose(s + sigmoide(-z), 1.0)


def test_sigmoide_estable_con_valores_extremos():
    s = sigmoide(np.array([-1000.0, 1000.0]))
    assert np.all(np.isfinite(s))
    assert s[0] == pytest.approx(0.0) and s[1] == pytest.approx(1.0)


# --- probabilidades y dimensiones -------------------------------------------
def test_probabilidades_suman_uno_binario(cancer):
    X, y = cancer
    P = RegresionLogisticaPropia(learning_rate=0.5, max_iter=200).fit(X, y).predict_proba(X)
    assert P.shape == (X.shape[0], 2)
    assert np.allclose(P.sum(axis=1), 1.0)
    assert np.all((P >= 0) & (P <= 1))


def test_probabilidades_suman_uno_multiclase(digitos):
    X, y = digitos
    P = RegresionLogisticaPropia(learning_rate=0.5, max_iter=100).fit(X, y).predict_proba(X)
    assert P.shape == (X.shape[0], 10)
    assert np.allclose(P.sum(axis=1), 1.0)


def test_dimensiones_de_los_atributos(cancer, digitos):
    Xc, yc = cancer
    m2 = RegresionLogisticaPropia(max_iter=50).fit(Xc, yc)
    assert m2.coef_.shape == (1, 30) and m2.intercept_.shape == (1,)
    Xd, yd = digitos
    m10 = RegresionLogisticaPropia(max_iter=50).fit(Xd, yd)
    assert m10.coef_.shape == (10, 64) and m10.intercept_.shape == (10,)
    assert m10.decision_function(Xd).shape == (Xd.shape[0], 10)
    assert m2.decision_function(Xc).shape == (Xc.shape[0],)
    assert m10.predict(Xd).shape == (Xd.shape[0],)


# --- función objetivo y gradiente --------------------------------------------
def test_la_perdida_no_aumenta_entre_iteraciones(cancer):
    X, y = cancer
    m = RegresionLogisticaPropia(learning_rate=0.1, max_iter=300, tol=0.0, l2=0.01).fit(X, y)
    assert len(m.loss_history_) == m.n_iter_ + 1
    assert np.all(np.diff(m.loss_history_) <= 1e-12)


def test_perdida_inicial_con_pesos_cero_es_log2(cancer):
    X, y = cancer
    m = RegresionLogisticaPropia(max_iter=1).fit(X, y)
    assert m.loss_history_[0] == pytest.approx(np.log(2.0))


@pytest.mark.parametrize("l2", [0.0, 0.05])
def test_gradiente_analitico_coincide_con_el_numerico(l2):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3))
    y = (X[:, 0] - 0.5 * X[:, 1] + rng.normal(scale=0.5, size=40) > 0).astype(int)
    m = RegresionLogisticaPropia(l2=l2)
    m.classes_ = np.array([0, 1])
    Y = m._objetivos(y)
    W, b = rng.normal(size=(3, 1)), np.array([0.3])
    gW, gb = m._gradiente(X, Y, W, b)
    eps = 1e-6
    for i in range(3):
        mas, menos = W.copy(), W.copy()
        mas[i, 0] += eps
        menos[i, 0] -= eps
        numerico = (m._perdida(X, Y, mas, b) - m._perdida(X, Y, menos, b)) / (2 * eps)
        assert gW[i, 0] == pytest.approx(numerico, abs=1e-7)
    numerico_b = (m._perdida(X, Y, W, b + eps) - m._perdida(X, Y, W, b - eps)) / (2 * eps)
    assert gb[0] == pytest.approx(numerico_b, abs=1e-7)


def test_el_gradiente_es_casi_cero_al_converger(cancer):
    X, y = cancer
    m = RegresionLogisticaPropia(learning_rate=0.5, max_iter=5000, tol=1e-12, l2=0.01).fit(X, y)
    assert m.historial_[-1]["norma_gradiente"] < 1e-3


# --- número de parámetros --------------------------------------------------
def test_conteo_de_parametros(cancer, digitos):
    Xc, yc = cancer
    assert RegresionLogisticaPropia(max_iter=5).fit(Xc, yc).n_parametros_ == 30 + 1
    assert RegresionLogisticaPropia(max_iter=5, fit_intercept=False).fit(Xc, yc).n_parametros_ == 30
    Xd, yd = digitos
    assert RegresionLogisticaPropia(max_iter=5).fit(Xd, yd).n_parametros_ == 10 * (64 + 1)


# --- convexidad, reproducibilidad, regularización ------------------------------
def test_distintas_inicializaciones_llegan_a_la_misma_solucion(cancer):
    X, y = cancer
    kw = dict(learning_rate=0.5, max_iter=20000, tol=1e-13, l2=0.05)
    a = RegresionLogisticaPropia(init_std=0.0, **kw).fit(X, y)
    b = RegresionLogisticaPropia(init_std=1.0, random_state=1, **kw).fit(X, y)
    c = RegresionLogisticaPropia(init_std=1.0, random_state=2, **kw).fit(X, y)
    assert np.allclose(a.coef_, b.coef_, atol=1e-3) and np.allclose(a.coef_, c.coef_, atol=1e-3)


def test_misma_semilla_misma_solucion(cancer):
    X, y = cancer
    kw = dict(init_std=0.5, max_iter=50, random_state=7)
    assert np.array_equal(RegresionLogisticaPropia(**kw).fit(X, y).coef_,
                          RegresionLogisticaPropia(**kw).fit(X, y).coef_)


def test_la_penalizacion_l2_reduce_la_norma_de_los_pesos(cancer):
    X, y = cancer
    kw = dict(learning_rate=0.5, max_iter=3000, tol=1e-10)
    sin = RegresionLogisticaPropia(l2=0.0, **kw).fit(X, y)
    con = RegresionLogisticaPropia(l2=0.5, **kw).fit(X, y)
    assert np.linalg.norm(con.coef_) < np.linalg.norm(sin.coef_)


def test_datos_separables_se_clasifican_sin_error():
    X, y = cargar_dataset("blobs", separacion=8.0)
    X = EstandarizadorPropio().fit_transform(X)
    assert RegresionLogisticaPropia(learning_rate=0.5, max_iter=500).fit(X, y).score(X, y) == 1.0


# --- validaciones ------------------------------------------------------------
def test_errores_de_validacion():
    X = np.zeros((4, 2))
    with pytest.raises(ValueError):
        RegresionLogisticaPropia().fit(X, np.zeros(4))           # una sola clase
    with pytest.raises(ValueError):
        RegresionLogisticaPropia().fit(X, np.array([0, 1, 0]))    # longitudes distintas
    with pytest.raises(ValueError):
        RegresionLogisticaPropia().fit(np.full((4, 2), np.nan), np.array([0, 1, 0, 1]))
    with pytest.raises(RuntimeError):
        RegresionLogisticaPropia().predict(X)


def test_get_set_params():
    m = RegresionLogisticaPropia(learning_rate=0.3)
    assert m.get_params()["learning_rate"] == 0.3
    assert m.set_params(max_iter=7).max_iter == 7
    with pytest.raises(ValueError):
        m.set_params(no_existe=1)


# --- validación cruzada contra una referencia externa ---------------------------
def test_coincide_con_la_referencia_de_scikit_learn(cancer):
    """scikit-learn se usa aquí solo como referencia externa, no dentro del modelo."""
    from sklearn.linear_model import LogisticRegression
    X, y = cancer
    l2 = 0.01
    propio = RegresionLogisticaPropia(learning_rate=0.5, max_iter=20000, tol=1e-13, l2=l2).fit(X, y)
    ref = LogisticRegression(C=1.0 / (len(y) * l2), tol=1e-12, max_iter=10000).fit(X, y)
    assert np.allclose(propio.coef_, ref.coef_, atol=2e-3)
    assert np.allclose(propio.intercept_, ref.intercept_, atol=2e-3)
    assert np.array_equal(propio.predict(X), ref.predict(X))

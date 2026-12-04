"""Implementación desde cero del autoentrenamiento y de su clasificador base.

Contenido
---------
* ``sigmoide``: función logística numéricamente estable.
* ``EstandarizadorPropio``: centrado y escalado por columnas.
* ``RegresionLogisticaPropia``: regresión logística (binaria o uno contra el
  resto) entrenada con descenso por gradiente de lote completo.
* ``AutoEntrenamientoPropio``: autoentrenamiento (self-training) con
  pseudoetiquetas, umbral de confianza y criterio de parada.

Reglas de implementación (guía del trabajo, sección 4)
------------------------------------------------------
Solo se usan la biblioteca estándar de Python y NumPy. No se importa
scikit-learn ni ninguna clase o función que ya implemente estos algoritmos.
Las etiquetas desconocidas se marcan con ``-1``, igual que en scikit-learn.
"""
from __future__ import annotations

import inspect

import numpy as np

SIN_ETIQUETA = -1
"""Valor que marca una muestra sin etiqueta."""


# ---------------------------------------------------------------------------
# Utilidades numéricas
# ---------------------------------------------------------------------------
def sigmoide(z):
    """Función sigmoide :math:`\\sigma(z) = 1 / (1 + e^{-z})`.

    Se evalúa por ramas para evitar desbordamiento en ``exp`` con valores de
    ``z`` muy grandes en valor absoluto.
    """
    z = np.asarray(z, dtype=float)
    salida = np.empty_like(z)
    positivos = z >= 0
    salida[positivos] = 1.0 / (1.0 + np.exp(-z[positivos]))
    ez = np.exp(z[~positivos])
    salida[~positivos] = ez / (1.0 + ez)
    return salida


def _validar_X(X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X debe ser una matriz de dos dimensiones (n_muestras, n_caracteristicas).")
    if not np.all(np.isfinite(X)):
        raise ValueError("X contiene valores no finitos (NaN o infinito).")
    return X


def _validar_Xy(X, y):
    X = _validar_X(X)
    y = np.asarray(y)
    if y.ndim != 1 or y.shape[0] != X.shape[0]:
        raise ValueError("y debe ser un vector con una etiqueta por cada fila de X.")
    return X, y


class _ParametrosMixin:
    """Métodos ``get_params`` y ``set_params`` con la convención de scikit-learn."""

    @classmethod
    def _nombres_parametros(cls):
        firma = inspect.signature(cls.__init__)
        return [n for n in firma.parameters if n != "self"]

    def get_params(self, deep=True):
        return {n: getattr(self, n) for n in self._nombres_parametros()}

    def set_params(self, **parametros):
        validos = self._nombres_parametros()
        for nombre, valor in parametros.items():
            if nombre not in validos:
                raise ValueError(f"Parámetro inválido: {nombre!r}. Válidos: {validos}.")
            setattr(self, nombre, valor)
        return self

    def __repr__(self):
        args = ", ".join(f"{k}={v!r}" for k, v in self.get_params().items())
        return f"{type(self).__name__}({args})"


# ---------------------------------------------------------------------------
# Estandarización
# ---------------------------------------------------------------------------
class EstandarizadorPropio(_ParametrosMixin):
    """Resta la media y divide por la desviación estándar de cada columna.

    Atributos aprendidos: ``media_`` y ``escala_``. Una columna constante se
    deja con escala 1 para no dividir por cero.
    """

    def __init__(self):
        pass

    def fit(self, X):
        X = _validar_X(X)
        self.media_ = X.mean(axis=0)
        escala = X.std(axis=0)
        escala[escala < 1e-12] = 1.0
        self.escala_ = escala
        return self

    def transform(self, X):
        X = _validar_X(X)
        return (X - self.media_) / self.escala_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


# ---------------------------------------------------------------------------
# Regresión logística
# ---------------------------------------------------------------------------
class RegresionLogisticaPropia(_ParametrosMixin):
    """Regresión logística entrenada con descenso por gradiente de lote completo.

    Con dos clases se aprende un único vector de pesos. Con más de dos clases
    se entrena un clasificador binario por clase (uno contra el resto) y las
    probabilidades se normalizan para que sumen 1.

    Función minimizada, para cada problema binario con ``n`` muestras::

        J(w, b) = -(1/n) * sum_i [ y_i log p_i + (1 - y_i) log(1 - p_i) ]
                  + (l2 / 2) * ||w||^2          con  p_i = sigmoide(w . x_i + b)

    Parámetros
    ----------
    learning_rate : paso del descenso por gradiente.
    max_iter : número máximo de actualizaciones.
    tol : se detiene cuando la disminución de la pérdida entre dos
        iteraciones consecutivas es menor que ``tol``.
    l2 : coeficiente de la penalización L2 (no se aplica al sesgo).
    fit_intercept : si es ``True`` se aprende un sesgo ``b``.
    init_std : desviación estándar de la inicialización normal de los pesos.
        Con ``0.0`` los pesos parten de cero y el resultado es determinista.
    random_state : semilla del generador usado en la inicialización.

    Atributos aprendidos
    --------------------
    classes_, coef_ (forma ``(K, d)`` con ``K = 1`` si hay dos clases),
    intercept_, n_iter_, converged_, loss_history_ (pérdida inicial más la
    pérdida tras cada actualización) y historial_ (lista de diccionarios por
    iteración, usada por el simulador).
    """

    def __init__(self, learning_rate=0.1, max_iter=1000, tol=1e-6, l2=0.0,
                 fit_intercept=True, init_std=0.0, random_state=None):
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol
        self.l2 = l2
        self.fit_intercept = fit_intercept
        self.init_std = init_std
        self.random_state = random_state

    # -- entrenamiento ------------------------------------------------------
    def _objetivos(self, y):
        """Matriz de objetivos binarios ``(n, K)`` para las clases de ``classes_``."""
        if len(self.classes_) == 2:
            return (y == self.classes_[1]).astype(float)[:, None]
        return (y[:, None] == self.classes_[None, :]).astype(float)

    def _perdida(self, X, Y, W, b):
        P = sigmoide(X @ W + b)
        eps = 1e-12
        bce = -np.mean(Y * np.log(P + eps) + (1.0 - Y) * np.log(1.0 - P + eps), axis=0)
        penal = 0.5 * self.l2 * np.sum(W ** 2, axis=0)
        return float(np.mean(bce + penal))

    def _gradiente(self, X, Y, W, b):
        """Gradiente de ``J`` respecto de ``W`` (forma ``(d, K)``) y de ``b`` (``(K,)``)."""
        error = sigmoide(X @ W + b) - Y                # (n, K): p_i - y_i
        grad_W = X.T @ error / X.shape[0] + self.l2 * W
        grad_b = error.mean(axis=0)
        return grad_W, grad_b

    def fit(self, X, y):
        X, y = _validar_Xy(X, y)
        self.classes_ = np.unique(y)
        if len(self.classes_) < 2:
            raise ValueError("Se necesitan al menos dos clases distintas en y para entrenar.")
        n, d = X.shape
        Y = self._objetivos(y)
        K = Y.shape[1]
        rng = np.random.default_rng(self.random_state)
        W = rng.normal(0.0, self.init_std, size=(d, K)) if self.init_std > 0 else np.zeros((d, K))
        b = np.zeros(K)

        perdida = self._perdida(X, Y, W, b)
        self.loss_history_ = [perdida]
        self.historial_ = [{"iteracion": 0, "perdida": perdida, "norma_gradiente": np.nan}]
        self.converged_ = False
        t = 0
        for t in range(1, self.max_iter + 1):
            grad_W, grad_b = self._gradiente(X, Y, W, b)
            W = W - self.learning_rate * grad_W
            if self.fit_intercept:
                b = b - self.learning_rate * grad_b
            nuevo = self._perdida(X, Y, W, b)
            self.loss_history_.append(nuevo)
            self.historial_.append({
                "iteracion": t, "perdida": nuevo,
                "norma_gradiente": float(np.sqrt(np.sum(grad_W ** 2) + np.sum(grad_b ** 2))),
            })
            if abs(perdida - nuevo) < self.tol:
                self.converged_ = True
                perdida = nuevo
                break
            perdida = nuevo
        self.n_iter_ = t
        self.coef_ = W.T.copy()
        self.intercept_ = b.copy()
        return self

    # -- predicción ---------------------------------------------------------
    def _comprobar_entrenado(self):
        if not hasattr(self, "coef_"):
            raise RuntimeError("El modelo no está entrenado: llame primero a fit(X, y).")

    def decision_function(self, X):
        """Puntajes lineales ``z = X w + b`` con forma ``(n,)`` o ``(n, K)``."""
        self._comprobar_entrenado()
        X = _validar_X(X)
        Z = X @ self.coef_.T + self.intercept_
        return Z[:, 0] if Z.shape[1] == 1 else Z

    def predict_proba(self, X):
        """Probabilidades por clase con forma ``(n, n_clases)``; cada fila suma 1."""
        self._comprobar_entrenado()
        X = _validar_X(X)
        P = sigmoide(X @ self.coef_.T + self.intercept_)
        if P.shape[1] == 1:
            return np.column_stack([1.0 - P[:, 0], P[:, 0]])
        return P / P.sum(axis=1, keepdims=True)

    def predict(self, X):
        self._comprobar_entrenado()
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def score(self, X, y):
        """Exactitud: proporción de predicciones correctas."""
        return float(np.mean(self.predict(X) == np.asarray(y)))

    # -- tamaño del modelo ---------------------------------------------------
    @property
    def n_parametros_(self):
        """Número de parámetros aprendidos: ``K * (d + 1)`` con sesgo, ``K * d`` sin él."""
        self._comprobar_entrenado()
        K, d = self.coef_.shape
        return int(K * (d + (1 if self.fit_intercept else 0)))


# ---------------------------------------------------------------------------
# Autoentrenamiento
# ---------------------------------------------------------------------------
class AutoEntrenamientoPropio(_ParametrosMixin):
    """Autoentrenamiento (self-training) con pseudoetiquetas.

    Algoritmo
    ---------
    1. Entrenar el clasificador base con las muestras etiquetadas.
    2. Predecir las muestras sin etiqueta y calcular la confianza, que es la
       mayor probabilidad predicha.
    3. Seleccionar las muestras que se pseudoetiquetan:
       * ``criterion="threshold"``: confianza mayor o igual que ``threshold``;
       * ``criterion="k_best"``: las ``k_best`` de mayor confianza.
    4. Asignarles la clase predicha y reentrenar con las etiquetas originales
       más las pseudoetiquetas. Una pseudoetiqueta asignada no se revisa.
    5. Repetir hasta que no se seleccione ninguna muestra, no queden muestras
       sin etiqueta o se alcance ``max_iter``.

    Parámetros
    ----------
    base_estimator : clasificador con ``fit``, ``predict_proba`` y ``classes_``.
        Si es ``None`` se usa ``RegresionLogisticaPropia``.
    threshold : umbral de confianza, en ``[0, 1)``.
    criterion : ``"threshold"`` o ``"k_best"``.
    k_best : número de muestras por iteración con ``criterion="k_best"``.
    max_iter : máximo de iteraciones de pseudoetiquetado.
    random_state : semilla; se transmite al clasificador base por omisión.

    Atributos aprendidos
    --------------------
    estimator_ : clasificador base entrenado con todas las etiquetas finales.
    classes_ : clases conocidas.
    transduction_ : etiqueta final de cada muestra (``-1`` si nunca se etiquetó).
    labeled_iter_ : iteración en la que se etiquetó cada muestra: ``0`` para
        las etiquetas originales, ``k`` para las pseudoetiquetas asignadas en
        la iteración ``k`` y ``-1`` para las que quedaron sin etiqueta.
    n_iter_ : iteraciones de pseudoetiquetado ejecutadas.
    termination_condition_ : ``"max_iter"``, ``"no_change"`` o ``"all_labeled"``.
    historial_ : lista de diccionarios, uno por iteración, con los índices
        nuevos, la confianza y los parámetros del clasificador (simulador).
    """

    def __init__(self, base_estimator=None, threshold=0.75, criterion="threshold",
                 k_best=10, max_iter=10, random_state=None):
        self.base_estimator = base_estimator
        self.threshold = threshold
        self.criterion = criterion
        self.k_best = k_best
        self.max_iter = max_iter
        self.random_state = random_state

    # -- auxiliares ---------------------------------------------------------
    def _nuevo_clasificador(self):
        if self.base_estimator is None:
            return RegresionLogisticaPropia(random_state=self.random_state)
        return type(self.base_estimator)(**self.base_estimator.get_params())

    def _validar_parametros(self):
        if self.criterion not in ("threshold", "k_best"):
            raise ValueError("criterion debe ser 'threshold' o 'k_best'.")
        if not 0.0 <= self.threshold < 1.0:
            raise ValueError("threshold debe estar en el intervalo [0, 1).")
        if self.criterion == "k_best" and self.k_best < 1:
            raise ValueError("k_best debe ser un entero positivo.")
        if self.max_iter < 0:
            raise ValueError("max_iter no puede ser negativo.")

    @staticmethod
    def _foto(clf):
        """Parámetros del clasificador base para dibujar su frontera en el simulador."""
        if hasattr(clf, "coef_"):
            return {"coef": clf.coef_.copy(), "intercepto": clf.intercept_.copy()}
        return {"coef": None, "intercepto": None}

    # -- entrenamiento ------------------------------------------------------
    def fit(self, X, y):
        self._validar_parametros()
        X, y = _validar_Xy(X, y)
        y = y.copy()
        etiquetada = y != SIN_ETIQUETA
        if not etiquetada.any():
            raise ValueError("Se necesita al menos una muestra etiquetada (distinta de -1).")
        iter_etiqueta = np.where(etiquetada, 0, -1)
        etiquetas = y.copy()

        clf = self._nuevo_clasificador().fit(X[etiquetada], etiquetas[etiquetada])
        self.historial_ = [{
            "iteracion": 0, "indices_nuevos": np.array([], dtype=int),
            "confianza_nuevos": np.array([]), "n_etiquetadas": int(etiquetada.sum()),
            "n_sin_etiqueta": int((~etiquetada).sum()),
            "umbral": self.threshold, **self._foto(clf),
        }]
        self.termination_condition_ = "max_iter"
        self.n_iter_ = 0

        for k in range(1, self.max_iter + 1):
            pendientes = np.flatnonzero(~etiquetada)
            if pendientes.size == 0:
                self.termination_condition_ = "all_labeled"
                break
            proba = clf.predict_proba(X[pendientes])
            confianza = proba.max(axis=1)
            prediccion = clf.classes_[proba.argmax(axis=1)]
            if self.criterion == "threshold":
                elegidas = np.flatnonzero(confianza >= self.threshold)
            else:
                orden = np.argsort(-confianza, kind="stable")
                elegidas = orden[: self.k_best]
            if elegidas.size == 0:
                self.termination_condition_ = "no_change"
                break
            nuevos = pendientes[elegidas]
            etiquetas[nuevos] = prediccion[elegidas]
            etiquetada[nuevos] = True
            iter_etiqueta[nuevos] = k
            clf = self._nuevo_clasificador().fit(X[etiquetada], etiquetas[etiquetada])
            self.n_iter_ = k
            self.historial_.append({
                "iteracion": k, "indices_nuevos": nuevos,
                "confianza_nuevos": confianza[elegidas], "n_etiquetadas": int(etiquetada.sum()),
                "n_sin_etiqueta": int((~etiquetada).sum()),
                "umbral": self.threshold, **self._foto(clf),
            })
        if not (~etiquetada).any():
            self.termination_condition_ = "all_labeled"

        self.estimator_ = clf
        self.classes_ = clf.classes_
        self.transduction_ = etiquetas
        self.labeled_iter_ = iter_etiqueta
        return self

    # -- predicción ---------------------------------------------------------
    def _comprobar_entrenado(self):
        if not hasattr(self, "estimator_"):
            raise RuntimeError("El modelo no está entrenado: llame primero a fit(X, y).")

    def predict(self, X):
        self._comprobar_entrenado()
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        self._comprobar_entrenado()
        return self.estimator_.predict_proba(X)

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))

    @property
    def n_parametros_(self):
        """Parámetros aprendidos: los del clasificador base final (no se añaden otros)."""
        self._comprobar_entrenado()
        return self.estimator_.n_parametros_

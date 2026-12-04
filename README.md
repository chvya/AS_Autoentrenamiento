# Aprendizaje semisupervisado: autoentrenamiento (*self-training*)

Trabajo grupal de fin de ciclo · Base de Conocimiento · Grupo 5
Escuela Superior Politécnica de Chimborazo (ESPOCH) · Facultad de Informática y Electrónica · Ingeniería de Software · Paralelo 1

**Integrantes:** Angel Gadvay, Bryan Lema, Walter Padilla, Jaime Morales, Max Viteri y José Nieto.

Este repositorio contiene la implementación desde cero de un clasificador con autoentrenamiento (`AutoEntrenamientoPropio`) construido sobre una regresión logística propia (`RegresionLogisticaPropia`), su verificación, once experimentos controlados, un simulador interactivo, el informe en LaTeX y la presentación.

---

## 1. Qué es el autoentrenamiento

El autoentrenamiento es un método de aprendizaje semisupervisado que usa pocas muestras con etiqueta y muchas sin etiqueta. El procedimiento es el siguiente:

1. Se entrena el clasificador con las muestras etiquetadas.
2. Se predice la clase de las muestras sin etiqueta y se calcula la confianza de cada predicción (probabilidad máxima).
3. Las muestras cuya confianza es mayor o igual que un umbral reciben una pseudoetiqueta (o se eligen las *k* de mayor confianza).
4. Las muestras pseudoetiquetadas se agregan al conjunto de entrenamiento y el clasificador se reentrena.
5. Se repite hasta que ninguna muestra supere el umbral (`no_change`), todas queden etiquetadas (`all_labeled`) o se alcance el máximo de iteraciones (`max_iter`).

Las etiquetas originales nunca se modifican. Una pseudoetiqueta errónea se trata como si fuera verdadera y puede reforzarse en las iteraciones siguientes (sesgo de confirmación); los experimentos 3 y 11 estudian ese efecto.

## 2. Estructura del repositorio

```
AS_AutoEntrenamiento_Entrega/
├── src/                       Código fuente
│   ├── modelo_propio.py       RegresionLogisticaPropia y AutoEntrenamientoPropio (solo Python y NumPy)
│   ├── datos.py               Carga/generación de conjuntos y particiones (sin conexión a Internet)
│   ├── experimentos.py        Experimentos e1 a e11 (línea de comandos)
│   ├── aprendizaje_activo.py  Comparación con muestreo por incertidumbre (e10)
│   ├── simulacion.py          Lógica del simulador
│   ├── visualizacion.py       Gráficas con matplotlib (figuras de e1 a e11)
│   ├── analisis_complementario.py  Particiones, costo de cómputo, verificación numérica y condiciones de parada
│   └── tablas.py              Generación de tablas para el informe y resumen.md
├── simulador/                 Simulador en Streamlit (app.py) y capturas de pantalla
├── tests/                     39 pruebas unitarias (pytest)
├── notebooks/                 demo.ipynb y experimentos.ipynb (ejecutados y validados)
├── resultados/                CSV de e1 a e11, resumen.md, diferencias pareadas y figuras (PDF y PNG)
├── informe/                   Informe en LaTeX (plantilla acmart) y PDF compilado
├── presentacion/              Presentación de 15 diapositivas (PPTX y PDF)
├── datos/                     Nota sobre el origen de los datos (ver datos/README.md)
├── requirements.txt           Dependencias con versión
└── pytest.ini
```

## 3. Instalación

Se requiere Python 3.10 o superior.

```bash
git clone git@github.com:chvya/AS_AutoEntrenamiento_Entrega.git
cd AS_AutoEntrenamiento_Entrega
python -m venv .venv
# Windows:  .venv\Scripts\activate        Linux/macOS:  source .venv/bin/activate
pip install -r requirements.txt
```

El modelo (`src/modelo_propio.py`) usa únicamente Python y NumPy. scikit-learn se emplea solo para cargar o generar datos (`load_*`, `make_*`), dividir en entrenamiento y prueba, y calcular métricas. Todos los datos están incluidos en scikit-learn o se generan con semilla fija, por lo que no se necesita conexión a Internet.

## 4. Cómo ejecutar

| Acción | Comando |
|---|---|
| **Simulador (un solo comando)** | `streamlit run simulador/app.py` |
| Pruebas unitarias (39) | `python -m pytest` |
| Experimentos completos (20 semillas) | `python -m src.experimentos --semillas 20 --salida resultados` |
| Experimentos rápidos (3 semillas, sin dígitos) | `python -m src.experimentos --rapido --salida resultados_rapido` |
| Análisis complementarios (tamaños, costo, verificación numérica) | `python -m src.analisis_complementario --salida resultados` |
| Figuras de e5 a e9 | `python -m src.visualizacion resultados` |
| Un experimento concreto | `python -m src.experimentos --solo e2_umbral` (nombres según los CSV de `resultados/`) |
| Cuaderno de demostración | `jupyter notebook notebooks/demo.ipynb` |
| Cuaderno de experimentos | `jupyter notebook notebooks/experimentos.ipynb` |

Tiempos de referencia medidos en el entorno de desarrollo: pruebas unitarias, unos 40 s; experimentos rápidos, unos 50 s. El experimento completo es más largo porque usa 20 semillas y el conjunto de dígitos.

### Uso básico de la clase

```python
from sklearn.datasets import make_moons
import numpy as np
from src.modelo_propio import AutoEntrenamientoPropio, RegresionLogisticaPropia, SIN_ETIQUETA

X, y = make_moons(n_samples=300, noise=0.2, random_state=0)
y_parcial = np.full_like(y, SIN_ETIQUETA)           # -1 = sin etiqueta
y_parcial[:10] = y[:10]                              # 10 muestras etiquetadas

modelo = AutoEntrenamientoPropio(RegresionLogisticaPropia(), threshold=0.9, max_iter=10)
modelo.fit(X, y_parcial)
modelo.predict(X)
modelo.labeled_iter_       # iteración en que cada muestra recibió su pseudoetiqueta
```

Los nombres exactos de parámetros y atributos están documentados en las cadenas de documentación de `src/modelo_propio.py`.

## 5. Simulador

```bash
streamlit run simulador/app.py
```

Permite elegir el conjunto de datos (lunas, círculos, nubes), el porcentaje de etiquetas, el criterio (umbral o *k* mejores), el umbral, el máximo de iteraciones, la semilla y el ruido. Se recorre el proceso iteración por iteración con los botones Anterior y Siguiente o con el deslizador; se muestran la frontera de decisión, el color según la iteración en que se etiquetó cada muestra, cuatro métricas y una tabla por iteración. No requiere conexión a Internet y la demostración dura menos de 2 minutos.

| Lunas, estado inicial | Lunas, estado final | Círculos |
|---|---|---|
| ![inicio](simulador/capturas/simulador_lunas_inicio.png) | ![final](simulador/capturas/simulador_lunas_final.png) | ![circulos](simulador/capturas/simulador_circulos.png) |

## 6. Verificación (C4)

- Ejemplo resuelto a mano con seis puntos: el código reproduce los valores con tolerancia de 10⁻⁴ (`tests/test_ejemplo_a_mano.py`).
- 39 pruebas unitarias aprobadas: 19 de regresión logística, 13 de autoentrenamiento, 3 del ejemplo a mano y 4 del simulador.
- El gradiente analítico coincide con el numérico por diferencias finitas.
- La implementación coincide con `LogisticRegression` de scikit-learn (tolerancia 2×10⁻³).
- Número de parámetros K(d + 1) comprobado: 31 (Breast Cancer), 3 (conjuntos de dos características) y 650 (Digits).
- Las etiquetas originales no se modifican y `labeled_iter_` registra la iteración de cada pseudoetiqueta.

## 7. Experimentos (C5)

Se estudia una sola variable por experimento, con semillas 0 a 19 (Digits en e1 usa 6), partición 70/30 estratificada, estandarización con estadísticas del entrenamiento y reporte de media ± desviación estándar. Se comparan tres modelos sobre el mismo conjunto de prueba: regresión logística solo con las etiquetadas, autoentrenamiento y regresión logística con todas las etiquetas.

| Exp. | Variable |
|---|---|
| e1 | Porcentaje de etiquetas (1, 5, 10 y 20 %) |
| e2 | Umbral de confianza |
| e3 | Etiquetas iniciales erróneas |
| e4 | Forma de las clases (separables o no) |
| e5 | Ruido en las características |
| e6 | Tamaño del conjunto |
| e7 | Desbalance de clases (exactitud balanceada) |
| e8 | Criterio de selección y número de iteraciones |
| e9 | Regularización L2 |
| e10 | Comparación con aprendizaje activo |
| e11 | Pseudoetiquetas por iteración |

Resultados principales (detalle completo en `resultados/resumen.md` y en el informe):

- Con clases separables y etiquetas correctas (Breast Cancer, Moons), la diferencia frente al modelo con las mismas etiquetas es menor que 0.01 y no es significativa.
- Con 20 % de etiquetas erróneas, el autoentrenamiento mejora en Breast Cancer en +0.036 (IC 95 % [0.020, 0.051]); en Moons la diferencia es −0.015 y no es significativa.
- Con pocas etiquetas y muchas clases (Digits, 1 %), el autoentrenamiento empeora en −0.096; con 5 % de etiquetas, en −0.029.
- Con clases solapadas o desbalanceadas y con regularización fuerte aparecen diferencias negativas (por ejemplo, e7 Moons con minoría de 10 %: −0.144).
- En Circles (clases no separables linealmente) la exactitud queda cerca de 0.5 con cualquiera de los modelos.
- De 79 intervalos de confianza pareados, 18 excluyen el cero y cuatro son marginales; no se aplicó corrección por comparaciones múltiples. Las causas de los empeoramientos son hipótesis sin comprobar.

## 8. Informe y presentación

- Informe en LaTeX (20 páginas, plantilla acmart, 15 referencias IEEE): `informe/main.tex`; PDF compilado en `informe/Informe_Grupo5_Autoentrenamiento.pdf`. Para compilar: `cd informe && pdflatex main && bibtex main && pdflatex main && pdflatex main`, o subir la carpeta a Overleaf.
- Presentación (15 diapositivas, empieza por C1): `presentacion/Presentacion_Grupo5_Autoentrenamiento.pptx` y su PDF.

## 9. Reproducibilidad

- Semillas fijas en todos los experimentos y en el simulador.
- Datos generados por código o incluidos en scikit-learn; sin descargas.
- Versiones de las dependencias en `requirements.txt`.
- Los cuadernos se entregan ejecutados y sin errores.

## 10. Referencias principales

La lista completa (15 referencias, con enlaces de acceso libre) está en el informe. Incluye a van Engelen y Hoos (2020), Zhu (2005), Yarowsky (1995), Triguero et al. (2015), Arazo et al. (2020), Settles (2009), Studer et al. (2021), Xie et al. (2020), Estrella (2024), Toscano (2024), Majumder et al. (2024), Catal (2014) y Jaramillo-Garzón et al. (2016).

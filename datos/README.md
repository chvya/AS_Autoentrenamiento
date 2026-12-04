# Datos

Este proyecto no descarga ni almacena archivos de datos. Todos los conjuntos se obtienen sin conexión a Internet de una de dos formas, con semilla fija cuando son generados:

| Conjunto | Origen | Función de scikit-learn | Características | Clases |
|---|---|---|---|---|
| Breast Cancer (Wisconsin) | Incluido en scikit-learn | `load_breast_cancer` | 30 | 2 |
| Digits | Incluido en scikit-learn | `load_digits` | 64 | 10 |
| Moons | Generado por código | `make_moons` | 2 | 2 |
| Circles | Generado por código | `make_circles` | 2 | 2 |
| Blobs | Generado por código | `make_blobs` | 2 | 2 |

La carga, la generación, la partición 70/30 estratificada, la estandarización con las estadísticas del entrenamiento y el ocultamiento de etiquetas (valor −1) están en `src/datos.py`. scikit-learn se usa únicamente para esas funciones, para la partición y para las métricas.

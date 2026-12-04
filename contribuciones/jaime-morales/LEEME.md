# Jaime Morales

**Rol:** Verificación

**Secciones del informe que debe parafrasear:** Sección 6 (`06_verificacion.tex`)

## Qué debe subir

1. **Su parte del informe, parafraseada.** Se sube reemplazando el archivo original en `informe/secciones/` (no se crea una copia aparte). No se tocan `\cite{}`, `\ref{}`, `\label{}`, números, fórmulas, código ni nombres entre `\texttt{}`. Un porcentaje se escribe `\%` y un ampersand `\&`.
2. **Sus notas de estudio**, en un archivo `notas.md` dentro de esta carpeta, escritas con sus propias palabras (de 5 a 10 líneas por pregunta).

Se recomienda un commit por archivo, con un mensaje claro, por ejemplo: `Parafraseo de la sección 3`.

## Preguntas de estudio para `notas.md`

1. Explicar qué comprueba cada grupo de pruebas de `tests/` y cómo se ejecutan.
2. Explicar cómo se verifica el gradiente analítico frente al numérico y qué error se obtuvo.
3. Explicar cómo se calcula el número de parámetros K(d+1) y verificarlo para Breast Cancer, Moons y Digits.
4. Explicar por qué scikit-learn se usa en una prueba y no dentro del modelo.

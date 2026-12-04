# Walter Padilla

**Rol:** Implementación desde cero

**Secciones del informe que debe parafrasear:** Sección 4 (`04_metodologia.tex`) y Sección 5 (`05_implementacion.tex`)

## Qué debe subir

1. **Su parte del informe, parafraseada.** Se sube reemplazando el archivo original en `informe/secciones/` (no se crea una copia aparte). No se tocan `\cite{}`, `\ref{}`, `\label{}`, números, fórmulas, código ni nombres entre `\texttt{}`. Un porcentaje se escribe `\%` y un ampersand `\&`.
2. **Sus notas de estudio**, en un archivo `notas.md` dentro de esta carpeta, escritas con sus propias palabras (de 5 a 10 líneas por pregunta).

Se recomienda un commit por archivo, con un mensaje claro, por ejemplo: `Parafraseo de la sección 3`.

## Preguntas de estudio para `notas.md`

1. Explicar paso a paso el ciclo de `AutoEntrenamientoPropio.fit` en `src/modelo_propio.py`.
2. Explicar por qué el clasificador se entrena de nuevo en cada iteración y qué consecuencia tiene en el tiempo.
3. Describir las condiciones de parada y el significado de `labeled_iter_` y `historial_`.
4. Explicar cómo se prepara cada partición (Sección 4): división, estandarización y ocultamiento de etiquetas.

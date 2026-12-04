"""Genera las tablas LaTeX (y un resumen en Markdown) a partir de ``resultados/*.csv``.

Uso:  python -m src.tablas
Cada celda se muestra como media ± desviación estándar (ddof=1) sobre las semillas.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

RESULTADOS = "resultados"
SALIDA = os.path.join("informe", "tablas")

# nombre de archivo -> (claves de agrupación, encabezados de esas claves)
TABLAS = {
    "e1_porcentaje_etiquetas": (["dataset", "fraccion"], ["Conjunto", "Etiq. (\\%)"]),
    "e2_umbral": (["dataset", "umbral"], ["Conjunto", "Umbral"]),
    "e3_ruido_etiquetas": (["dataset", "ruido_etiquetas"], ["Conjunto", "Etiq. erróneas"]),
    "e4_forma": (["etiqueta_forma"], ["Escenario"]),
    "e5_ruido_caracteristicas": (["dataset", "ruido"], ["Conjunto", "Ruido"]),
    "e6_tamano": (["dataset", "n_muestras"], ["Conjunto", "Muestras"]),
    "e7_desbalance": (["dataset", "desbalance"], ["Conjunto", "Prop. minoría"]),
    "e8_criterio_y_parada": (["dataset", "etiqueta_ajuste"], ["Conjunto", "Configuración"]),
    "e9_regularizacion": (["dataset", "l2"], ["Conjunto", "$\\lambda$"]),
}
# Tablas que usan exactitud balanceada (con clases desbalanceadas la exactitud simple engaña)
METRICA = {"e7_desbalance": "bal"}
NOMBRES = {"breast_cancer": "Breast Cancer", "moons": "Moons", "circles": "Circles",
           "digits": "Digits", "blobs": "Blobs"}


def _num(x, dec):
    """Formatea un número evitando el cero negativo ("-0.000")."""
    t = f"{x:.{dec}f}"
    return t[1:] if t.startswith("-") and float(t) == 0 else t


def _ms(serie, dec=3):
    return f"{_num(serie.mean(), dec)} $\\pm$ {_num(serie.std(ddof=1), dec)}"


def _ms_md(serie, dec=3):
    return f"{_num(serie.mean(), dec)} ± {_num(serie.std(ddof=1), dec)}"


def _precision(g):
    """Precisión media de las pseudoetiquetas, solo en corridas que asignaron alguna."""
    con = g[g["n_pseudo"] > 0]
    return "--" if con.empty else f"{con['prec_pseudo'].mean():.3f}"


def _fmt_clave(col, v):
    if col == "dataset":
        return NOMBRES.get(v, v)
    if col == "fraccion":
        return f"{v * 100:g}"
    if col == "ruido_etiquetas":
        return f"{v * 100:g} \\%"
    if col == "desbalance":
        return "50 \\% (base)" if pd.isna(v) else f"{v * 100:g} \\%"
    if col == "ruido" or col == "umbral" or col == "l2":
        return f"{v:g}"
    if col == "n_muestras":
        return f"{int(v)}"
    return str(v)


def _escapar(t):
    return t.replace("%", "\\%").replace("_", "\\_") if "\\" not in t else t


def construir(nombre, claves, encabezados, dec=3, carpeta=RESULTADOS):
    df = pd.read_csv(os.path.join(carpeta, nombre + ".csv"))
    m = METRICA.get(nombre, "acc")
    for c in ("sup_etiq", "auto", "sup_total"):
        df[f"m_{c}"] = df[f"{m}_{c}"]
    df["dif"] = df["m_auto"] - df["m_sup_etiq"]
    df["frac_pseudo"] = df["n_pseudo"] / (df["n_entrenamiento"] - df["n_etiquetadas"])
    # los NaN de desbalance se agrupan como clave propia
    if "desbalance" in claves:
        df["desbalance"] = df["desbalance"].fillna(-1)
    filas, filas_md = [], []
    for k, g in df.groupby(claves, sort=False):
        k = k if isinstance(k, tuple) else (k,)
        ks = []
        for c, v in zip(claves, k):
            if c == "desbalance" and v == -1:
                v = np.nan
            ks.append(_fmt_clave(c, v))
        celdas = [_ms(g["m_sup_etiq"], dec), _ms(g["m_auto"], dec), _ms(g["m_sup_total"], dec),
                  _ms(g["dif"], dec), f"{g['frac_pseudo'].mean():.2f}",
                  _precision(g)]
        filas.append(ks + celdas)
        filas_md.append([x.replace("\\%", "%").replace("$\\lambda$", "λ") for x in ks] +
                        [_ms_md(g["m_sup_etiq"], dec), _ms_md(g["m_auto"], dec),
                         _ms_md(g["m_sup_total"], dec), _ms_md(g["dif"], dec), celdas[4], celdas[5]])
    enc = encabezados + ["Solo etiq.", "Autoentren.", "Todas etiq.", "Auto $-$ Solo", "Frac. pseudo", "Prec. pseudo"]
    return df, filas, filas_md, enc


def a_latex(filas, enc, n_claves):
    col = "l" * n_claves + "r" * (len(enc) - n_claves)
    lineas = ["\\begin{tabular}{" + col + "}", "\\toprule", " & ".join(enc) + " \\\\", "\\midrule"]
    previo = None
    for f in filas:
        if n_claves > 1 and previo is not None and f[0] != previo:
            lineas.append("\\midrule")
        if n_claves > 1 and f[0] == previo:
            f = [""] + f[1:]
        else:
            previo = f[0]
        lineas.append(" & ".join(f) + " \\\\")
    lineas += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lineas) + "\n"


def diferencias_pareadas(carpeta=RESULTADOS):
    """Diferencia pareada (autoentrenamiento - solo etiquetadas) por configuración, con IC al 95 %.

    Para cada grupo se calcula la media de las diferencias por semilla, su desviación estándar
    (ddof=1) y el intervalo de confianza t de Student al 95 %. Se guarda en
    ``diferencias_pareadas.csv``. Un intervalo que contiene al 0 indica que, con las semillas
    usadas, no se puede afirmar que haya diferencia.
    """
    from scipy import stats
    filas = []
    for nombre, (claves, _) in TABLAS.items():
        ruta = os.path.join(carpeta, nombre + ".csv")
        if not os.path.exists(ruta):
            continue
        df = pd.read_csv(ruta)
        m = METRICA.get(nombre, "acc")
        df["dif"] = df[f"{m}_auto"] - df[f"{m}_sup_etiq"]
        if "desbalance" in claves:
            df["desbalance"] = df["desbalance"].fillna(-1)
        for k, g in df.groupby(claves, sort=False):
            k = k if isinstance(k, tuple) else (k,)
            n = len(g)
            media, desv = g["dif"].mean(), g["dif"].std(ddof=1)
            mitad = stats.t.ppf(0.975, n - 1) * desv / np.sqrt(n) if n > 1 and desv > 0 else 0.0
            fila = {"experimento": nombre, "grupo": " | ".join(str(x) for x in k), "n_semillas": n,
                    "dif_media": media, "dif_desv": desv, "ic95_inf": media - mitad, "ic95_sup": media + mitad,
                    "metrica": m}
            filas.append(fila)
    out = pd.DataFrame(filas)
    out.to_csv(os.path.join(carpeta, "diferencias_pareadas.csv"), index=False)
    return out


def principal(carpeta=RESULTADOS, salida=SALIDA, omitir_faltantes=False):
    """Lee los CSV de ``carpeta`` y escribe las tablas .tex en ``salida`` y ``resumen.md`` en ``carpeta``."""
    os.makedirs(salida, exist_ok=True)
    md = ["# Resumen de resultados (media ± desviación estándar sobre las semillas)\n",
          "Exactitud de prueba (exactitud balanceada en e7). `Auto − Solo` es la diferencia pareada (misma semilla). "
          "`Frac. pseudo` es la fracción de muestras sin etiqueta que recibió pseudoetiqueta; "
          "`Prec. pseudo` es la precisión de esas pseudoetiquetas.\n"]
    for nombre, (claves, enc) in TABLAS.items():
        if omitir_faltantes and not os.path.exists(os.path.join(carpeta, nombre + ".csv")):
            continue
        df, filas, filas_md, encab = construir(nombre, claves, enc, carpeta=carpeta)
        with open(os.path.join(salida, nombre + ".tex"), "w", encoding="utf-8") as fh:
            fh.write(a_latex(filas, encab, len(claves)))
        enc_md = [e.replace("\\%", "%").replace("$-$", "−").replace("$\\lambda$", "λ") for e in encab]
        md.append(f"\n## {nombre} ({df['semilla'].nunique()} semillas)\n")
        md.append("| " + " | ".join(enc_md) + " |")
        md.append("|" + "---|" * len(enc_md))
        md += ["| " + " | ".join(f) + " |" for f in filas_md]
    with open(os.path.join(carpeta, "resumen.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    diferencias_pareadas(carpeta)
    print("Tablas escritas en", salida)


if __name__ == "__main__":
    principal()

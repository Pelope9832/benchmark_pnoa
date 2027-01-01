# -*- coding: utf-8 -*-
"""
03_figuras_e_informe.py
=======================

Convierte las tablas de 02_evaluacion.py en figuras y en un INFORME.md que
interpreta los resultados. No necesita GPU ni los modelos; solo las tablas, la
caché de predicciones (para los paneles visuales) y las imágenes.

CÓMO EJECUTARLO
---------------
1. Ejecuta antes 02_evaluacion.py.
2. python 03_figuras_e_informe.py
3. Abre resultados/03_informe/INFORME.md (GitHub, VS Code o cualquier visor de
   Markdown lo muestra con las figuras incrustadas).

Puedes repetirlo cuantas veces quieras: tarda segundos y no recalcula nada.

QUÉ ESCRIBE  (resultados/03_informe/)
-------------------------------------
INFORME.md                         interpretación automática de los resultados
figuras/habilidad_<tarea>.png      clasificación con P0, P1 y P2 lado a lado
figuras/error_por_gsd_<tarea>.png  error frente al GSD
figuras/habilidad_por_zona_<tarea>.png
figuras/mdsn_por_altura.png        error por estrato de altura
figuras/real_vs_predicho.png       densidad etiqueta / predicción
figuras/mdp_recall_vs_area.png     recall frente a área libre perdida
figuras/fallos_por_altura.png      altura de los obstáculos no detectados
figuras/criterio_pendiente_vs_altura.png
paneles/mdsn_<zona>.png            mismos parches para todos los modelos
paneles/pendiente_<zona>.png

SOBRE LA INTERPRETACIÓN AUTOMÁTICA
----------------------------------
El texto del informe se genera con reglas fijas sobre las tablas (qué modelo
supera a la línea base, si el intervalo de confianza excluye el cero, dónde
hay pocos parches...). No sustituye a mirar las figuras: las reglas no ven,
por ejemplo, un artefacto visual en los paneles. Cada afirmación lleva al lado
la cifra de la que sale, y todas las cifras están en los CSV.

En los paneles, los modelos de profundidad genérica se muestran alineados con
P2 (oráculo por parche) para que se vea qué estructura captan. Eso les
favorece: la cifra desplegable es la de P1, que está en las tablas.
"""

from __future__ import annotations

import importlib.util
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import benchmark_comun as bc

# =============================================================================
# CONFIGURACIÓN
# =============================================================================

N_MODELOS_FIGURA = 6            # series por figura (el resto queda en las tablas)
N_FILAS_TABLA = 12              # filas de cada clasificación en el informe
PANELES_POR_ZONA = 2            # parches al azar por zona (más el mejor y el peor)
N_MODELOS_PANEL = 5             # columnas de modelo en cada panel
MAX_ZONAS_PANEL = 12
SEMILLA = 0
PPP = 140                       # resolución de las figuras

NOMBRE_TAREA = {"mdsn": "MDSn (altura sobre el suelo)",
                "mds": "Superficie relativa (MDT + MDSn)",
                "mdt": "MDT (terreno relativo)"}

# --- Paleta (validada para daltonismo en este orden; no reordenar) ---
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17",
          "#6a4ce2", "#ec4647"]
GRIS = "#9c9c9c"
TINTA, TINTA2 = "#191919", "#666666"
REJILLA, EJE = "#e7e7e7", "#c2c2c2"
RAMPA_AZUL = ["#f4f8fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd",
              "#1757ac", "#0e3d7e"]
DIVERGENTE = ["#dc3c3d", "#efefef", "#257de0"]   # negativo · cero · positivo
COLOR_PROTOCOLO = {"P0": SERIES[0], "P1": SERIES[1], "P2": SERIES[2]}
NOMBRE_PROTOCOLO = {"P0": "P0 crudo (metros directos)",
                    "P1": "P1 calibrado en validación (desplegable)",
                    "P2": "P2 oráculo por parche (cota superior)"}

# =============================================================================
# UTILIDADES
# =============================================================================


def _cargar_script(nombre: str):
    clave = "script_" + nombre.replace(".py", "")
    if clave in sys.modules:
        return sys.modules[clave]
    spec = importlib.util.spec_from_file_location(clave, bc.RAIZ / nombre)
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[clave] = modulo
    spec.loader.exec_module(modulo)
    return modulo


def _leer(nombre: str) -> pd.DataFrame:
    f = bc.dir_evaluacion() / nombre
    if not f.exists() or f.stat().st_size < 5:
        return pd.DataFrame()
    return pd.read_csv(f)


def etiqueta(modelo: str, variante: str = "directo") -> str:
    sufijo = {"tophat": " + top-hat", "envolvente": " + envolvente"}.get(variante, "")
    return f"{modelo}{sufijo}"


def es_real(modelo: str) -> bool:
    return not str(modelo).startswith(("base_trivial", "oraculo_plano",
                                       "etiqueta_desplazada"))


def num(x, dec: int = 2, signo: bool = False) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    txt = f"{x:+.{dec}f}" if signo else f"{x:.{dec}f}"
    return txt.replace(".", ",")


def g_(x) -> str:
    """Número compacto con coma decimal (0,5; 25; 1)."""
    return f"{float(x):g}".replace(".", ",")


def _coma(ax, eje: str = "x", dec: int | None = None) -> None:
    """Coma decimal en las marcas de un eje."""
    from matplotlib.ticker import FuncFormatter
    fmt = FuncFormatter(lambda v, _: (f"{v:.{dec}f}" if dec is not None
                                      else f"{v:g}").replace(".", ",").replace("-", "−"))
    (ax.xaxis if eje == "x" else ax.yaxis).set_major_formatter(fmt)


def pct(x, dec: int = 0) -> str:
    if x is None or not np.isfinite(x):
        return "–"
    return f"{100 * x:.{dec}f}".replace(".", ",") + " %"


def tabla_md(df: pd.DataFrame, columnas: dict) -> str:
    """Tabla Markdown. `columnas` = {columna: (título, formateador)}."""
    cab = "| " + " | ".join(t for t, _ in columnas.values()) + " |"
    sep = "| " + " | ".join("---" for _ in columnas) + " |"
    filas = []
    for _, r in df.iterrows():
        filas.append("| " + " | ".join(
            f(r[c]) if c in r.index else "–" for c, (_, f) in columnas.items()) + " |")
    return "\n".join([cab, sep] + filas)


class Colores:
    """Color fijo por modelo: el mismo en todas las figuras."""

    def __init__(self) -> None:
        self.mapa: dict[str, str] = {}

    def de(self, modelo: str) -> str:
        if modelo not in self.mapa:
            self.mapa[modelo] = (SERIES[len(self.mapa)]
                                 if len(self.mapa) < len(SERIES) else GRIS)
        return self.mapa[modelo]


def _estilo(plt) -> None:
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "font.family": "sans-serif",
        "font.size": 9.5, "axes.edgecolor": EJE, "axes.linewidth": 0.8,
        "axes.labelcolor": TINTA2, "axes.titlecolor": TINTA,
        "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": REJILLA,
        "grid.linewidth": 0.7, "axes.axisbelow": True, "xtick.color": TINTA2,
        "ytick.color": TINTA2, "text.color": TINTA, "legend.frameon": False,
        "legend.fontsize": 8.5, "lines.linewidth": 2.0, "lines.markersize": 6,
    })


def _guardar(fig, nombre: str, plt) -> str:
    destino = bc.dir_informe() / "figuras" / nombre
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=PPP, bbox_inches="tight")
    plt.close(fig)
    return f"figuras/{nombre}"


def _principales(ranking: pd.DataFrame, refs: dict, tarea: str,
                 n: int) -> pd.DataFrame:
    """Los n mejores modelos reales, asegurando la referencia y la base."""
    r = ranking[ranking["tipo"] == "real"]
    elegidos = r.head(n)
    forzar = [refs.get(tarea, [None])[0], "dav2_large"]
    for m in forzar:
        if m and m in set(r["modelo"]) and m not in set(elegidos["modelo"]):
            elegidos = pd.concat([elegidos.head(n - 1), r[r["modelo"] == m].head(1)])
    return elegidos.drop_duplicates(["modelo", "variante"]).reset_index(drop=True)


# =============================================================================
# FIGURAS
# =============================================================================


def fig_habilidad(plt, tarea: str, resumen: pd.DataFrame,
                  ranking: pd.DataFrame) -> str | None:
    g = resumen[(resumen["tarea"] == tarea) & (resumen["estrato_tipo"] == "global")]
    orden = ranking[ranking["modelo"] != "base_trivial"]
    if g.empty or orden.empty:
        return None
    filas = list(zip(orden["modelo"], orden["variante"]))[::-1]
    fig, ax = plt.subplots(figsize=(8.2, 1.3 + 0.36 * len(filas)))
    suelo = -1.0
    marcas = {"P0": "o", "P1": "s", "P2": "D"}
    for i, (mod, var) in enumerate(filas):
        sub = g[(g["modelo"] == mod) & (g["variante"] == var)]
        valores = {p: float(h) for p, h in zip(sub["protocolo"], sub["habilidad_mae"])}
        if not valores:
            continue
        xs = [max(v, suelo) for v in valores.values()]
        ax.plot([min(xs), max(xs)], [i, i], color=EJE, lw=1.2, zorder=1)
        fila_r = orden[(orden["modelo"] == mod) & (orden["variante"] == var)].iloc[0]
        if "hab_ic_inf" in fila_r and np.isfinite(fila_r.get("hab_ic_inf", np.nan)):
            ax.plot([max(fila_r["hab_ic_inf"], suelo), max(fila_r["hab_ic_sup"], suelo)],
                    [i, i], color=TINTA, lw=2.6, alpha=0.35, zorder=2,
                    solid_capstyle="butt")
        for p, v in valores.items():
            real = es_real(mod)
            ax.scatter(max(v, suelo), i, s=52, marker=marcas[p], zorder=3,
                       color=COLOR_PROTOCOLO[p] if real else "white",
                       edgecolor=COLOR_PROTOCOLO[p] if not real else "white",
                       linewidth=1.4 if not real else 1.0)
            if v < suelo:
                ax.annotate(num(v, 1), (suelo, i), xytext=(-4, 7),
                            textcoords="offset points", fontsize=7.5,
                            color=TINTA2, ha="left")
    ax.axvline(0, color=TINTA, lw=1.0, zorder=0)
    ax.set_yticks(range(len(filas)))
    ax.set_yticklabels([etiqueta(m, v) + ("" if es_real(m) else "  (referencia)")
                        for m, v in filas])
    for tick, (m, _) in zip(ax.get_yticklabels(), filas):
        tick.set_color(TINTA if es_real(m) else TINTA2)
    ax.set_xlim(suelo - 0.04, 1.02)
    ax.set_ylim(-0.7, len(filas) - 0.3)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Habilidad = 1 − MAE del modelo / MAE de la línea base trivial   "
                  "(0 = no aporta nada · 1 = perfecto)")
    ax.set_title(f"{NOMBRE_TAREA[tarea]}: habilidad por modelo y protocolo")
    asas = [plt.Line2D([], [], marker=marcas[p], ls="", color=COLOR_PROTOCOLO[p],
                       markersize=7, label=NOMBRE_PROTOCOLO[p])
            for p in ("P0", "P1", "P2") if p in set(g["protocolo"])]
    asas.append(plt.Line2D([], [], color=TINTA, lw=2.6, alpha=0.35,
                           label="IC 95 % del protocolo principal"))
    ax.legend(handles=asas, loc="upper center", bbox_to_anchor=(0.5, -0.16 - 0.3 / max(len(filas), 1)),
              ncol=2)
    ax.text(0.012, -0.62, "línea base trivial", fontsize=8, color=TINTA2,
            va="bottom", ha="left")
    _coma(ax, "x", 2)
    return _guardar(fig, f"habilidad_{tarea}.png", plt)


def fig_error_gsd(plt, tarea: str, resumen: pd.DataFrame, top: pd.DataFrame,
                  colores: Colores) -> str | None:
    g = resumen[(resumen["tarea"] == tarea) & (resumen["estrato_tipo"] == "gsd")
                & resumen["principal"]]
    if g.empty or g["estrato"].nunique() < 2:
        return None
    gsds = sorted(g["estrato"].astype(float).unique())
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    finales = []
    for _, f in top.iterrows():
        sub = g[(g["modelo"] == f["modelo"]) & (g["variante"] == f["variante"])].copy()
        if sub.empty:
            continue
        sub["x"] = sub["estrato"].astype(float)
        sub = sub.sort_values("x")
        xs = [gsds.index(x) for x in sub["x"]]
        ax.plot(xs, sub["mae"], marker="o", color=colores.de(f["modelo"]),
                ls="-" if f["variante"] == "directo" else "--",
                label=f"{etiqueta(f['modelo'], f['variante'])} ({f['protocolo']})",
                markeredgecolor="white", markeredgewidth=1.2)
        finales.append((float(sub["mae"].iloc[-1]), xs[-1],
                        etiqueta(f["modelo"], f["variante"]), colores.de(f["modelo"])))
    base = resumen[(resumen["tarea"] == tarea) & (resumen["estrato_tipo"] == "gsd")
                   & (resumen["modelo"] == "base_trivial") & (resumen["protocolo"] == "P0")]
    if len(base):
        b = base.assign(x=base["estrato"].astype(float)).sort_values("x")
        ax.plot([gsds.index(x) for x in b["x"]], b["mae"], color=TINTA2, lw=1.2,
                ls=":", label="línea base trivial")
    # Rótulos directos en los extremos (como mucho cuatro, sin solaparse).
    usados = []
    for y, x, texto, color in sorted(finales)[:4]:
        if all(abs(y - u) > 0.04 * max(ax.get_ylim()[1], 1e-9) for u in usados):
            ax.annotate(texto, (x, y), xytext=(7, 0), textcoords="offset points",
                        fontsize=8, color=TINTA, va="center")
            usados.append(y)
    n_por_gsd = g.groupby("estrato")["n_parches"].max()
    ax.set_xticks(range(len(gsds)))
    n_por_gsd.index = n_por_gsd.index.astype(float)
    ax.set_xticklabels([f"{g_(x)} m\n(n={int(n_por_gsd.get(x, 0))})" for x in gsds])
    ax.set_xlim(-0.25, len(gsds) - 1 + 0.9)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("GSD del parche (n = parches de test)")
    ax.set_ylabel("MAE (m)")
    _coma(ax, "y")
    ax.set_title(f"{NOMBRE_TAREA[tarea]}: error frente al GSD")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    return _guardar(fig, f"error_por_gsd_{tarea}.png", plt)


def fig_zonas(plt, tarea: str, resumen: pd.DataFrame, top: pd.DataFrame) -> str | None:
    from matplotlib.colors import LinearSegmentedColormap
    g = resumen[(resumen["tarea"] == tarea) & (resumen["estrato_tipo"] == "zona")
                & resumen["principal"]]
    if g.empty or g["estrato"].nunique() < 2:
        return None
    zonas = sorted(g["estrato"].unique())
    matriz = np.full((len(top), len(zonas)), np.nan)
    for i, (_, f) in enumerate(top.iterrows()):
        sub = g[(g["modelo"] == f["modelo"]) & (g["variante"] == f["variante"])]
        for z, h in zip(sub["estrato"], sub["habilidad_mae"]):
            matriz[i, zonas.index(z)] = h
    cmap = LinearSegmentedColormap.from_list("div", DIVERGENTE)
    fig, ax = plt.subplots(figsize=(1.9 + 0.95 * len(zonas), 1.4 + 0.46 * len(top)))
    im = ax.imshow(np.clip(matriz, -1, 1), cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    for i in range(matriz.shape[0]):
        for j in range(matriz.shape[1]):
            v = matriz[i, j]
            if np.isfinite(v):
                ax.text(j, i, num(v), ha="center", va="center", fontsize=8.5,
                        color="white" if abs(v) > 0.6 else TINTA)
    ax.set_xticks(range(len(zonas)))
    ax.set_xticklabels(zonas, rotation=30, ha="right")
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([f"{etiqueta(m, v)} ({p})" for m, v, p in
                        zip(top["modelo"], top["variante"], top["protocolo"])])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(zonas)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(top)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    barra = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    barra.set_label("habilidad (rojo: peor que la línea base)")
    barra.outline.set_visible(False)
    _coma(barra.ax, "y", 1)
    ax.set_title(f"{NOMBRE_TAREA[tarea]}: habilidad por zona")
    return _guardar(fig, f"habilidad_por_zona_{tarea}.png", plt)


def _barras_agrupadas(ax, categorias, series, colores, ancho_total=0.8):
    """series = [(nombre, valores, color[, con_trama])]. Barras con separación.

    Las variantes morfológicas llevan el color de su modelo y una trama, para
    que se distingan sin depender de un color nuevo.
    """
    k = max(len(series), 1)
    ancho = ancho_total / k
    for j, serie in enumerate(series):
        nombre, valores, color = serie[:3]
        trama = "////" if len(serie) > 3 and serie[3] else None
        xs = np.arange(len(categorias)) - ancho_total / 2 + ancho * (j + 0.5)
        ax.bar(xs, valores, width=ancho * 0.86, color=color, label=nombre,
               edgecolor="white", linewidth=1.2, hatch=trama)
    ax.set_xticks(range(len(categorias)))
    ax.set_xticklabels(categorias)
    ax.set_xlim(-0.6, len(categorias) - 0.4)
    ax.grid(axis="x", visible=False)


def fig_alturas(plt, top: pd.DataFrame, colores: Colores) -> str | None:
    d = _leer("mdsn_por_altura.csv")
    if d.empty:
        return None
    cats = d.sort_values("orden")["estrato_altura"].unique().tolist()
    series = []
    for _, f in top.iterrows():
        sub = d[(d["modelo"] == f["modelo"]) & (d["variante"] == f["variante"]) &
                (d["protocolo"] == f["protocolo"])].set_index("estrato_altura")
        if sub.empty:
            continue
        series.append((f"{etiqueta(f['modelo'], f['variante'])} ({f['protocolo']})",
                       [sub["mae"].get(c, np.nan) for c in cats],
                       colores.de(f["modelo"]), f["variante"] != "directo"))
    if not series:
        return None
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    _barras_agrupadas(ax, [c.replace(" (", "\n(") for c in cats], series, colores)
    base = d[(d["modelo"] == "base_trivial") & (d["protocolo"] == "P0")].set_index("estrato_altura")
    if len(base):
        for i, c in enumerate(cats):
            v = base["mae"].get(c, np.nan)
            ax.plot([i - 0.42, i + 0.42], [v, v], color=TINTA, lw=1.4,
                    label="línea base trivial (predecir 0 m)" if i == 0 else None)
    ax.set_ylabel("MAE (m)")
    _coma(ax, "y")
    ax.set_title("MDSn: error por estrato de altura real")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    return _guardar(fig, "mdsn_por_altura.png", plt)


def fig_densidad(plt, top: pd.DataFrame) -> str | None:
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    f = bc.dir_evaluacion() / "hist2d.npz"
    if not f.exists():
        return None
    z = np.load(f)
    bordes = z["bordes"]
    claves = [f"{m}|{v}|{p}" for m, v, p in zip(top["modelo"], top["variante"],
                                               top["protocolo"])]
    claves = [c for c in claves if c in z.files][:6]
    if not claves:
        return None
    cols = min(3, len(claves))
    filas = int(np.ceil(len(claves) / cols))
    fig, ejes = plt.subplots(filas, cols, figsize=(3.4 * cols, 3.5 * filas),
                             squeeze=False)
    cmap = LinearSegmentedColormap.from_list("azul", RAMPA_AZUL)
    for ax in ejes.ravel():
        ax.axis("off")
    for ax, clave in zip(ejes.ravel(), claves):
        ax.axis("on")
        h = z[clave]
        lim = bordes[min(len(bordes) - 1, max(
            8, int(np.searchsorted(np.cumsum(h.sum(1)) / max(h.sum(), 1), 0.999)) + 2))]
        ax.imshow(np.where(h > 0, h, np.nan).T, origin="lower", cmap=cmap,
                  norm=LogNorm(vmin=1, vmax=max(h.max(), 2)),
                  extent=[bordes[0], bordes[-1], bordes[0], bordes[-1]],
                  aspect="equal", interpolation="nearest")
        ax.plot([0, lim], [0, lim], color=TINTA, lw=1.0, ls="--")
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        m, v, p = clave.split("|")
        ax.set_title(f"{etiqueta(m, v)} ({p})", fontsize=9.5)
        ax.set_xlabel("MDSn real (m)")
        ax.set_ylabel("MDSn predicho (m)")
    fig.suptitle("MDSn: densidad de píxeles real / predicho (escala logarítmica; "
                 "la diagonal es el acierto)", x=0.01, ha="left", fontsize=11,
                 fontweight="bold")
    fig.tight_layout()
    return _guardar(fig, "real_vs_predicho.png", plt)


def _frontera(sub: pd.DataFrame) -> pd.DataFrame:
    """Mejor recall alcanzable para cada nivel de área libre perdida."""
    s = sub.dropna(subset=["recall", "area_libre_perdida"]).sort_values(
        ["area_libre_perdida", "recall"])
    s = s.assign(mejor=s["recall"].cummax())
    return s[s["recall"] >= s["mejor"] - 1e-12]


def fig_mdp(plt, config: dict, colores: Colores, orden_modelos: list) -> str | None:
    """Obstáculos que se escapan (escala logarítmica) frente a área libre perdida.

    Se dibuja el fallo (1 - recall) en logarítmico porque lo que importa ocurre
    entre el 95 % y el 99,9 % de recall, y en lineal ese tramo no se distingue.
    """
    from matplotlib.ticker import FixedLocator, FuncFormatter
    curva = _leer("mdp_curva.csv")
    if curva.empty:
        return None
    curva = curva[curva["particion"] == "test"]
    criterios = [c for c in ("pendiente", "altura") if c in set(curva["criterio"])]
    if not criterios:
        return None
    suelo = 1e-4      # 0,01 %: por debajo no hay celdas suficientes para medir
    fig, ejes = plt.subplots(1, len(criterios), figsize=(6.4 * len(criterios), 4.8),
                             squeeze=False)
    for ax, crit in zip(ejes[0], criterios):
        c = curva[curva["criterio"] == crit]
        claves = c[["modelo", "variante", "protocolo"]].drop_duplicates()
        claves["o"] = [orden_modelos.index(m) if m in orden_modelos else 99
                       for m in claves["modelo"]]
        for _, k in claves.sort_values("o").head(N_MODELOS_FIGURA).iterrows():
            sub = _frontera(c[(c["modelo"] == k["modelo"]) & (c["variante"] == k["variante"])
                              & (c["protocolo"] == k["protocolo"])])
            if sub.empty:
                continue
            ax.plot(sub["area_libre_perdida"],
                    np.clip(1.0 - sub["recall"], suelo, 1.0), marker="o",
                    markersize=4.5, color=colores.de(k["modelo"]),
                    ls="-" if k["variante"] == "directo" else "--",
                    markeredgecolor="white", markeredgewidth=0.8,
                    label=f"{etiqueta(k['modelo'], k['variante'])} ({k['protocolo']})")
        for r in config["mdp"]["recall_objetivo"]:
            ax.axhline(1.0 - r, color=TINTA2, lw=0.8, ls=":")
            ax.text(1.085, 1.0 - r, f"recall {pct(r, 1)}", fontsize=7.5,
                    color=TINTA2, va="bottom", ha="right")
        ax.scatter([1], [suelo], marker="x", color=TINTA, s=45, zorder=5,
                   clip_on=False)
        ax.annotate("todo es obstáculo", (1, suelo), xytext=(-8, 7),
                    textcoords="offset points", ha="right", fontsize=8, color=TINTA2)
        ax.set_yscale("log")
        ax.set_ylim(suelo * 0.8, 1.0)      # abajo = menos obstáculos escapados
        ax.set_xlim(-0.02, 1.09)
        ax.yaxis.set_major_locator(FixedLocator([1, 0.1, 0.01, 0.001, 0.0001]))
        ax.yaxis.set_major_formatter(FuncFormatter(
            lambda v, _: (f"{100 * v:g} %" + (" o menos" if v <= suelo else "")).replace(".", ",")))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.0f} %"))
        ax.minorticks_off()
        umbral = (f"pendiente > {g_(config['mdp']['umbral'])}°" if crit == "pendiente"
                  else f"MDSn > {g_(config['mdp']['altura'])} m")
        ax.set_title(f"Criterio de {crit} ({umbral})")
        ax.set_xlabel("Área libre perdida (falsos obstáculos / área realmente libre)")
        ax.set_ylabel("Obstáculos reales que se escapan (escala log.)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8)
    fig.suptitle(f"MDP conservador: lo que cuesta no dejar escapar obstáculos "
                 f"(celda de {g_(config['mdp']['celda_m'])} m, tolerancia de "
                 f"{g_(config['mdp']['tolerancia_m'])} m, test). Mejor: abajo a la izquierda",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    return _guardar(fig, "mdp_recall_vs_area.png", plt)


def fig_fallos(plt, colores: Colores, orden_modelos: list) -> str | None:
    d = _leer("fallos_por_altura.csv")
    if d.empty:
        return None
    d = d[d["criterio"] == "pendiente"]
    if d.empty:
        return None
    d = d.assign(altura=d["altura"].str.replace(".", ",", regex=False))
    cats = d.sort_values("orden")["altura"].unique().tolist()
    claves = d[["modelo", "variante", "protocolo"]].drop_duplicates()
    claves["o"] = [orden_modelos.index(m) if m in orden_modelos else 99
                   for m in claves["modelo"]]
    principal = claves.sort_values(["o", "protocolo"]).drop_duplicates(["modelo", "variante"])
    series = []
    for _, k in principal.head(4).iterrows():
        sub = d[(d["modelo"] == k["modelo"]) & (d["variante"] == k["variante"]) &
                (d["protocolo"] == k["protocolo"])].set_index("altura")
        series.append((f"{etiqueta(k['modelo'], k['variante'])} ({k['protocolo']})",
                       [100 * sub["frac_no_detectada"].get(c, np.nan) for c in cats],
                       colores.de(k["modelo"]), k["variante"] != "directo"))
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    _barras_agrupadas(ax, cats, series, colores)
    ax.set_ylabel("Obstáculos reales no detectados (%)")
    _coma(ax, "y")
    ax.set_xlabel("Altura real del obstáculo (MDSn de la celda)")
    ax.set_title("Criterio de pendiente: qué altura tienen los obstáculos que se escapan")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    return _guardar(fig, "fallos_por_altura.png", plt)


def fig_brecha(plt, config: dict) -> str | None:
    d = _leer("criterio_pendiente_vs_altura.csv")
    if d.empty:
        return None
    d = d[(d["zona"] == "todas") &
          (np.isclose(d["umbral_altura"], config["mdp"]["altura"])) &
          (np.isclose(d["tolerancia_m"], config["mdp"]["tolerancia_m"]))]
    if d.empty:
        return None
    umbrales = sorted(d["umbral_pendiente"].unique())
    series = []
    for j, celda in enumerate(sorted(d["celda_m"].unique())):
        sub = d[d["celda_m"] == celda].set_index("umbral_pendiente")
        series.append((f"celda de {g_(celda)} m",
                       [100 * sub["frac_altura_no_vista_por_pendiente"].get(u, np.nan)
                        for u in umbrales], RAMPA_AZUL[3 + 2 * j] if 3 + 2 * j < 8 else RAMPA_AZUL[-1]))
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    _barras_agrupadas(ax, [f"{g_(u)}°" for u in umbrales], series, None)
    ax.set_xlabel("Umbral de pendiente")
    ax.set_ylabel(f"Obstáculos de más de {g_(config['mdp']['altura'])} m\nque la pendiente no ve (%)")
    _coma(ax, "y")
    ax.set_title("Solo LiDAR: lo que se pierde por filtrar con pendiente en vez de altura")
    ax.legend(loc="upper left")
    return _guardar(fig, "criterio_pendiente_vs_altura.png", plt)


# =============================================================================
# PANELES VISUALES
# =============================================================================


def _alinear_para_panel(ev, ctx, modelo: str, variante: str, tarea: str,
                        modelos: dict, calib: pd.DataFrame):
    """Predicción en metros sobre la rejilla del parche. Devuelve (yh, protocolo)."""
    t = ctx.tarea(tarea)
    if t is None:
        return None
    y, v, centrada = t
    if modelo in ev.SISTEMAS:
        partes = ev.SISTEMAS[modelo]
        rutas = [bc.ruta_prediccion(partes[k], ctx.id) for k in ("mdt", "mdsn")]
        if not all(r.exists() for r in rutas):
            return None
        s, salida = sum(bc.cargar_prediccion(r) for r in rutas), "sistema"
    else:
        ruta = bc.ruta_prediccion(modelo, ctx.id)
        if modelo not in modelos or not ruta.exists():
            return None
        salida = modelos[modelo]["salida"]
        s = bc.cargar_prediccion(ruta) * np.float32(bc.SIGNO[salida])
    ventana = 20.0
    if len(calib):
        c = calib[(calib["modelo"] == modelo) & (calib["tarea"] == tarea) &
                  (calib["variante"] == variante) &
                  (calib["gsd_bin"].astype(float) == float(ctx.gsd_bin))]
        if len(c):
            ventana = float(c["ventana_m"].iloc[0])
    p = ev._senal(s, variante, ventana, ctx.gsd)
    m = v & np.isfinite(p)
    if int(m.sum()) < 50:
        return None
    if centrada:
        p, yref = ev._centrar(p, y, m)
    else:
        yref = y
    if salida in ("altura_m", "mdt_m", "sistema") or (
            salida == "mds_m" and variante == "directo"):
        return p, "P0", m
    if centrada:
        a, _ = bc.ajuste_escala(p[m], yref[m], no_negativo=True)
        return np.float32(a) * p, "P2", m
    a, b, _ = bc.ajuste_afin(p[m], yref[m], no_negativo=True)
    return np.maximum(np.float32(a) * p + np.float32(b), 0), "P2", m


def paneles(plt, ev, df_test: pd.DataFrame, dfp: pd.DataFrame, top: dict,
            refs: dict, modelos: dict, config: dict) -> list[str]:
    from matplotlib.colors import LinearSegmentedColormap
    from PIL import Image
    calib = _leer("calibracion.csv")
    cmap = LinearSegmentedColormap.from_list("azul", RAMPA_AZUL)
    cmap.set_bad("#efefef")
    rng = random.Random(SEMILLA)
    salida = []
    destino = bc.dir_informe() / "paneles"
    destino.mkdir(parents=True, exist_ok=True)
    celdas = ev._celdas_validas
    zonas = sorted(df_test["zona"].unique())[:MAX_ZONAS_PANEL]
    for zona in zonas:
        dz = df_test[df_test["zona"] == zona]
        dz = dz[dz["gsd"] == dz["gsd"].min()]           # el GSD más fino de la zona
        ids = list(dz["id"])
        if not ids:
            continue
        elegidos = rng.sample(ids, min(PANELES_POR_ZONA, len(ids)))
        ref = refs.get("mdsn")
        if ref:
            e = dfp[(dfp["tarea"] == "mdsn") & (dfp["modelo"] == ref[0]) &
                    (dfp["variante"] == ref[1]) & (dfp["protocolo"] == ref[2]) &
                    dfp["id"].isin(ids)].copy()
            if len(e):
                e["mae"] = e["sae"] / e["n"].clip(lower=1)
                e = e.sort_values("mae")
                for extra in (e["id"].iloc[0], e["id"].iloc[-1]):
                    if extra not in elegidos:
                        elegidos.append(extra)
        filas = dz[dz["id"].isin(elegidos)].to_dict("records")
        for tipo, tarea in (("mdsn", "mdsn"), ("pendiente", "mds")):
            preds = top.get(tarea)
            if preds is None or preds.empty:
                continue
            preds = preds.head(N_MODELOS_PANEL)
            ncol = 2 + len(preds)
            fig, ejes = plt.subplots(len(filas), ncol, squeeze=False,
                                     figsize=(2.25 * ncol, 2.4 * len(filas) + 0.5))
            hay = False
            for i, fila in enumerate(filas):
                ctx = ev.Contexto(fila)
                with Image.open(fila["imagen"]) as im:
                    rgb = np.asarray(im.convert("RGB"))
                for ax in ejes[i]:
                    ax.set_xticks([])
                    ax.set_yticks([])
                    ax.grid(False)
                    for s in ax.spines.values():
                        s.set_visible(False)
                ejes[i, 0].imshow(rgb)
                ejes[i, 0].set_ylabel(f"{fila['id']}\nGSD {g_(fila['gsd'])} m",
                                      fontsize=7, color=TINTA2)
                t = ctx.tarea(tarea)
                if t is None:
                    continue
                if tipo == "mdsn":
                    ref_img = np.where(t[1], t[0], np.nan)
                    vmax = max(2.0, float(np.nanpercentile(ref_img, 99.5)))
                    cel = None
                else:
                    validas = celdas(ctx.gsd, (config["mdp"]["celda_m"],)) or \
                        celdas(ctx.gsd, ev.CELDAS_PENDIENTE_M)
                    if not validas:
                        continue
                    cel = validas[0]
                    ref_img = ctx.referencia(*cel)["pend"]
                    vmax = 60.0
                ejes[i, 1].imshow(ref_img, cmap=cmap, vmin=0, vmax=vmax,
                                  interpolation="nearest")
                if i == 0:
                    ejes[i, 0].set_title("Ortofoto", fontsize=8.5)
                    ejes[i, 1].set_title("Referencia LiDAR", fontsize=8.5)
                for j, (_, f) in enumerate(preds.iterrows()):
                    r = _alinear_para_panel(ev, ctx, f["modelo"], f["variante"],
                                            tarea, modelos, calib)
                    ax = ejes[i, 2 + j]
                    if i == 0:
                        ax.set_title(etiqueta(f["modelo"], f["variante"]),
                                     fontsize=8.5)
                    if r is None:
                        continue
                    yh, proto, m = r
                    if tipo == "mdsn":
                        img = yh
                    else:
                        sup = bc.agregar_celdas(yh, m, cel[1], "max")
                        img = bc.pendiente_horn(sup, cel[2], ev.MIN_VECINAS_PENDIENTE)
                    ax.imshow(img, cmap=cmap, vmin=0, vmax=vmax,
                              interpolation="nearest")
                    ax.set_xlabel(f"{proto}", fontsize=7.5, color=TINTA2)
                    hay = True
            if not hay:
                plt.close(fig)
                continue
            escala = ("MDSn · azul oscuro = más altura (de 0 al máximo de cada fila)"
                      if tipo == "mdsn" else
                      "pendiente de la superficie · azul oscuro = más pendiente "
                      f"(de 0 a 60°, celda de {g_(config['mdp']['celda_m'])} m)")
            fig.suptitle(
                f"{zona} · {escala} · gris = sin dato LiDAR\nP0 = salida cruda en "
                "metros; P2 = alineado con la etiqueta del propio parche (oráculo, "
                "favorece al modelo)", x=0.01, ha="left", fontsize=9,
                fontweight="bold")
            fig.tight_layout()
            nombre = f"{tipo}_{bc._id_seguro(zona)}.png"
            fig.savefig(destino / nombre, dpi=PPP, bbox_inches="tight")
            plt.close(fig)
            salida.append(f"paneles/{nombre}")
    return salida


# =============================================================================
# INTERPRETACIÓN
# =============================================================================


def _desc(f) -> str:
    return f"`{etiqueta(f['modelo'], f['variante'])}` ({f['protocolo']})"


def _ic(f, a="hab_ic_inf", b="hab_ic_sup", dec=2) -> str:
    if a in f.index and np.isfinite(f.get(a, np.nan)):
        return f" (IC 95 %: {num(f[a], dec)} a {num(f[b], dec)})"
    return ""


def interpretar_tarea(tarea: str, ranking: pd.DataFrame, resumen: pd.DataFrame,
                      refs: dict, modelos: dict, config: dict) -> tuple[list, list]:
    """Devuelve (frases para la sección, frases para el resumen ejecutivo)."""
    f, clave = [], []
    reales = ranking[ranking["tipo"] == "real"]
    if reales.empty:
        return ["No hay modelos reales evaluados en esta tarea."], []
    mejor = reales.iloc[0]
    f.append(f"**Mejor modelo:** {_desc(mejor)}, con habilidad "
             f"{num(mejor['habilidad_mae'])}{_ic(mejor)} y MAE de "
             f"{num(mejor['mae'])} m (habilidad en RMSE: "
             f"{num(mejor['habilidad_rmse'])}).")
    salida_de = lambda m: modelos.get(m, {}).get("salida", "sistema")  # noqa: E731
    es_ft = lambda m: str(m).startswith("finetuning")                  # noqa: E731
    genericos = reales[[salida_de(m) in ("disparidad", "profundidad")
                        for m in reales["modelo"]]]
    dosel = reales[[salida_de(m) == "altura_m" and not es_ft(m)
                    for m in reales["modelo"]]]
    propios = reales[[es_ft(m) for m in reales["modelo"]]]

    # --- ¿Quién supera a la línea base? ---
    ic_inf = reales["hab_ic_inf"] if "hab_ic_inf" in reales else pd.Series(
        np.nan, index=reales.index)
    claro = (reales["habilidad_mae"] >= 0.05) & ~(ic_inf <= 0)
    supera = reales[claro]
    dudoso = reales[(reales["habilidad_mae"] > 0) & ~claro]
    no = reales[reales["habilidad_mae"] <= 0]
    estructura = (no["estructura_P2"] if "estructura_P2" in no
                  else no["habilidad_oraculo_P2"])
    solo_oraculo = no[estructura > 0.05]
    nada = no[~(estructura > 0.05)]
    lista = lambda d: ", ".join(_desc(r) for _, r in d.iterrows()) or "ninguno"  # noqa: E731
    f.append(f"**Superan a la línea base trivial** ({len(supera)} de {len(reales)}): "
             f"{lista(supera)}.")
    if len(dudoso):
        f.append(f"Con habilidad positiva pero marginal (menos de 0,05) o con un "
                 f"intervalo que incluye el cero, no concluyente: {lista(dudoso)}.")
    if len(solo_oraculo):
        f.append(f"**Captan estructura pero no escala:** {lista(solo_oraculo)} "
                 "quedan por debajo de la línea base una vez calibrados, pero con "
                 "el oráculo por parche mejoran a la constante óptima (columna "
                 "`estructura_P2` del ranking). No son desplegables tal cual, pero "
                 "su señal existe: es lo que un ajuste fino aprovecharía.")
    if len(nada):
        f.append(f"**Sin señal útil ni con oráculo:** {lista(nada)}.")
    solo_rmse = reales[(reales["habilidad_mae"] <= 0) & (reales["habilidad_rmse"] > 0.05)]
    if len(solo_rmse) and tarea == "mdsn":
        f.append(f"Aviso de lectura: {lista(solo_rmse)} mejoran el RMSE pero no el "
                 "MAE. Es el patrón de una predicción difusa: acierta en promedio "
                 "donde hay árboles y ensucia el suelo, que es la mayoría de los "
                 "píxeles.")

    # --- Fine-tuning frente al resto ---
    if len(propios):
        ft = propios.iloc[0]
        for nombre, grupo in (("mejor modelo de profundidad sin entrenar", genericos),
                              ("mejor modelo de dosel", dosel)):
            if grupo.empty:
                continue
            r = grupo.iloc[0]
            dif = r["mae"] - ft["mae"]
            txt = (f"**Fine-tuning frente al {nombre}** ({_desc(r)}): MAE de "
                   f"{num(ft['mae'])} m frente a {num(r['mae'])} m")
            if "dif_ic_inf" in r.index and np.isfinite(r.get("dif_ic_inf", np.nan)) \
                    and refs.get(tarea, [""])[0] == ft["modelo"]:
                concl = ("diferencia clara" if r["dif_ic_inf"] > 0 or r["dif_ic_sup"] < 0
                         else "diferencia NO distinguible de cero")
                txt += (f"; diferencia pareada (su MAE menos el del fine-tuning) de "
                        f"{num(r['dif_mae_vs_ref'], signo=True)} m "
                        f"(IC 95 %: {num(r['dif_ic_inf'], signo=True)} a "
                        f"{num(r['dif_ic_sup'], signo=True)}), {concl}")
            txt += "."
            if dif < 0:
                txt += (" **El fine-tuning pierde.** Antes de darlo por malo, "
                        "comprueba la carga del checkpoint y las unidades de salida.")
            f.append(txt)
        clave.append(f"{NOMBRE_TAREA[tarea]}: el fine-tuning alcanza habilidad "
                     f"{num(ft['habilidad_mae'])} (MAE {num(ft['mae'])} m)"
                     + (f"; el mejor modelo sin entrenar se queda en "
                        f"{num(genericos.iloc[0]['habilidad_mae'])}" if len(genericos) else "")
                     + (f" y el mejor de dosel en {num(dosel.iloc[0]['habilidad_mae'])}"
                        if len(dosel) else "") + ".")
        if ft["habilidad_oraculo_P2"] - ft["habilidad_mae"] > 0.08:
            f.append(f"El fine-tuning mejora de {num(ft['habilidad_mae'])} a "
                     f"{num(ft['habilidad_oraculo_P2'])} al realinearlo por parche: "
                     "tiene un problema de escala o de sesgo que se puede corregir "
                     f"(sesgo medio {num(ft['sesgo'], signo=True)} m).")
    else:
        f.append("Aún no hay fine-tuning en la caché: esta sección solo compara "
                 "modelos sin entrenar entre sí.")
        clave.append(f"{NOMBRE_TAREA[tarea]}: sin fine-tuning todavía; el mejor "
                     f"modelo es {_desc(mejor)} con habilidad "
                     f"{num(mejor['habilidad_mae'])}.")

    # --- Diagnósticos de los genéricos ---
    if len(genericos):
        g_dir = genericos[genericos["variante"] == "directo"]
        signo = g_dir[g_dir["tasa_signo_equivocado"] > 0.30]
        if len(signo):
            f.append("**Signo inestable:** " + ", ".join(
                f"`{r['modelo']}` ({pct(r['tasa_signo_equivocado'])} de los parches)"
                for _, r in signo.iterrows()) +
                " ordenan las alturas al revés en esa fracción de parches. No "
                "tienen una noción estable de arriba y abajo en vista nadir.")
        if "var_plano_mediana" in g_dir:
            plano = g_dir[g_dir["var_plano_mediana"] > 0.5]
            if len(plano):
                f.append("**Plano inclinado:** en " + ", ".join(
                    f"`{r['modelo']}` ({pct(r['var_plano_mediana'])})"
                    for _, r in plano.iterrows()) +
                    " más de la mitad de la varianza de la salida es un plano. "
                    "El modelo interpreta la ortofoto como un suelo en perspectiva.")
        if tarea == "mdsn":
            for m in genericos["modelo"].unique():
                d = genericos[(genericos["modelo"] == m) & (genericos["variante"] == "directo")]
                t = genericos[(genericos["modelo"] == m) & (genericos["variante"] == "tophat")]
                if len(d) and len(t) and m == genericos.iloc[0]["modelo"]:
                    f.append(f"Separación morfológica en `{m}`: habilidad "
                             f"{num(d.iloc[0]['habilidad_mae'])} directa frente a "
                             f"{num(t.iloc[0]['habilidad_mae'])} con top-hat "
                             f"(oráculo: {num(d.iloc[0]['habilidad_oraculo_P2'])} "
                             f"frente a {num(t.iloc[0]['habilidad_oraculo_P2'])}).")

    # --- Suelo de error por desregistro ---
    desp = ranking[ranking["modelo"].astype(str).str.startswith("etiqueta_desplazada")]
    if len(desp):
        txt = "; ".join(f"{r['modelo'].split('_')[-1].replace('m', ' m')}: MAE "
                        f"{num(r['mae'])} m" for _, r in desp.sort_values("mae").iterrows())
        f.append(f"**Suelo de error por desregistro** (la propia etiqueta "
                 f"desplazada): {txt}. Es lo que puntuaría un modelo perfecto con "
                 "ese desplazamiento.")
        if mejor["mae"] < 1.25 * desp["mae"].min():
            f.append("El mejor modelo ya está cerca de ese suelo: con estas "
                     "etiquetas, mejoras adicionales a nivel de píxel no serán "
                     "medibles. Fíate de las métricas por bloque y por parche.")
    if tarea == "mdsn" and "mae_bloque_2m" in mejor.index:
        f.append(f"Para {_desc(mejor)}, el error por píxel es {num(mejor['mae'])} m; "
                 f"por bloque de 2 m, {num(mejor.get('mae_bloque_2m', np.nan))} m; "
                 f"por bloque de 5 m, {num(mejor.get('mae_bloque_5m', np.nan))} m. "
                 f"A nivel de parche: error de {num(mejor.get('mae_altura_media', np.nan))} m "
                 f"en la altura media y de {pct(mejor.get('mae_cubierta', np.nan), 1)} "
                 "en la fracción de cubierta arbolada"
                 + (f"; R² del p95 entre parches {num(mejor.get('r2_p95_entre_parches', np.nan))}"
                    if "r2_p95_entre_parches" in mejor.index else "") + ".")

    # --- Estratos del mejor modelo ---
    def estrato(tipo):
        return resumen[(resumen["tarea"] == tarea) & (resumen["estrato_tipo"] == tipo) &
                       (resumen["modelo"] == mejor["modelo"]) &
                       (resumen["variante"] == mejor["variante"]) &
                       (resumen["protocolo"] == mejor["protocolo"])]
    minimo = config.get("min_parches_estrato", 20)
    g = estrato("gsd")
    if len(g) > 1:
        g = g.assign(x=g["estrato"].astype(float)).sort_values("x")
        partes = [f"{g_(r['x'])} m: {num(r['mae'])} m (n={int(r['n_parches'])}"
                  + (", **muestra escasa**" if r["n_parches"] < minimo else "") + ")"
                  for _, r in g.iterrows()]
        f.append(f"**Por GSD** ({_desc(mejor)}): " + "; ".join(partes) + ".")
    z = estrato("zona")
    if len(z) > 1:
        z = z.sort_values("habilidad_mae")
        f.append(f"**Por zona** ({_desc(mejor)}): peor en `{z.iloc[0]['estrato']}` "
                 f"(habilidad {num(z.iloc[0]['habilidad_mae'])}), mejor en "
                 f"`{z.iloc[-1]['estrato']}` ({num(z.iloc[-1]['habilidad_mae'])}). "
                 "Con un sitio por bioma, esta diferencia mezcla bioma, vuelo, fecha "
                 "y año de la ortofoto: no la atribuyas al bioma.")
    if tarea in ("mdt", "mds"):
        r = estrato("relieve")
        if len(r):
            orden = {n: i for i, n in enumerate(config["nombres_relieve"])}
            r = r.assign(o=r["estrato"].map(orden)).sort_values("o")
            f.append("**Por relieve del parche** (desviación típica): " + "; ".join(
                f"{x['estrato']}: habilidad {num(x['habilidad_rmse'])} en RMSE "
                f"(n={int(x['n_parches'])})" for _, x in r.iterrows()) + ".")
            if any(r["estrato"] == config["nombres_relieve"][0]):
                f.append("En parches casi llanos la habilidad es un cociente sobre "
                         "un relieve casi nulo: un valor bajo o negativo ahí no es "
                         "un fallo del modelo, es que no hay nada que predecir.")
    if tarea == "mdt" and "ganancia_dosel" in mejor.index:
        f.append(f"Bajo arbolado (MDSn > 2 m) la habilidad en RMSE es "
                 f"{num(mejor.get('ganancia_dosel', np.nan))}; en abierto, "
                 f"{num(mejor.get('ganancia_abierto', np.nan))}. Ojo: bajo dosel solo "
                 "se evalúa donde el láser llegó al suelo, es decir, en los claros.")
        if "corr_residuo_plano" in mejor.index:
            f.append(f"Correlación con el terreno tras quitar el plano medio: "
                     f"{num(mejor.get('corr_residuo_plano', np.nan))}. Cerca de 0 "
                     "significa que el modelo solo acierta la inclinación general.")
        op = ranking[ranking["modelo"] == "oraculo_plano"]
        if len(op):
            f.append(f"Un simple plano inclinado ajustado con la etiqueta alcanza "
                     f"habilidad {num(op.iloc[0]['habilidad_mae'])}: es la parte del "
                     "relieve que es pura inclinación a la escala del parche.")
    if tarea == "mdt" and len(genericos):
        f.append("Recordatorio: una red de profundidad ve superficie, no terreno. "
                 "Que los modelos sin entrenar fallen aquí es cierto por "
                 "construcción; el dato útil es cuánto, no si fallan.")
    return f, clave


def interpretar_alturas(top: pd.DataFrame, config: dict) -> list[str]:
    d = _leer("mdsn_por_altura.csv")
    if d.empty or top.empty:
        return []
    m = top.iloc[0]
    sub = d[(d["modelo"] == m["modelo"]) & (d["variante"] == m["variante"]) &
            (d["protocolo"] == m["protocolo"])].sort_values("orden")
    if sub.empty:
        return []
    frases = ["**Por estrato de altura** (" + _desc(m) + "): " + "; ".join(
        f"{r['estrato_altura']}: MAE {num(r['mae'])} m, sesgo {num(r['sesgo'], signo=True)} m"
        for _, r in sub.iterrows()) + "."]
    alto = sub.iloc[-1]
    if np.isfinite(alto["sesgo"]) and alto["sesgo"] < -1.0:
        frases.append(f"Infraestima el arbolado alto en {num(-alto['sesgo'])} m de "
                      "media. Para filtrar obstáculos no importa (sigue siendo un "
                      "obstáculo); para estimar altura, sí.")
    suelo = sub.iloc[0]
    if np.isfinite(suelo["sesgo"]) and suelo["sesgo"] > 0.3:
        frases.append(f"Inventa {num(suelo['sesgo'])} m de altura media sobre suelo "
                      "desnudo. Esto se traduce directamente en falsos obstáculos.")
    return frases


def interpretar_obstaculos(config: dict, refs: dict) -> tuple[list, list, dict]:
    f, clave, tablas = [], [], {}
    mdp = config["mdp"]
    br = _leer("criterio_pendiente_vs_altura.csv")
    if len(br):
        b = br[(br["zona"] == "todas") & np.isclose(br["celda_m"], mdp["celda_m"]) &
               np.isclose(br["umbral_pendiente"], mdp["umbral"]) &
               np.isclose(br["umbral_altura"], mdp["altura"]) &
               np.isclose(br["tolerancia_m"], mdp["tolerancia_m"])]
        if len(b):
            b = b.iloc[0]
            v = b["frac_altura_no_vista_por_pendiente"]
            juicio = ("El criterio de pendiente es casi equivalente al de altura "
                      "con estos datos." if v < 0.02 else
                      "Es una pérdida apreciable: valora filtrar por altura además "
                      "de por pendiente." if v < 0.10 else
                      "Es una pérdida grande: la pendiente sola no sirve como "
                      "filtro de obstáculos; usa la altura.")
            f.append(f"**Solo con LiDAR, sin ningún modelo:** el {pct(v, 1)} de las "
                     f"celdas con obstáculo de más de {g_(mdp['altura'])} m no tiene "
                     f"cerca ninguna celda con pendiente superior a {g_(mdp['umbral'])}° "
                     f"(celda de {g_(mdp['celda_m'])} m, tolerancia de "
                     f"{g_(mdp['tolerancia_m'])} m). {juicio} En la referencia, el "
                     f"{pct(b['frac_obstaculo_por_pendiente'])} del área es obstáculo "
                     f"por pendiente y el {pct(b['frac_obstaculo_por_altura'])} por altura.")
            clave.append(f"Filtrar por pendiente en vez de por altura deja sin ver "
                         f"el {pct(v, 1)} de los obstáculos reales, antes de "
                         "meter ningún modelo.")
            peor = br[(br["zona"] == "todas") & np.isclose(br["umbral_altura"], mdp["altura"]) &
                      np.isclose(br["tolerancia_m"], mdp["tolerancia_m"])]
            peor = peor.sort_values("frac_altura_no_vista_por_pendiente").iloc[-1]
            if peor["frac_altura_no_vista_por_pendiente"] > 2 * max(v, 0.01):
                f.append(f"La pérdida depende mucho de la escala: con celda de "
                         f"{g_(peor['celda_m'])} m y umbral de {g_(peor['umbral_pendiente'])}° "
                         f"sube al {pct(peor['frac_altura_no_vista_por_pendiente'], 1)}.")
    ob = _leer("obstaculos.csv")
    if len(ob):
        for crit, umbral in (("pendiente", mdp["umbral"]), ("altura", mdp["altura"])):
            o = ob[(ob["estrato_tipo"] == "global") & (ob["criterio"] == crit) &
                   np.isclose(ob["celda_m"], mdp["celda_m"]) &
                   np.isclose(ob["umbral"], umbral) &
                   np.isclose(ob["tolerancia_m"], mdp["tolerancia_m"])]
            if o.empty:
                continue
            o = o.sort_values("f1", ascending=False)
            tablas[f"deteccion_{crit}"] = o
            m = o.iloc[0]
            f.append(f"**Detección por {crit}** (umbral {g_(umbral)}"
                     f"{'°' if crit == 'pendiente' else ' m'}, sin calibrar el "
                     f"umbral): el mejor F1 es de {_desc(m)}, con recall "
                     f"{pct(m['recall'], 1)}, precisión {pct(m['precision'], 1)} y "
                     f"{pct(m['area_libre_perdida'], 1)} de área libre perdida.")
    sev = _leer("severidad_pendiente.csv")
    if len(sev):
        s = sev[np.isclose(sev["celda_m"], mdp["celda_m"])]
        ref = refs.get("mds")
        if ref and len(s):
            r = s[(s["modelo"] == ref[0]) & (s["variante"] == ref[1]) &
                  (s["protocolo"] == ref[2])]
            if len(r):
                r = r.iloc[0]
                f.append(f"**Severidad** de `{ref[0]}` ({ref[2]}): la pendiente "
                         f"predicha es menor que la real en el "
                         f"{pct(r['frac_pendiente_menor_que_real'])} de las celdas "
                         f"(el lado peligroso), mayor en el "
                         f"{pct(r['frac_pendiente_mayor_que_real'])} y coincide "
                         f"(±{g_(config['margen_severidad'])}°) en el "
                         f"{pct(r['frac_dentro_del_margen'])}. Sesgo medio: "
                         f"{num(r['sesgo_grados'], 1, signo=True)}°.")
    el = _leer("mdp_conservador.csv")
    if len(el):
        tablas["mdp"] = el
        for crit in ("pendiente", "altura"):
            e = el[el["criterio"] == crit]
            if e.empty:
                continue
            for objetivo in sorted(e["recall_objetivo"].unique()):
                eo = e[np.isclose(e["recall_objetivo"], objetivo)].sort_values(
                    "area_libre_conservada_test", ascending=False)
                ok = eo[eo["cumple_en_test"]]
                if ok.empty:
                    f.append(f"**MDP conservador por {crit}, recall objetivo "
                             f"{pct(objetivo, 1)}:** ningún modelo lo cumple en test. "
                             f"El que más se acerca es {_desc(eo.iloc[0])} con "
                             f"{pct(eo.iloc[0]['recall_test'], 2)}.")
                    continue
                m = ok.iloc[0]
                util = ("Punto de operación utilizable." if m["area_libre_conservada_test"] > 0.5
                        else "El precio es alto." if m["area_libre_conservada_test"] > 0.2
                        else "**Sin punto de operación útil:** para no dejar escapar "
                             "obstáculos hay que marcar casi todo como obstáculo.")
                f.append(f"**MDP conservador por {crit}, recall objetivo "
                         f"{pct(objetivo, 1)}:** el mejor es {_desc(m)}, que en test "
                         f"obtiene recall {pct(m['recall_test'], 2)} conservando el "
                         f"{pct(m['area_libre_conservada_test'])} del área libre. {util}")
                if abs(objetivo - 0.99) < 1e-9:
                    clave.append(f"MDP conservador por {crit} al 99 % de recall: "
                                 f"{_desc(m)} conserva el "
                                 f"{pct(m['area_libre_conservada_test'])} del área libre.")
            fallan = e[~e["cumple_en_test"] & e["alcanzable_en_calibracion"]]
            if len(fallan):
                peor = fallan.assign(d=fallan["recall_objetivo"] - fallan["recall_test"]) \
                             .sort_values("d").iloc[-1]
                f.append(f"En {len(fallan)} de {len(e)} combinaciones de modelo y "
                         f"objetivo ({crit}), el recall calibrado no se mantuvo en "
                         f"test; el peor caso es {_desc(peor)}: objetivo "
                         f"{pct(peor['recall_objetivo'], 1)}, obtenido "
                         f"{pct(peor['recall_test'], 2)}. Es la medida de cuánto "
                         "puedes fiarte de una calibración hecha en otros sitios.")
    fa = _leer("fallos_por_altura.csv")
    ref = refs.get("mds")
    if len(fa) and ref:
        x = fa[(fa["criterio"] == "pendiente") & (fa["modelo"] == ref[0]) &
               (fa["variante"] == ref[1]) & (fa["protocolo"] == ref[2])].sort_values("orden")
        x = x[x["n_obstaculos"] > 0]
        if len(x) and x["n_no_detectados"].sum() > 0:
            bajos = x[x["orden"] <= 1]["n_no_detectados"].sum() / x["n_no_detectados"].sum()
            f.append(f"De los obstáculos que `{ref[0]}` no detecta por pendiente, el "
                     f"{pct(bajos)} mide menos de 1 m. "
                     + ("Lo que se escapa es sobre todo matorral bajo y microrrelieve."
                        if bajos > 0.6 else
                        "Se escapan también objetos altos: mira fallos_por_altura.csv."))
    return f, clave, tablas


# =============================================================================
# INFORME
# =============================================================================

_FMT = {
    "modelo": ("Modelo", str), "variante": ("Variante", str),
    "protocolo": ("Prot.", str),
    "habilidad_mae": ("Hab. MAE", lambda x: num(x)),
    "hab_ic": ("IC 95 %", str),
    "habilidad_oraculo_P2": ("Hab. P2", lambda x: num(x)),
    "habilidad_rmse": ("Hab. RMSE", lambda x: num(x)),
    "mae": ("MAE (m)", lambda x: num(x)), "rmse": ("RMSE (m)", lambda x: num(x)),
    "sesgo": ("Sesgo (m)", lambda x: num(x, signo=True)),
    "spearman_mediana": ("Spearman", lambda x: num(x)),
    "tasa_signo_equivocado": ("Signo mal", lambda x: pct(x)),
    "n_parches": ("Parches", lambda x: str(int(x)) if np.isfinite(x) else "–"),
}


def _tabla_ranking(r: pd.DataFrame) -> str:
    r = r.head(N_FILAS_TABLA).copy()
    if "habilidad_oraculo_P2" in r:
        r["habilidad_oraculo_P2"] = [v if es_real(m) else np.nan for m, v in
                                     zip(r["modelo"], r["habilidad_oraculo_P2"])]
    r["modelo"] = [m + ("" if es_real(m) else " *(ref.)*") for m in r["modelo"]]
    if "hab_ic_inf" in r:
        r["hab_ic"] = [f"{num(a)} a {num(b)}" if np.isfinite(a) else "–"
                       for a, b in zip(r["hab_ic_inf"], r["hab_ic_sup"])]
    else:
        r["hab_ic"] = "–"
    cols = ["modelo", "variante", "protocolo", "habilidad_mae", "hab_ic",
            "habilidad_oraculo_P2", "habilidad_rmse", "mae", "rmse", "sesgo",
            "spearman_mediana", "tasa_signo_equivocado", "n_parches"]
    return tabla_md(r, {c: _FMT[c] for c in cols if c in r.columns})


def interpretar_ajuste(rankings: dict, resumen: pd.DataFrame, config: dict) -> list[str]:
    """Qué aporta el fine-tuning: frente al mismo modelo sin ajustar, la red
    de superficie directa frente a la suma de dos, y el efecto de que el
    fine-tuning haya visto las imágenes de test que tocan entrenamiento."""
    f = []
    propios_de = {"mdsn": ["finetuning_mdsn"], "mdt": ["finetuning_mdt"],
                  "mds": ["finetuning_mds", "finetuning_suma"]}

    def fila(tarea, modelo):
        r = rankings.get(tarea)
        if r is None:
            return None
        g = r[(r["modelo"] == modelo) & (r["tipo"] == "real")]
        return g.sort_values("habilidad_mae", ascending=False).iloc[0] if len(g) else None

    for tarea in ("mdsn", "mds", "mdt"):
        crudo = fila(tarea, "dav2_large")
        for modelo in propios_de[tarea]:
            ft = fila(tarea, modelo)
            if ft is None:
                continue
            if crudo is None:
                f.append(f"**{NOMBRE_TAREA[tarea]}:** {_desc(ft)} tiene habilidad "
                         f"{num(ft['habilidad_mae'])}, pero `dav2_large` sin ajustar "
                         "no está evaluado en esta tarea: no se puede medir la "
                         "ganancia del ajuste.")
                continue
            if modelo == "finetuning_suma":
                f.append(f"**{NOMBRE_TAREA[tarea]}, sumando las redes de MDT y de "
                         f"MDSn:** habilidad {num(ft['habilidad_mae'])} ({_desc(ft)}, "
                         f"MAE {num(ft['mae'])} m), frente a "
                         f"{num(crudo['habilidad_mae'])} del modelo sin ajustar.")
                continue
            f.append(f"**{NOMBRE_TAREA[tarea]}:** el ajuste lleva a Depth Anything "
                     f"V2 Large de una habilidad de {num(crudo['habilidad_mae'])} "
                     f"({_desc(crudo)}, MAE {num(crudo['mae'])} m) a "
                     f"{num(ft['habilidad_mae'])} ({_desc(ft)}, MAE {num(ft['mae'])} m). "
                     "Es el mismo fichero de pesos antes y después de entrenar, así "
                     "que la diferencia es lo que aporta el ajuste.")
    directa, suma = fila("mds", "finetuning_mds"), fila("mds", "finetuning_suma")
    if directa is not None and suma is not None:
        gana = "la red de superficie directa" if directa["mae"] < suma["mae"] \
            else "la suma de las redes de MDT y MDSn"
        f.append(f"**Una red o dos para la superficie:** la red entrenada con el MDS "
                 f"tiene un MAE de {num(directa['mae'])} m y la suma MDT + MDSn, de "
                 f"{num(suma['mae'])} m. Gana {gana}"
                 + (" por menos de un 5 %: no es una diferencia que decida nada."
                    if abs(directa["mae"] - suma["mae"]) < 0.05 * max(suma["mae"], 1e-9)
                    else "."))
    # Efecto de haber visto la imagen: solo tiene sentido con partición por bloques.
    c = resumen[resumen["estrato_tipo"] == "contacto_entrenamiento"] \
        if "estrato_tipo" in resumen else pd.DataFrame()
    minimo = config.get("min_parches_estrato", 20)
    for tarea in ("mdsn", "mds", "mdt"):
        for modelo in propios_de[tarea][:1]:
            ft = fila(tarea, modelo)
            if ft is None or c.empty:
                continue
            g = c[(c["tarea"] == tarea) & (c["modelo"] == modelo) &
                  (c["variante"] == ft["variante"]) & (c["protocolo"] == ft["protocolo"])]
            g = g.set_index("estrato")
            if not {"sin_entrenamiento", "toca_entrenamiento"} <= set(g.index):
                continue
            a, b = g.loc["sin_entrenamiento"], g.loc["toca_entrenamiento"]
            f.append(f"**Parches de test que tocan entrenamiento ({tarea}):** "
                     f"`{modelo}` tiene habilidad {num(a['habilidad_mae'])} en los "
                     f"{int(a['n_parches'])} parches que no contienen píxeles de "
                     f"entrenamiento y {num(b['habilidad_mae'])} en los "
                     f"{int(b['n_parches'])} que sí. La primera cifra es la limpia"
                     + (" (**muestra escasa**)" if a["n_parches"] < minimo else "")
                     + "; si la segunda es claramente mayor, parte de la ventaja del "
                     "ajuste viene de haber visto esas imágenes al entrenar.")
    return f


def escribir_informe(config, rankings, resumen, figs, lista_paneles, modelos,
                     refs) -> Path:
    L: list[str] = []
    A = L.append
    inferencia = pd.DataFrame()
    f_inf = bc.dir_inferencia() / "inferencia.csv"
    if f_inf.exists():
        inferencia = pd.read_csv(f_inf)
    avisos = []
    for carpeta in (bc.dir_inferencia(), bc.dir_evaluacion()):
        f = carpeta / "avisos.txt"
        if f.exists():
            avisos += [x for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]

    secciones, ejecutivo = {}, []
    for tarea in ("mdsn", "mds", "mdt"):
        if tarea in rankings:
            frases, clave = interpretar_tarea(tarea, rankings[tarea], resumen, refs,
                                              modelos, config)
            secciones[tarea] = frases
            ejecutivo += clave
    f_obs, c_obs, tablas_obs = interpretar_obstaculos(config, refs)
    ejecutivo += c_obs

    A("# Informe del benchmark: profundidad monocular frente a fine-tuning sobre ortofotos PNOA")
    A("")
    A(f"Generado el {config['fecha']} · {config['n_test']} parches de test y "
      f"{config['n_val']} de validación · zonas: {', '.join(config['zonas'])} · "
      f"GSD: {', '.join(g_(g) for g in config['gsd'])} m · "
      f"{len(config['modelos'])} modelos en la caché.")
    A("")
    A("> El texto se genera con reglas fijas sobre las tablas de "
      "`resultados/02_evaluacion/`. Cada afirmación lleva su cifra. No sustituye "
      "a mirar las figuras y los paneles.")
    A("")
    A("## Resumen")
    A("")
    for c in ejecutivo or ["No hay resultados suficientes para un resumen."]:
        A(f"- {c}")
    A("")
    if avisos:
        A("## Avisos (léelos antes de fiarte de nada)")
        A("")
        for a in dict.fromkeys(avisos):
            A(f"- {a}")
        A("")
    A("## Cómo leer las cifras")
    A("")
    A("- **Habilidad** = 1 − error del modelo / error de la línea base trivial "
      "(predecir 0 m en MDSn; terreno plano en MDS y MDT). 1 es perfecto, 0 es "
      "no aportar nada, negativo es peor que no hacer nada.")
    A("- **P0** es la salida cruda en metros (solo modelos que la dan). **P1** "
      "es la calibrada en validación y congelada: lo que obtendrías al desplegar. "
      "**P2** usa la etiqueta del propio parche: cota superior, no desplegable.")
    A("- La alineación P1 y P2 minimiza el error cuadrático, así que la habilidad "
      "en RMSE es la que juzga a esos protocolos en su propio terreno. La "
      "habilidad en MAE es más exigente en MDSn, porque la mayoría de los "
      "píxeles son suelo y cualquier predicción difusa los ensucia. Se dan las dos.")
    A("- La columna *Prot.* indica el protocolo principal de cada modelo (P0 si "
      "da metros, P1 si no). *Hab. P2* es su techo con oráculo.")
    A("- *(ref.)* marca filas de referencia que no son modelos: la etiqueta "
      "desplazada (suelo de error por desregistro) y el plano inclinado óptimo.")
    A("- *Signo mal* es la fracción de parches en los que el modelo ordena las "
      "alturas al revés de lo que corresponde a su tipo de salida.")
    if not config["hay_validacion"]:
        A("- **Sin validación:** P1 y el MDP conservador se han calibrado dejando "
          "fuera la zona evaluada.")
    A("")

    for n, tarea in enumerate(("mdsn", "mds", "mdt"), start=1):
        if tarea not in rankings:
            continue
        A(f"## {n}. {NOMBRE_TAREA[tarea]}")
        A("")
        if f"habilidad_{tarea}" in figs:
            A(f"![Habilidad en {tarea}]({figs[f'habilidad_{tarea}']})")
            A("")
        A(_tabla_ranking(rankings[tarea]))
        A("")
        A(f"Tabla completa: `ranking_{tarea}.csv`.")
        A("")
        for fr in secciones[tarea]:
            A(f"- {fr}")
        if tarea == "mdsn":
            for fr in interpretar_alturas(
                    rankings[tarea][rankings[tarea]["tipo"] == "real"], config):
                A(f"- {fr}")
        A("")
        for clave in (f"error_por_gsd_{tarea}", f"habilidad_por_zona_{tarea}"):
            if clave in figs:
                A(f"![{clave}]({figs[clave]})")
                A("")
        if tarea == "mdsn":
            for clave in ("mdsn_por_altura", "real_vs_predicho"):
                if clave in figs:
                    A(f"![{clave}]({figs[clave]})")
                    A("")

    ajuste = interpretar_ajuste(rankings, resumen, config)
    if ajuste:
        A("## Qué aporta el ajuste fino")
        A("")
        for fr in ajuste:
            A(f"- {fr}")
        A("")

    A("## 4. Obstáculos y MDP conservador")
    A("")
    A("El objetivo operativo es no dar por transitable lo que no lo es. La cifra "
      "que manda es el **recall** (obstáculos reales detectados) y su precio, el "
      "**área libre perdida**. Un mapa que marque todo como obstáculo tiene "
      "recall 100 % y área libre 0 %: ese es el extremo contra el que se mide.")
    A("")
    if not f_obs:
        A("No hay resultados de obstáculos (hacen falta etiquetas de MDSn y, para "
          "el criterio de pendiente, también de MDT).")
    for fr in f_obs:
        A(f"- {fr}")
    A("")
    for crit in ("pendiente", "altura"):
        t = tablas_obs.get(f"deteccion_{crit}")
        if t is None:
            continue
        A(f"**Detección por {crit}, umbral sin calibrar** (ordenado por F1):")
        A("")
        A(tabla_md(t.head(N_FILAS_TABLA), {
            "modelo": ("Modelo", str), "variante": ("Variante", str),
            "protocolo": ("Prot.", str), "recall": ("Recall", lambda x: pct(x, 1)),
            "precision": ("Precisión", lambda x: pct(x, 1)),
            "f1": ("F1", lambda x: num(x)),
            "area_libre_perdida": ("Área libre perdida", lambda x: pct(x, 1))}))
        A("")
    t = tablas_obs.get("mdp")
    if t is not None:
        A("**MDP conservador** (parámetros elegidos en calibración, resultado en test):")
        A("")
        t = t.sort_values(["criterio", "recall_objetivo", "area_libre_conservada_test"],
                          ascending=[True, True, False])
        t = t.groupby(["criterio", "recall_objetivo"]).head(5)
        A(tabla_md(t, {
            "criterio": ("Criterio", str),
            "recall_objetivo": ("Objetivo", lambda x: pct(x, 1)),
            "modelo": ("Modelo", str), "variante": ("Variante", str),
            "protocolo": ("Prot.", str),
            "factor_umbral": ("Factor umbral", lambda x: num(x)),
            "dilatacion_m": ("Dilatación (m)", lambda x: num(x, 1)),
            "recall_test": ("Recall test", lambda x: pct(x, 2)),
            "area_libre_conservada_test": ("Área libre conservada", lambda x: pct(x)),
            "cumple_en_test": ("Cumple", lambda x: "sí" if x else "no")}))
        A("")
        A("*Factor umbral* multiplica el umbral nominal (0,6 = se marca obstáculo a "
          "partir del 60 % del umbral). *Dilatación* ensancha la máscara ese radio.")
        A("")
    for clave in ("mdp_recall_vs_area", "fallos_por_altura",
                  "criterio_pendiente_vs_altura"):
        if clave in figs:
            A(f"![{clave}]({figs[clave]})")
            A("")

    if lista_paneles:
        A("## 5. Paneles visuales")
        A("")
        A("Mismos parches para todos los modelos: dos al azar por zona (semilla "
          "fija) más el mejor y el peor del modelo de referencia. Los modelos de "
          "profundidad genérica aparecen alineados con P2, que les favorece.")
        A("")
        for p in lista_paneles:
            A(f"![{p}]({p})")
            A("")

    A("## 6. Qué no se puede concluir de este benchmark")
    A("")
    minimo = config.get("min_parches_estrato", 20)
    est = _leer("parches_por_estrato.csv")
    if len(est):
        pocos = est[est["n_parches"] < minimo]
        if len(pocos):
            A(f"- **Estratos con muestra escasa** (menos de {minimo} parches): "
              f"{len(pocos)} de {len(est)} combinaciones de zona y GSD. Todo lo que "
              "se diga de ellas tiene respaldo débil.")
    if config.get("modo_particion") == "bloques":
        A("- **Generalización a zonas nuevas.** El test es una esquina de cada "
          "zona, separada del entrenamiento por una banda de exclusión, dentro "
          "del mismo bloque de LiDAR. Mide si el ajuste funciona en un sitio no "
          "visto de un paisaje que sí ha visto; no mide qué pasa en un bioma "
          "nuevo. Para eso hace falta el modo `zonas` de m3 y del benchmark.")
        A("- **Ventaja del ajuste en los parches que tocan entrenamiento.** La "
          "partición es por píxel: el fine-tuning ha visto la imagen de esos "
          "parches, supervisado en otros píxeles. El estrato "
          "`contacto_entrenamiento` de `resumen.csv` lo separa.")
    A("- **Diferencias entre biomas.** Con un sitio por bioma, bioma, vuelo, "
      "fecha y año de ortofoto están confundidos.")
    A("- **Error absoluto de píxel a GSD fino.** Mezcla el error del modelo con "
      "el desplazamiento de copas (la ortofoto no es true-ortho), los cambios "
      "entre la fecha de la foto y la del LiDAR, y el ruido de la etiqueta. Las "
      "filas de etiqueta desplazada acotan ese suelo; no lo eliminan.")
    A("- **MDT en zonas llanas y bajo bosque denso.** En llano no hay señal que "
      "predecir; bajo dosel solo se evalúa en los claros.")
    A("- **\"El mejor modelo sin entrenar es la mejor base para ajustar\".** El "
      "rendimiento sin entrenar no predice el rendimiento tras el ajuste.")
    A("- **Garantías del MDP conservador fuera de estos sitios.** El recall se "
      "calibra en unos sitios y se comprueba en otros pocos; la diferencia entre "
      "objetivo y obtenido de la tabla es la única medida de transferencia.")
    A("- **La comparación con el fine-tuning no es una pelea justa**, ni pretende "
      "serlo: el modelo ajustado ha visto el sensor y el paisaje. Mide cuánto "
      "aporta el ajuste, no qué arquitectura es mejor.")
    A("")
    A("## 7. Ejecución")
    A("")
    if len(inferencia):
        inferencia = inferencia.fillna("")
        A(tabla_md(inferencia, {
            "modelo": ("Modelo", str), "estado": ("Estado", str),
            "n_parches": ("Parches", lambda x: str(x)),
            "ms_por_parche": ("ms/parche", lambda x: str(x)),
            "vram_pico_gb": ("VRAM pico (GB)", lambda x: str(x)),
            "precision": ("Precisión", str),
            "resolucion_interna": ("Resolución interna", str),
            "motivo": ("Notas", lambda x: str(x)[:90])}))
        A("")
    A("Tablas en `resultados/02_evaluacion/`; figuras en "
      "`resultados/03_informe/figuras/`; paneles en `resultados/03_informe/paneles/`.")
    A("")
    destino = bc.dir_informe() / "INFORME.md"
    destino.write_text("\n".join(L), encoding="utf-8")
    return destino


# =============================================================================
# PROGRAMA PRINCIPAL
# =============================================================================


def main() -> int:
    bc.titulo("03 · FIGURAS E INFORME")
    f_conf = bc.dir_evaluacion() / "configuracion.json"
    if not f_conf.exists():
        print(f"No existe {f_conf}. Ejecuta antes 02_evaluacion.py.")
        return 1
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _estilo(plt)

    config = json.loads(f_conf.read_text(encoding="utf-8"))
    refs = config.get("referencias", {})
    resumen = _leer("resumen.csv")
    dfp = _leer("metricas_parche.csv")
    modelos = bc.modelos_en_cache()
    rankings = {t: r for t in ("mdsn", "mds", "mdt")
                if len(r := _leer(f"ranking_{t}.csv"))}
    if not rankings:
        print("No hay clasificaciones en resultados/02_evaluacion/.")
        return 1
    bc.dir_informe().mkdir(parents=True, exist_ok=True)

    colores = Colores()
    figs: dict[str, str] = {}
    top: dict[str, pd.DataFrame] = {}
    for tarea, r in rankings.items():
        top[tarea] = _principales(r, refs, tarea, N_MODELOS_FIGURA)
        for m in top[tarea]["modelo"]:
            colores.de(m)      # fija el color de cada modelo desde el principio
    orden_modelos = list(colores.mapa)

    def anotar(clave, ruta):
        if ruta:
            figs[clave] = ruta
            print(f"  {ruta}")

    for tarea, r in rankings.items():
        anotar(f"habilidad_{tarea}", fig_habilidad(plt, tarea, resumen, r))
        anotar(f"error_por_gsd_{tarea}",
               fig_error_gsd(plt, tarea, resumen, top[tarea], colores))
        anotar(f"habilidad_por_zona_{tarea}", fig_zonas(plt, tarea, resumen, top[tarea]))
    if "mdsn" in top:
        anotar("mdsn_por_altura", fig_alturas(plt, top["mdsn"], colores))
        anotar("real_vs_predicho", fig_densidad(plt, top["mdsn"]))
    anotar("mdp_recall_vs_area", fig_mdp(plt, config, colores, orden_modelos))
    anotar("fallos_por_altura", fig_fallos(plt, colores, orden_modelos))
    anotar("criterio_pendiente_vs_altura", fig_brecha(plt, config))

    lista_paneles: list[str] = []
    try:
        ev = _cargar_script("02_evaluacion.py")
        df = bc.leer_manifest(bc.Avisos(silencioso=True))   # ya avisó el paso 02
        df_test = df[(df["particion"] == "test") &
                     np.array([Path(p).exists() for p in df["imagen"]])]
        if len(df_test):
            lista_paneles = paneles(plt, ev, df_test, dfp, top, refs, modelos, config)
            for p in lista_paneles:
                print(f"  {p}")
    except Exception as exc:        # los paneles no deben tumbar el informe
        print(f"  [AVISO] No se han podido generar los paneles: "
              f"{type(exc).__name__}: {exc}")

    destino = escribir_informe(config, rankings, resumen, figs, lista_paneles,
                               modelos, refs)
    print(f"\nInforme: {destino}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

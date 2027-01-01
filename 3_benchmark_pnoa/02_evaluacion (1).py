# -*- coding: utf-8 -*-
"""
02_evaluacion.py
================

Lee la caché de predicciones de 01_inferencia.py y las etiquetas LiDAR, alinea
cada modelo con los metros y calcula todas las tablas. No carga ningún modelo
ni necesita GPU: se puede repetir tantas veces como cambies una métrica.

CÓMO EJECUTARLO
---------------
1. Ejecuta antes 01_inferencia.py (al menos con un modelo).
2. Revisa la configuración de abajo. Lo más importante para tu caso de uso:
       UMBRALES_PENDIENTE, UMBRALES_ALTURA      qué es un obstáculo
       MDP_CELDA_M, MDP_UMBRAL, MDP_ALTURA      punto de operación del MDP
       N_PROCESOS                               núcleos de CPU a usar
3. python 02_evaluacion.py
4. Lee los AVISOS del final (también en resultados/02_evaluacion/avisos.txt):
   ahí se dice si falta LiDAR, si hay estratos con pocos parches o si algún
   modelo tiene predicciones incompletas.
5. Después: python 03_figuras_e_informe.py

TAREAS
------
mdsn  Altura sobre el suelo. Etiqueta: MDSn. Se evalúa en píxeles con punto
      LiDAR.
mds   Superficie relativa (MDT + MDSn, centrada en la media del parche). Es lo
      que de verdad "ve" una red de profundidad, y de aquí sale la pendiente.
mdt   Terreno relativo. Solo píxeles con suelo MEDIDO (no interpolado).

PARTICIÓN
---------
Con MODO_PARTICION = "bloques" (benchmark_comun.py) la partición es por píxel,
igual que en m3: de cada parche de test solo se evalúan sus píxeles de test, y
de cada parche de validación solo los de validación (se usan para calibrar).
Muchos parches de test contienen además píxeles de entrenamiento; el
fine-tuning ha visto esa IMAGEN al entrenar (supervisado en otros píxeles), y
los modelos sin ajustar no. El estrato `contacto_entrenamiento` de resumen.csv
separa los parches de test que tocan entrenamiento de los que no: la fila
"sin_entrenamiento" es la comparación limpia.

PROTOCOLOS DE ALINEACIÓN  (no mezclar al comparar)
--------------------------------------------------
P0  crudo       Sin ajuste. Solo modelos que ya dan metros (tu fine-tuning,
                modelos de dosel). Es el resultado real.
P1  calibrado   Escala y desplazamiento por modelo y por intervalo de GSD,
                ajustados en VALIDACIÓN y congelados para test. Es lo que
                obtendrías al desplegar un zero-shot. Si no hay validación se
                calibra dejando fuera la zona evaluada.
P2  oráculo     Escala y desplazamiento por parche usando la etiqueta de test.
                Cota superior, NO desplegable. La escala se restringe a no
                negativa: si el modelo ordena al revés, cae a la constante.
(P3) Spearman por parche: columna `spearman`, no depende de la escala.

En mds y mdt todo se centra en la media del parche y solo se ajusta la escala.

VARIANTES (solo modelos de profundidad genérica)
------------------------------------------------
directo     La salida tal cual.
tophat      (mdsn) Salida menos su apertura morfológica: quita el "terreno"
            que el modelo mezcla con los objetos. Ventana elegida en
            validación entre VENTANAS_TOPHAT_M.
envolvente  (mdt) La apertura suavizada como estimación del terreno. Es la
            única forma de sacar un MDT de una red de profundidad; se evalúa
            porque es barata, no porque se espere que funcione.
            Desactívala con MDT_ZERO_SHOT = False.

Un modelo de dosel (que da MDSn) NO puede dar MDT: no se intenta.

OBSTÁCULOS Y MDP
----------------
La pendiente se calcula con el operador de Horn sobre celdas de
CELDAS_PENDIENTE_M (no sobre el píxel: a 0,25 m el 65 % de las celdas no tiene
punto LiDAR y 0,1 m de ruido son 22°). Se evalúan dos criterios:
    pendiente   pendiente de la superficie (MDT + MDSn) > umbral
    altura      MDSn > altura mínima
El objetivo operativo es no dar por transitable lo que no lo es, así que la
cifra clave es el recall (obstáculos reales detectados) y su precio, el área
libre perdida. El "MDP conservador" baja el umbral y dilata la máscara hasta
alcanzar un recall objetivo en validación; después se comprueba en test.

QUÉ ESCRIBE  (resultados/02_evaluacion/)
----------------------------------------
metricas_parche.csv            tabla base, una fila por modelo/variante/tarea/
                               protocolo/parche (sumas, no medias)
resumen.csv                    agregados por estrato (global, zona, gsd, siose,
                               desfase, relieve, contacto_entrenamiento)
ranking_mdsn.csv / _mds / _mdt clasificación global con intervalos
mdsn_por_altura.csv            error por estrato de altura
obstaculos.csv                 precisión, recall, F1, área libre perdida
severidad_pendiente.csv        pendiente predicha menor / mayor que la real
mdp_curva.csv                  todos los puntos umbral x dilatación
mdp_conservador.csv            punto elegido por recall objetivo
fallos_por_altura.csv          altura de los obstáculos no detectados
criterio_pendiente_vs_altura.csv   lo que la pendiente no ve, solo con LiDAR
calibracion.csv                escala y desplazamiento de P1
cobertura.csv                  etiqueta válida y huecos de LiDAR por parche
parches_por_estrato.csv        tamaño de muestra por zona y GSD
hist2d.npz                     histograma real/predicho para las figuras
configuracion.json, avisos.txt
"""

from __future__ import annotations

import json
import multiprocessing
import os
import sys
import time

import numpy as np
import pandas as pd

import benchmark_comun as bc

# =============================================================================
# CONFIGURACIÓN
# =============================================================================

MODELOS_A_EVALUAR = "todos"        # o lista de nombres de la caché
TAREAS = ("mdsn", "mds", "mdt")
MDT_ZERO_SHOT = True               # variante "envolvente" en modelos genéricos
N_PROCESOS = 8 #max(1, (os.cpu_count() or 2) // 2)

# --- Alineación ---
VENTANAS_TOPHAT_M = (10.0, 20.0, 40.0)
MIN_PIX_CALIBRACION = 50_000       # por debajo, P1 agrupa todos los GSD
MIN_PIX_PARCHE = 200               # mínimo de píxeles válidos para evaluar

# --- Estratos ---
ESTRATOS_ALTURA = (0.5, 2.0, 8.0)  # suelo | matorral | arbolado bajo | alto
NOMBRES_ALTURA = ("suelo (<0,5 m)", "matorral (0,5-2 m)",
                  "arbolado bajo (2-8 m)", "arbolado alto (>8 m)")
BLOQUES_M = (1.0, 2.0, 5.0)        # agregación tolerante al desregistro
MIN_COBERTURA_BLOQUE = 0.25
RELIEVE_BORDES = (1.0, 5.0, 20.0)  # desviación típica del relieve del parche
NOMBRES_RELIEVE = ("<1 m", "1-5 m", "5-20 m", ">20 m")
CELDAS_TERRENO_M = (2.0, 5.0)      # celdas para la pendiente del terreno (MDT)
DESPLAZAMIENTOS_M = (1.0, 2.0)     # filas de referencia "etiqueta desplazada"

# --- Obstáculos ---
CELDAS_PENDIENTE_M = (0.5, 1.0, 2.0)
UMBRALES_PENDIENTE = (15.0, 25.0, 35.0)    # grados
UMBRALES_ALTURA = (0.3, 0.5, 1.0)          # metros
TOLERANCIAS_M = (0.0, 1.0, 2.0)            # tolerancia espacial al emparejar
MIN_VECINAS_PENDIENTE = 7                  # celdas con dato en el 3x3
MARGEN_SEVERIDAD = 3.0                     # grados: "igual" si |dif| <= margen

# --- MDP conservador (punto de operación) ---
MDP_CELDA_M = 0.5
MDP_UMBRAL = 25.0                  # grados, criterio de pendiente
MDP_ALTURA = 0.5                   # metros, criterio de altura
MDP_TOLERANCIA_M = 1.0
MDP_FACTORES_UMBRAL = (1.0, 0.8, 0.6, 0.4, 0.25, 0.15, 0.08)
MDP_DILATACIONES_M = (0.0, 0.5, 1.0, 2.0, 3.0)
MDP_RECALL_OBJETIVO = (0.95, 0.99, 0.999)
BORDES_FALLOS_M = (0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 1e9)

# --- Sistemas: suma de dos modelos para formar una superficie ---
# "finetuning_suma" es la superficie MDT + MDSn de tus dos redes. Se compara en
# la tarea `mds` con "finetuning_mds", la red que predice la superficie directa.
SISTEMAS = {"finetuning_suma": {"mdt": "finetuning_mdt", "mdsn": "finetuning_mdsn"}}

# Modelo contra el que se dan las diferencias pareadas, por tarea. Si no está
# en la caché se usa el mejor modelo real de esa tarea.
REFERENCIA = {"mdsn": "finetuning_mdsn", "mds": "finetuning_mds",
              "mdt": "finetuning_mdt"}

# --- Incertidumbre y avisos ---
N_BOOTSTRAP = 1000
MAX_PIX_SPEARMAN = 20_000
MIN_PARCHES_ESTRATO = 20
UMBRAL_SIN_COBERTURA = 0.05        # fracción del parche sin LiDAR que avisa
DETENER_SI_FUGA = True             # parar si test solapa con train/val

SEUDOMODELOS = ("base_trivial", "oraculo_plano", "etiqueta_desplazada")

# =============================================================================
# CONTEXTO DE UN PARCHE: etiquetas y referencias que comparten los modelos
# =============================================================================

_EST: dict = {}    # estado compartido con los procesos hijo (se hereda al bifurcar)


def _sumar(d: dict, clave, vec) -> None:
    v = np.asarray(vec, dtype=np.float64)
    if clave in d:
        d[clave] = d[clave] + v
    else:
        d[clave] = v


def _celdas_validas(gsd: float, nominales) -> list[tuple[float, int, float]]:
    """(celda nominal, factor en píxeles, celda efectiva) admisibles."""
    out = []
    for c in nominales:
        f = int(round(c / gsd))
        if f >= 1 and abs(f * gsd - c) <= 0.35 * c:
            out.append((float(c), f, f * gsd))
    return out


class Contexto:
    """Etiquetas de un parche, centradas y con sus máscaras de validez."""

    def __init__(self, fila: dict) -> None:
        self.fila = fila
        self.id, self.gsd = fila["id"], float(fila["gsd"])
        self.zona, self.gsd_bin = str(fila["zona"]), fila["gsd_bin"]
        self.part = fila["particion"]
        d = bc.leer_parche(fila, con_imagen=False)
        en, et = d.get("mdsn"), d.get("mdt")
        fase = d.get("fase")           # píxeles de la partición del parche
        n_fase = float(fase.sum()) if fase is not None else None
        self.bloque = bc.bloque_del_parche(en or et)
        self.y_n = en["altura"] if en else None
        self.v_n = bc.mascara_valida(en, "mdsn")
        self.y_t = et["altura"] if et else None
        self.v_t = bc.mascara_valida(et, "mdt")
        self.sin_etiqueta = en is None and et is None
        self.forma = (self.y_n if en else self.y_t).shape if not self.sin_etiqueta \
            else (bc.TAM_PARCHE, bc.TAM_PARCHE)
        self.y_s = self.v_s = None
        if en and et:
            self.v_s = self.v_n & np.isfinite(self.y_t)
            self.y_s = np.where(self.v_s, self.y_n + self.y_t, np.nan).astype(np.float32)
        self.cob = dict(
            id=self.id, zona=self.zona, gsd=self.gsd, particion=self.part,
            tiene_mdsn=en is not None, tiene_mdt=et is not None,
            frac_fase=float(fase.mean()) if fase is not None else 1.0,
            frac_valida_mdsn=(float(self.v_n.sum()) / max(n_fase or self.v_n.size, 1.0))
            if en else np.nan,
            frac_sin_lidar=bc.fraccion_sin_cobertura(
                self.v_n if en else np.isfinite(self.y_t), self.gsd, dominio=fase)
            if (en or et) else np.nan,
            frac_medida_mdt=(float(self.v_t.sum()) / max(n_fase or self.v_t.size, 1.0))
            if et else np.nan)
        self._ref: dict = {}

    def tarea(self, tarea: str):
        """(etiqueta, máscara, centrada) o None si el parche no la tiene."""
        if tarea == "mdsn":
            y, v, c = self.y_n, self.v_n, False
        elif tarea == "mds":
            y, v, c = self.y_s, self.v_s, True
        else:
            y, v, c = self.y_t, self.v_t, True
        if y is None or int(v.sum()) < MIN_PIX_PARCHE:
            return None
        return y, v, c

    def referencia(self, nominal: float, f: int, celda: float) -> dict:
        """Superficie, MDSn y pendiente de referencia a una celda dada."""
        if nominal in self._ref:
            return self._ref[nominal]
        r = dict(nominal=nominal, f=f, celda=celda, alt=None, pend=None)
        if self.y_n is not None:
            r["alt"] = bc.agregar_celdas(self.y_n, self.v_n, f, "max")
            r["masc_alt"] = {h: (r["alt"] > h) for h in
                             set(UMBRALES_ALTURA) | {MDP_ALTURA}}
            r["dist_alt"] = {}
        if self.y_s is not None:
            sup = bc.agregar_celdas(self.y_s, self.v_s, f, "max")
            r["pend"] = bc.pendiente_horn(sup, celda, MIN_VECINAS_PENDIENTE)
            r["masc_pend"] = {t: (r["pend"] > t) for t in
                              set(UMBRALES_PENDIENTE) | {MDP_UMBRAL}}
            r["dist_pend"] = {}
        self._ref[nominal] = r
        return r


def _dist(ref: dict, tipo: str, umbral: float) -> np.ndarray:
    cache = ref[f"dist_{tipo}"]
    if umbral not in cache:
        cache[umbral] = bc.distancia_a(ref[f"masc_{tipo}"][umbral])
    return cache[umbral]


# =============================================================================
# FUENTES: de dónde sale la señal de cada modelo, sistema o seudomodelo
# =============================================================================


def _variantes(salida: str, tarea: str) -> list[tuple[str, tuple, tuple]]:
    """[(variante, ventanas en metros, protocolos)] para un tipo de salida."""
    generico = salida in ("disparidad", "profundidad")
    if tarea == "mdsn":
        if generico:
            return [("directo", (0.0,), ("P1", "P2")),
                    ("tophat", VENTANAS_TOPHAT_M, ("P1", "P2"))]
        if salida in ("altura_m",):
            return [("directo", (0.0,), ("P0", "P1", "P2"))]
        if salida == "mds_m":
            # De una superficie en metros solo sale un MDSn quitándole el terreno.
            return [("tophat", VENTANAS_TOPHAT_M, ("P1", "P2"))]
    elif tarea == "mds":
        if generico:
            return [("directo", (0.0,), ("P1", "P2"))]
        if salida in ("altura_m", "sistema", "mds_m"):
            # Un modelo de dosel se evalúa como superficie sobre terreno plano.
            return [("directo", (0.0,), ("P0", "P1", "P2"))]
    elif tarea == "mdt":
        if salida == "mdt_m":
            return [("directo", (0.0,), ("P0", "P1", "P2"))]
        if salida == "mds_m" and MDT_ZERO_SHOT:
            return [("envolvente", VENTANAS_TOPHAT_M, ("P1", "P2"))]
        if generico and MDT_ZERO_SHOT:
            return [("directo", (0.0,), ("P1", "P2")),
                    ("envolvente", VENTANAS_TOPHAT_M, ("P1", "P2"))]
    return []


def _senal(s: np.ndarray, variante: str, ventana_m: float, gsd: float) -> np.ndarray:
    if variante == "directo":
        return s
    w = bc.ventana_en_px(ventana_m, gsd, s.shape[0])
    if variante == "tophat":
        return bc.top_hat(s, w)
    return bc.envolvente_inferior(s, w)


def _desplazar(y: np.ndarray, d_px: int) -> np.ndarray:
    out = np.full_like(y, np.nan)
    if d_px <= 0 or d_px >= y.shape[1]:
        return out
    out[:, d_px:] = y[:, :-d_px]
    return out


def _fuentes(ctx: Contexto, faltan: dict):
    """Genera (nombre, salida, señal con el signo ya aplicado)."""
    modelos, cargadas = _EST["modelos"], {}
    for nombre, meta in modelos.items():
        ruta = bc.ruta_prediccion(nombre, ctx.id)
        if not ruta.exists():
            faltan[nombre] = faltan.get(nombre, 0) + 1
            continue
        pred = bc.cargar_prediccion(ruta)
        if pred.shape != ctx.forma:
            faltan[nombre] = faltan.get(nombre, 0) + 1
            continue
        cargadas[nombre] = pred
        yield nombre, meta["salida"], pred * np.float32(bc.SIGNO[meta["salida"]])
    for sistema, partes in SISTEMAS.items():
        if partes["mdt"] in cargadas and partes["mdsn"] in cargadas:
            yield sistema, "sistema", cargadas[partes["mdt"]] + cargadas[partes["mdsn"]]


def _seudofuentes(ctx: Contexto):
    """Líneas base y filas de referencia que no necesitan caché.

    Devuelve (nombre, tarea, señal, protocolos).
    """
    ceros = np.zeros(ctx.forma, dtype=np.float32)
    if ctx.tarea("mdsn"):
        yield "base_trivial", "mdsn", ceros, ("P0", "P1", "P2")
        for d in DESPLAZAMIENTOS_M:
            px = int(round(d / ctx.gsd))
            if px >= 1:
                yield (f"etiqueta_desplazada_{d:g}m", "mdsn",
                       _desplazar(ctx.y_n, px), ("P0",))
    for tarea in ("mds", "mdt"):
        t = ctx.tarea(tarea)
        if not t:
            continue
        y, v, _ = t
        yield "base_trivial", tarea, ceros, ("P0",)
        yield "oraculo_plano", tarea, bc.plano_ajustado(y, v), ("P0",)
    if ctx.tarea("mds"):
        for d in DESPLAZAMIENTOS_M:
            px = int(round(d / ctx.gsd))
            if px >= 1:
                yield (f"etiqueta_desplazada_{d:g}m", "mds",
                       _desplazar(ctx.y_s, px), ("P0",))


def _iterar_predictores(ctx: Contexto, faltan: dict, para_calibrar: bool):
    """Recorre todo lo evaluable en un parche.

    Genera (nombre, salida, tarea, variante, ventanas, protocolos, s).
    """
    if ctx.sin_etiqueta:
        return
    for nombre, salida, s in _fuentes(ctx, faltan):
        for tarea in TAREAS:
            if not ctx.tarea(tarea):
                continue
            for variante, ventanas, protos in _variantes(salida, tarea):
                yield nombre, salida, tarea, variante, ventanas, protos, s
    for nombre, tarea, s, protos in _seudofuentes(ctx):
        if tarea in TAREAS and (not para_calibrar or "P1" in protos):
            yield nombre, "seudo", tarea, "directo", (0.0,), protos, s


# =============================================================================
# PASADA 1: sumas para calibrar P1
# =============================================================================


def _centrar(p: np.ndarray, y: np.ndarray, m: np.ndarray):
    return p - np.float32(p[m].mean()), y - np.float32(y[m].mean())


def _calibrar_trozo(filas: list[dict]) -> tuple[dict, dict]:
    acum: dict = {}
    faltan: dict = {}
    for fila in filas:
        ctx = Contexto(fila)
        for nombre, _, tarea, variante, ventanas, protos, s in \
                _iterar_predictores(ctx, faltan, para_calibrar=True):
            if "P1" not in protos:
                continue
            y, v, centrada = ctx.tarea(tarea)
            for w in ventanas:
                p = _senal(s, variante, w, ctx.gsd)
                m = v & np.isfinite(p)
                if int(m.sum()) < MIN_PIX_PARCHE:
                    continue
                if centrada:
                    pc, yc = _centrar(p, y, m)
                    pv, yv = pc[m], yc[m]
                else:
                    pv, yv = p[m], y[m]
                ac = bc.Acumulador()
                ac.agregar(pv, yv)
                _sumar(acum, (nombre, tarea, variante, w, ctx.gsd_bin, ctx.zona,
                              ctx.part), ac.s)
    return acum, faltan


class Calibrador:
    """Resuelve los parámetros de P1 a partir de las sumas de la pasada 1."""

    def __init__(self, acum: dict, hay_val: bool) -> None:
        self.hay_val = hay_val
        self.indice: dict = {}
        for (nombre, tarea, var, w, gb, zona, part), s in acum.items():
            self.indice.setdefault((nombre, tarea, var), {}).setdefault(w, []).append(
                (gb, zona, part, s))
        self._cache: dict = {}

    def _suma(self, clave, w, gsd_bin, zona_fuera) -> bc.Acumulador:
        total = np.zeros(6)
        for gb, zona, part, s in self.indice.get(clave, {}).get(w, []):
            if gsd_bin is not None and gb != gsd_bin:
                continue
            if self.hay_val:
                if part != "val":
                    continue
            elif part != "test" or zona == zona_fuera:
                continue
            total = total + s
        return bc.Acumulador(total)

    def parametros(self, nombre, tarea, variante, gsd_bin, zona) -> dict | None:
        zona_fuera = None if self.hay_val else zona
        k = (nombre, tarea, variante, gsd_bin, zona_fuera)
        if k in self._cache:
            return self._cache[k]
        clave, mejor = (nombre, tarea, variante), None
        for w in self.indice.get(clave, {}):
            ac, agrupado = self._suma(clave, w, gsd_bin, zona_fuera), False
            if ac.n < MIN_PIX_CALIBRACION:
                ac, agrupado = self._suma(clave, w, None, zona_fuera), True
            if ac.n < 100:
                continue
            if tarea == "mdsn":
                a, b = ac.afin()
                ecm = ac.ecm_afin()
            else:
                a, b = ac.escala(), 0.0
                ecm = ac.ecm_escala()
            if mejor is None or ecm < mejor["ecm"]:
                mejor = dict(a=a, b=b, ventana=w, n=ac.n, ecm=ecm,
                             agrupado=agrupado)
        self._cache[k] = mejor
        return mejor


# =============================================================================
# PASADA 2: métricas por parche y acumuladores de obstáculos
# =============================================================================


def _metricas_mdsn(yh, y, m, gsd) -> dict:
    e = (yh[m] - y[m]).astype(np.float64)
    yy = y[m].astype(np.float64)
    ph = yh[m]
    r = dict(n=e.size, sae=np.abs(e).sum(), sse=(e * e).sum(), se=e.sum(),
             sae_base=np.abs(yy).sum(), sse_base=(yy * yy).sum())
    estrato = np.digitize(yy, ESTRATOS_ALTURA)
    for k in range(len(ESTRATOS_ALTURA) + 1):
        sel = estrato == k
        r[f"n_h{k}"] = int(sel.sum())
        r[f"sae_h{k}"] = np.abs(e[sel]).sum()
        r[f"se_h{k}"] = e[sel].sum()
    for bloque in BLOQUES_M:
        f = int(round(bloque / gsd))
        nb, sb = 0, 0.0
        if f >= 1 and abs(f * gsd - bloque) <= 0.35 * bloque:
            minimo = max(1, int(np.ceil(MIN_COBERTURA_BLOQUE * f * f)))
            yb = bc.agregar_celdas(y, m, f, "max", minimo)
            pb = bc.agregar_celdas(yh, m, f, "max", minimo)
            ok = np.isfinite(yb)
            nb, sb = int(ok.sum()), float(np.abs(pb[ok] - yb[ok]).sum())
        r[f"nb_{bloque:g}"], r[f"saeb_{bloque:g}"] = nb, sb
    r.update(media_ref=yy.mean(), media_pred=float(ph.mean()),
             p95_ref=float(np.percentile(yy, 95)),
             p95_pred=float(np.percentile(ph, 95)),
             cob_ref=float((yy > 2.0).mean()), cob_pred=float((ph > 2.0).mean()))
    return r


def _metricas_centradas(yh, yc, m) -> dict:
    e = (yh[m] - yc[m]).astype(np.float64)
    yy = yc[m].astype(np.float64)
    return dict(n=e.size, sae=np.abs(e).sum(), sse=(e * e).sum(), se=e.sum(),
                sae_base=np.abs(yy).sum(), sse_base=(yy * yy).sum(),
                relieve=float(yy.std()))


def _extras_mdt(yh, yc, m, ctx: Contexto) -> dict:
    r = {}
    res_y = yc - bc.plano_ajustado(yc, m)
    res_p = yh - bc.plano_ajustado(yh, m)
    r["corr_residuo"] = bc.pearson(res_p[m].astype(np.float64),
                                   res_y[m].astype(np.float64))
    for nominal, f, celda in _celdas_validas(ctx.gsd, CELDAS_TERRENO_M):
        minimo = max(1, int(np.ceil(MIN_COBERTURA_BLOQUE * f * f)))
        zy = bc.agregar_celdas(yc, m, f, "media", minimo)
        zp = bc.agregar_celdas(yh, m, f, "media", minimo)
        py = bc.pendiente_horn(zy, celda, MIN_VECINAS_PENDIENTE)
        pp = bc.pendiente_horn(zp, celda, MIN_VECINAS_PENDIENTE)
        ok = np.isfinite(py) & np.isfinite(pp)
        r[f"npt_{nominal:g}"] = int(ok.sum())
        r[f"saept_{nominal:g}"] = float(np.abs(pp[ok] - py[ok]).sum())
    if ctx.y_n is not None:
        e2 = ((yh - yc) ** 2).astype(np.float64)
        y2 = (yc * yc).astype(np.float64)
        for nombre, sel in (("dosel", m & (ctx.y_n > 2.0)),
                            ("abierto", m & (ctx.y_n <= 2.0))):
            r[f"n_{nombre}"] = int(sel.sum())
            r[f"sse_{nombre}"] = float(e2[sel].sum())
            r[f"sse_base_{nombre}"] = float(y2[sel].sum())
    return r


def _conteo_deteccion(ref_m, pred_m, val, dist_ref, tolerancias_celdas):
    """Cuentas de detección para varias tolerancias espaciales."""
    ref = ref_m & val
    pr = pred_m & val
    d_pr = bc.distancia_a(pr)
    n_val, n_ref, n_pr = int(val.sum()), int(ref.sum()), int(pr.sum())
    n_fp = int((pr & ~ref).sum())
    out = []
    for rc in tolerancias_celdas:
        out.append((n_val, n_ref, int((ref & (d_pr <= rc + 1e-6)).sum()), n_pr,
                    int((pr & (dist_ref <= rc + 1e-6)).sum()), n_val - n_ref,
                    n_fp))
    return out, d_pr, ref


def _obstaculos(res: dict, ctx: Contexto, clave_pred: tuple, criterio: str,
                yh: np.ndarray, valida: np.ndarray, barrido: bool) -> None:
    """Acumula detección, severidad, barrido del MDP y fallos por altura.

    criterio 'pendiente': yh es una superficie (m) y se compara su pendiente.
    criterio 'altura'   : yh es un MDSn (m) y se compara su altura por celda.
    `barrido` activa el barrido umbral x dilatación del MDP conservador, que
    solo tiene sentido para el protocolo desplegable del modelo.
    """
    es_test = ctx.part == "test"
    tipo = "pend" if criterio == "pendiente" else "alt"
    umbrales = UMBRALES_PENDIENTE if criterio == "pendiente" else UMBRALES_ALTURA
    umbral_mdp = MDP_UMBRAL if criterio == "pendiente" else MDP_ALTURA
    for nominal, f, celda in _celdas_validas(ctx.gsd, CELDAS_PENDIENTE_M):
        es_mdp = abs(nominal - MDP_CELDA_M) < 1e-9
        if not es_test and not (es_mdp and barrido):
            continue
        ref = ctx.referencia(nominal, f, celda)
        if ref[tipo] is None:
            continue
        cel = bc.agregar_celdas(yh, valida, f, "max")
        punt = (bc.pendiente_horn(cel, celda, MIN_VECINAS_PENDIENTE)
                if criterio == "pendiente" else cel)
        val = np.isfinite(ref[tipo]) & np.isfinite(punt)
        if int(val.sum()) < 20:
            continue
        if es_test:
            tol = [t / celda for t in TOLERANCIAS_M]
            for u in umbrales:
                cuentas, d_pr, ref_m = _conteo_deteccion(
                    ref[f"masc_{tipo}"][u], punt > u, val, _dist(ref, tipo, u), tol)
                for t, c in zip(TOLERANCIAS_M, cuentas):
                    _sumar(res["obst"], (ctx.zona, ctx.gsd_bin) + clave_pred +
                           (criterio, nominal, u, t), c)
                # Altura de los obstáculos reales no detectados.
                if es_mdp and abs(u - umbral_mdp) < 1e-9 and ref["alt"] is not None:
                    no_vistos = ref_m & (d_pr > MDP_TOLERANCIA_M / celda + 1e-6)
                    con_alt = np.isfinite(ref["alt"])
                    h_f = np.histogram(ref["alt"][no_vistos & con_alt],
                                       bins=BORDES_FALLOS_M)[0]
                    h_r = np.histogram(ref["alt"][ref_m & con_alt],
                                       bins=BORDES_FALLOS_M)[0]
                    _sumar(res["fallos"], clave_pred + (criterio,),
                           np.concatenate([h_f, h_r]))
            if criterio == "pendiente":
                dif = (punt[val] - ref["pend"][val]).astype(np.float64)
                _sumar(res["sev"], (ctx.zona, ctx.gsd_bin) + clave_pred + (nominal,),
                       (dif.size, int((dif < -MARGEN_SEVERIDAD).sum()),
                        int((dif > MARGEN_SEVERIDAD).sum()), dif.sum(),
                        np.abs(dif).sum()))
        if es_mdp and barrido:
            ref_m = ref[f"masc_{tipo}"][umbral_mdp] & val
            n_ref, n_libre = int(ref_m.sum()), int((val & ~ref_m).sum())
            for factor in MDP_FACTORES_UMBRAL:
                d = bc.distancia_a((punt > umbral_mdp * factor) & val)
                for dil in MDP_DILATACIONES_M:
                    masc = (d <= dil / celda + 1e-6) & val
                    det = ref_m & (d <= (dil + MDP_TOLERANCIA_M) / celda + 1e-6)
                    _sumar(res["mdp"], (ctx.part, ctx.zona) + clave_pred +
                           (criterio, factor, dil),
                           (n_ref, int(det.sum()), n_libre,
                            int((masc & ~ref_m).sum())))


def _brecha_criterios(res: dict, ctx: Contexto) -> None:
    """Solo con LiDAR: obstáculos por altura que la pendiente no detecta."""
    if ctx.y_n is None or ctx.y_s is None:
        return
    for nominal, f, celda in _celdas_validas(ctx.gsd, CELDAS_PENDIENTE_M):
        ref = ctx.referencia(nominal, f, celda)
        val = np.isfinite(ref["alt"]) & np.isfinite(ref["pend"])
        if int(val.sum()) < 20:
            continue
        for t in UMBRALES_PENDIENTE:
            d = _dist(ref, "pend", t)
            n_pend = int((ref["masc_pend"][t] & val).sum())
            for h in UMBRALES_ALTURA:
                alto = ref["masc_alt"][h] & val
                for tol in TOLERANCIAS_M:
                    _sumar(res["brecha"], (ctx.zona, nominal, t, h, tol),
                           (int(val.sum()), int(alto.sum()),
                            int((alto & (d > tol / celda + 1e-6)).sum()), n_pend))


_BORDES_HIST = np.arange(0.0, 40.5, 0.5)


def _evaluar_trozo(filas: list[dict]) -> dict:
    calib: Calibrador = _EST["calibrador"]
    res = dict(filas=[], obst={}, sev={}, mdp={}, fallos={}, brecha={}, hist={},
               cob=[], faltan={})
    for fila in filas:
        ctx = Contexto(fila)
        es_test = ctx.part == "test"
        if es_test:
            res["cob"].append(ctx.cob)
            _brecha_criterios(res, ctx)
        comun = dict(id=ctx.id, zona=ctx.zona, gsd=ctx.gsd, gsd_bin=ctx.gsd_bin,
                     siose=fila.get("siose", ""), desfase=fila.get("desfase", np.nan),
                     contacto=fila.get("contacto", ""), bloque=ctx.bloque)
        for nombre, salida, tarea, variante, _, protos, s in \
                _iterar_predictores(ctx, res["faltan"], para_calibrar=False):
            y, v, centrada = ctx.tarea(tarea)
            par = (calib.parametros(nombre, tarea, variante, ctx.gsd_bin, ctx.zona)
                   if "P1" in protos else None)
            ventana = par["ventana"] if par else 0.0
            if "P1" in protos and par is None and variante != "directo":
                continue    # sin calibración no hay ventana que elegir
            p = _senal(s, variante, ventana, ctx.gsd)
            m = v & np.isfinite(p)
            if int(m.sum()) < MIN_PIX_PARCHE:
                continue
            if centrada:
                p, yref = _centrar(p, y, m)
            else:
                yref = y
            pv, yv = p[m], yref[m]
            # Orden (no depende del protocolo). Positivo = ordena bien.
            if tarea == "mdsn":
                hay_rango = np.percentile(yv, 95) - np.percentile(yv, 5) > 1.0
            else:
                hay_rango = yv.std() > 0.5
            rho = (bc.spearman(pv, yv, MAX_PIX_SPEARMAN)
                   if es_test and hay_rango and salida != "seudo" else np.nan)
            var_plano = (bc.fraccion_varianza_plano(s)
                         if es_test and variante == "directo"
                         and salida in ("disparidad", "profundidad") else np.nan)
            principal = "P0" if "P0" in protos else "P1"
            for proto in protos:
                if not es_test and proto != principal:
                    continue    # en validación solo interesa el barrido MDP
                a, b, recortada = 1.0, 0.0, False
                if proto == "P1":
                    if par is None:
                        continue
                    a, b = par["a"], par["b"]
                elif proto == "P2":
                    if centrada:
                        a, recortada = bc.ajuste_escala(pv, yv, no_negativo=True)
                    else:
                        a, b, recortada = bc.ajuste_afin(pv, yv, no_negativo=True)
                yh = p if proto == "P0" else (np.float32(a) * p + np.float32(b))
                if tarea == "mdsn" and proto != "P0":
                    yh = np.maximum(yh, 0.0)    # el MDSn no puede ser negativo
                clave_pred = (nombre, variante, proto)
                if es_test:
                    if tarea == "mdsn":
                        met = _metricas_mdsn(yh, yref, m, ctx.gsd)
                        if proto == principal and not nombre.startswith("etiqueta"):
                            h2 = np.histogram2d(yv, yh[m], bins=(_BORDES_HIST,
                                                                 _BORDES_HIST))[0]
                            _sumar(res["hist"], "|".join(clave_pred), h2)
                    else:
                        met = _metricas_centradas(yh, yref, m)
                        if tarea == "mdt":
                            met.update(_extras_mdt(yh, yref, m, ctx))
                    met.update(comun, tarea=tarea, modelo=nombre, variante=variante,
                               protocolo=proto, ventana_m=ventana, a=a, b=b,
                               recortada=recortada, spearman=rho,
                               var_plano=var_plano)
                    res["filas"].append(met)
                # Obstáculos: en test todo; en validación solo el barrido MDP.
                if salida == "seudo":
                    continue
                if tarea == "mdsn":
                    _obstaculos(res, ctx, clave_pred, "altura", yh, m,
                                proto == principal)
                elif tarea == "mds":
                    _obstaculos(res, ctx, clave_pred, "pendiente", yh, m,
                                proto == principal)
    return res


# =============================================================================
# REPARTO EN PROCESOS
# =============================================================================


def _ejecutar(func, filas: list[dict], etiqueta: str) -> list:
    tam = 4
    trozos = [filas[i:i + tam] for i in range(0, len(filas), tam)]
    reloj = bc.Reloj(len(filas), etiqueta)
    salida, hechos = [], 0
    usar = N_PROCESOS > 1 and len(trozos) > 1 and hasattr(os, "fork")
    if usar:
        ctx = multiprocessing.get_context("fork")
        with ctx.Pool(N_PROCESOS) as pool:
            for r in pool.imap_unordered(func, trozos):
                salida.append(r)
                hechos += tam
                reloj.paso(min(hechos, len(filas)))
    else:
        for t in trozos:
            salida.append(func(t))
            hechos += len(t)
            reloj.paso(hechos)
    return salida


def _fusionar(dicts: list[dict]) -> dict:
    total: dict = {}
    for d in dicts:
        for k, v in d.items():
            _sumar(total, k, v)
    return total


# =============================================================================
# AGREGACIÓN
# =============================================================================

_SUMAS = ["n", "sae", "sse", "se", "sae_base", "sse_base"]
_CLAVE = ["tarea", "modelo", "variante", "protocolo"]


def _es_real(nombre: str) -> bool:
    return not nombre.startswith(SEUDOMODELOS)


def _derivar(g: pd.DataFrame) -> pd.DataFrame:
    g = g.copy()
    n = g["n"].clip(lower=1)
    g["mae"] = g["sae"] / n
    g["rmse"] = np.sqrt(g["sse"] / n)
    g["sesgo"] = g["se"] / n
    g["habilidad_mae"] = 1.0 - g["sae"] / g["sae_base"].clip(lower=1e-12)
    g["habilidad_rmse"] = 1.0 - np.sqrt(g["sse"] / g["sse_base"].clip(lower=1e-12))
    return g


def _resumir(dfp: pd.DataFrame) -> pd.DataFrame:
    """Agregados por estrato a partir de la tabla por parche."""
    dfp = dfp.copy()
    dfp["e_media"] = (dfp["media_pred"] - dfp["media_ref"]).abs()
    dfp["e_p95"] = (dfp["p95_pred"] - dfp["p95_ref"]).abs()
    dfp["e_cob"] = (dfp["cob_pred"] - dfp["cob_ref"]).abs()
    extra_sumas = [c for c in dfp.columns if c.startswith(
        ("nb_", "saeb_", "npt_", "saept_", "n_dosel", "sse_dosel", "sse_base_dosel",
         "n_abierto", "sse_abierto", "sse_base_abierto"))]
    estratos = [("global", None), ("zona", "zona"), ("gsd", "gsd_bin"),
                ("siose", "siose"), ("desfase", "desfase_bin"),
                ("relieve", "relieve_bin"),
                ("contacto_entrenamiento", "contacto")]
    partes = []
    for tipo, col in estratos:
        d = dfp
        if col is not None:
            d = dfp[dfp[col].notna() & (dfp[col].astype(str) != "")]
            if d.empty:
                continue
        claves = _CLAVE + ([col] if col else [])
        ag = d.groupby(claves, dropna=False)
        g = ag[_SUMAS + extra_sumas].sum(min_count=1).reset_index()
        g["n_parches"] = ag.size().to_numpy()
        medias = ag[["e_media", "e_p95", "e_cob", "corr_residuo"]].mean().reset_index()
        g["mae_altura_media"] = medias["e_media"].to_numpy()
        g["mae_p95"] = medias["e_p95"].to_numpy()
        g["mae_cubierta"] = medias["e_cob"].to_numpy()
        g["corr_residuo_plano"] = medias["corr_residuo"].to_numpy()
        g["spearman_mediana"] = ag["spearman"].median().to_numpy()
        g["tasa_signo_equivocado"] = ag["recortada"].mean().to_numpy()
        g["var_plano_mediana"] = ag["var_plano"].median().to_numpy()
        g = _derivar(g)
        # Media de las zonas (macro): un sitio grande no domina.
        z = d.groupby(claves + (["zona"] if col != "zona" else []),
                      dropna=False)[_SUMAS].sum().reset_index()
        z = _derivar(z)
        macro = z.groupby(claves, dropna=False)[["mae", "habilidad_mae"]].mean()
        g["mae_macro_zona"] = macro["mae"].to_numpy()
        g["habilidad_mae_macro_zona"] = macro["habilidad_mae"].to_numpy()
        for bloque in BLOQUES_M:
            e = f"{bloque:g}"
            if f"nb_{e}" in g:
                g[f"mae_bloque_{e}m"] = g[f"saeb_{e}"] / g[f"nb_{e}"].where(g[f"nb_{e}"] > 0)
        for c in CELDAS_TERRENO_M:
            e = f"{c:g}"
            if f"npt_{e}" in g:
                g[f"mae_pendiente_terreno_{e}m"] = g[f"saept_{e}"] / g[f"npt_{e}"].where(g[f"npt_{e}"] > 0)
        for nombre in ("dosel", "abierto"):
            if f"n_{nombre}" in g:
                base = g[f"sse_base_{nombre}"].where(g[f"sse_base_{nombre}"] > 0)
                g[f"ganancia_{nombre}"] = 1.0 - np.sqrt(g[f"sse_{nombre}"] / base)
        g.insert(4, "estrato_tipo", tipo)
        g.insert(5, "estrato", g[col].astype(str) if col else "todos")
        if col:
            g = g.drop(columns=col)
        partes.append(g)
    res = pd.concat(partes, ignore_index=True)
    return res.drop(columns=[c for c in res.columns if c.startswith(
        ("saeb_", "saept_", "sse_dosel", "sse_base_", "sse_abierto"))] +
        ["sae", "sse", "se", "sae_base", "sse_base"], errors="ignore")


def _bootstrap(dfp: pd.DataFrame, refs: dict, avisos: bc.Avisos) -> pd.DataFrame:
    """Intervalos al 95 % remuestreando bloques (zona + bloque de 250 m)."""
    rng = np.random.default_rng(0)
    filas = []
    for tarea, g in dfp.groupby("tarea"):
        g = g.assign(cl=g["zona"].astype(str) + "|" + g["bloque"].astype(str))
        cls = sorted(g["cl"].unique())
        k = len(cls)
        if k < 5:
            avisos.aviso(f"{tarea}: solo {k} bloques distintos en test; no se "
                         "calculan intervalos de confianza.")
            continue
        idx = rng.integers(0, k, size=(N_BOOTSTRAP, k))

        def remuestrear(sub):
            s = sub.groupby("cl")[["sae", "n", "sae_base"]].sum().reindex(
                cls, fill_value=0.0).to_numpy()
            sae = s[idx, 0].sum(1)
            return (sae / np.maximum(s[idx, 1].sum(1), 1.0),
                    1.0 - sae / np.maximum(s[idx, 2].sum(1), 1e-12))

        ref = refs.get(tarea)
        mae_ref = None
        if ref is not None:
            sub = g[(g["modelo"] == ref[0]) & (g["variante"] == ref[1]) &
                    (g["protocolo"] == ref[2])]
            if len(sub):
                mae_ref = remuestrear(sub)[0]
        for (mod, var, pro), sub in g.groupby(["modelo", "variante", "protocolo"]):
            mae_b, hab_b = remuestrear(sub)
            fila = dict(tarea=tarea, modelo=mod, variante=var, protocolo=pro,
                        mae_ic_inf=np.percentile(mae_b, 2.5),
                        mae_ic_sup=np.percentile(mae_b, 97.5),
                        hab_ic_inf=np.percentile(hab_b, 2.5),
                        hab_ic_sup=np.percentile(hab_b, 97.5), n_bloques=k)
            if mae_ref is not None:
                dif = mae_b - mae_ref
                fila.update(dif_mae_vs_ref=float(np.mean(dif)),
                            dif_ic_inf=np.percentile(dif, 2.5),
                            dif_ic_sup=np.percentile(dif, 97.5))
            filas.append(fila)
    return pd.DataFrame(filas)


def _referencias(resumen: pd.DataFrame) -> dict:
    """(modelo, variante, protocolo) de referencia por tarea."""
    refs = {}
    glob = resumen[(resumen["estrato_tipo"] == "global") & resumen["principal"]]
    for tarea, g in glob.groupby("tarea"):
        g = g[[_es_real(m) for m in g["modelo"]]]
        if g.empty:
            continue
        deseado = g[g["modelo"] == REFERENCIA.get(tarea, "")]
        fila = (deseado if len(deseado) else g).sort_values(
            "habilidad_mae", ascending=False).iloc[0]
        refs[tarea] = (fila["modelo"], fila["variante"], fila["protocolo"])
    return refs


def _ranking(resumen: pd.DataFrame, boot: pd.DataFrame, dfp: pd.DataFrame,
             tarea: str) -> pd.DataFrame:
    g = resumen[(resumen["tarea"] == tarea) & (resumen["estrato_tipo"] == "global")]
    if g.empty:
        return pd.DataFrame()
    pri = g[g["principal"]].copy()
    p2 = g[g["protocolo"] == "P2"].set_index(["modelo", "variante"])
    pri["habilidad_oraculo_P2"] = [
        p2["habilidad_mae"].get((m, v), np.nan)
        for m, v in zip(pri["modelo"], pri["variante"])]
    pri["tasa_signo_equivocado"] = [
        p2["tasa_signo_equivocado"].get((m, v), np.nan)
        for m, v in zip(pri["modelo"], pri["variante"])]
    pri["habilidad_rmse_oraculo_P2"] = [
        p2["habilidad_rmse"].get((m, v), np.nan)
        for m, v in zip(pri["modelo"], pri["variante"])]
    # Estructura espacial que aporta el modelo con oráculo: su RMSE frente al
    # de la constante óptima por parche (en mds y mdt esa constante es el plano).
    constante = p2["habilidad_rmse"].get(("base_trivial", "directo"), 0.0)
    pri["estructura_P2"] = pri["habilidad_rmse_oraculo_P2"] - (
        constante if np.isfinite(constante) else 0.0)
    if not boot.empty:
        pri = pri.merge(boot[boot["tarea"] == tarea].drop(columns="tarea"),
                        on=["modelo", "variante", "protocolo"], how="left")
    if tarea == "mdsn":
        d = dfp[dfp["tarea"] == "mdsn"]
        r2 = d.groupby(["modelo", "variante", "protocolo"])[["p95_pred", "p95_ref"]] \
              .apply(lambda t: bc.pearson(t["p95_pred"].to_numpy(float),
                                          t["p95_ref"].to_numpy(float)) ** 2)
        pri["r2_p95_entre_parches"] = [
            r2.get((m, v, p), np.nan) for m, v, p in
            zip(pri["modelo"], pri["variante"], pri["protocolo"])]
    pri["tipo"] = ["real" if _es_real(m) else "referencia" for m in pri["modelo"]]
    orden = ["modelo", "variante", "protocolo", "tipo", "habilidad_mae",
             "hab_ic_inf", "hab_ic_sup", "habilidad_oraculo_P2", "mae",
             "mae_ic_inf", "mae_ic_sup", "rmse", "sesgo", "habilidad_rmse",
             "mae_macro_zona", "spearman_mediana", "tasa_signo_equivocado",
             "var_plano_mediana", "habilidad_rmse_oraculo_P2", "estructura_P2",
             "dif_mae_vs_ref", "dif_ic_inf", "dif_ic_sup",
             "n_parches", "n"]
    resto = [c for c in pri.columns if c not in orden and c not in
             ("tarea", "estrato_tipo", "estrato", "principal")]
    pri = pri[[c for c in orden if c in pri.columns] + resto]
    return pri.sort_values("habilidad_mae", ascending=False).reset_index(drop=True)


def _tabla_obstaculos(obst: dict) -> pd.DataFrame:
    cols = ["zona", "gsd_bin", "modelo", "variante", "protocolo", "criterio",
            "celda_m", "umbral", "tolerancia_m"]
    vals = ["n_val", "n_ref", "n_ref_det", "n_pred", "n_pred_ok", "n_libre", "n_fp"]
    if not obst:
        return pd.DataFrame()
    df = pd.DataFrame([list(k) + list(v) for k, v in obst.items()],
                      columns=cols + vals)
    partes = []
    base = cols[2:]
    for tipo, col in (("global", None), ("zona", "zona"), ("gsd", "gsd_bin")):
        g = df.groupby(base + ([col] if col else []))[vals].sum().reset_index()
        g["estrato_tipo"] = tipo
        g["estrato"] = g[col].astype(str) if col else "todos"
        if col:
            g = g.drop(columns=col)
        partes.append(g)
    g = pd.concat(partes, ignore_index=True)
    g[vals] = g[vals].round().astype("int64")
    g["recall"] = g["n_ref_det"] / g["n_ref"].where(g["n_ref"] > 0)
    g["precision"] = g["n_pred_ok"] / g["n_pred"].where(g["n_pred"] > 0)
    g["f1"] = 2 * g["recall"] * g["precision"] / (g["recall"] + g["precision"]).where(
        (g["recall"] + g["precision"]) > 0)
    g["fallo_peligroso"] = 1.0 - g["recall"]
    g["area_libre_perdida"] = g["n_fp"] / g["n_libre"].where(g["n_libre"] > 0)
    g["frac_obstaculo_real"] = g["n_ref"] / g["n_val"].where(g["n_val"] > 0)
    return g


def _tablas_mdp(mdp: dict, hay_val: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = ["particion", "zona", "modelo", "variante", "protocolo", "criterio",
            "factor_umbral", "dilatacion_m"]
    vals = ["n_ref", "n_ref_det", "n_libre", "n_fp"]
    if not mdp:
        return pd.DataFrame(), pd.DataFrame()
    df = pd.DataFrame([list(k) + list(v) for k, v in mdp.items()], columns=cols + vals)
    pred = ["modelo", "variante", "protocolo", "criterio"]
    punto = ["factor_umbral", "dilatacion_m"]

    def tasas(g):
        g = g.copy()
        g["recall"] = g["n_ref_det"] / g["n_ref"].where(g["n_ref"] > 0)
        g["area_libre_perdida"] = g["n_fp"] / g["n_libre"].where(g["n_libre"] > 0)
        return g

    df[vals] = df[vals].round().astype("int64")
    curva = tasas(df.groupby(["particion"] + pred + punto)[vals].sum().reset_index())
    elegidos = []
    test = df[df["particion"] == "test"]
    for clave, g_test in test.groupby(pred):
        for objetivo in MDP_RECALL_OBJETIVO:
            if hay_val:
                cal = df[(df["particion"] == "val")]
                for c, v in zip(pred, clave):
                    cal = cal[cal[c] == v]
                grupos = [(None, cal, g_test)]
            else:
                grupos = [(z, g_test[g_test["zona"] != z], g_test[g_test["zona"] == z])
                          for z in sorted(g_test["zona"].unique())]
            suma = np.zeros(4)
            alcanzable, puntos, rec_cal = True, [], []
            for _, cal_g, ev_g in grupos:
                c = tasas(cal_g.groupby(punto)[vals].sum().reset_index())
                c = c[c["recall"].notna()]
                if c.empty:
                    alcanzable = False
                    continue
                ok = c[c["recall"] >= objetivo]
                if ok.empty:
                    alcanzable = False
                    sel = c.sort_values(["recall", "area_libre_perdida"],
                                        ascending=[False, True]).iloc[0]
                else:
                    sel = ok.sort_values("area_libre_perdida").iloc[0]
                puntos.append((sel["factor_umbral"], sel["dilatacion_m"]))
                rec_cal.append(sel["recall"])
                e = ev_g[(ev_g["factor_umbral"] == sel["factor_umbral"]) &
                         (ev_g["dilatacion_m"] == sel["dilatacion_m"])]
                suma += e[vals].sum().to_numpy(float)
            if not puntos or suma[0] <= 0:
                continue
            unico = len(set(puntos)) == 1
            elegidos.append(dict(
                zip(pred, clave), recall_objetivo=objetivo,
                factor_umbral=puntos[0][0] if unico else np.nan,
                dilatacion_m=puntos[0][1] if unico else np.nan,
                calibrado_en="validación" if hay_val else "otras zonas",
                alcanzable_en_calibracion=alcanzable,
                recall_calibracion=float(np.mean(rec_cal)),
                recall_test=suma[1] / suma[0],
                area_libre_perdida_test=suma[3] / max(suma[2], 1.0),
                area_libre_conservada_test=1.0 - suma[3] / max(suma[2], 1.0),
                cumple_en_test=bool(suma[1] / suma[0] >= objetivo)))
    return curva, pd.DataFrame(elegidos)


# =============================================================================
# PROGRAMA PRINCIPAL
# =============================================================================


def _avisos_de_muestra(df_test: pd.DataFrame, cob: pd.DataFrame,
                       avisos: bc.Avisos) -> pd.DataFrame:
    """Avisos de cobertura LiDAR y de tamaño de muestra."""
    if len(cob):
        sin = cob[~(cob["tiene_mdsn"] | cob["tiene_mdt"])]
        if len(sin):
            avisos.aviso(f"{len(sin)} parches de test no tienen ninguna etiqueta "
                         f"en disco (p. ej. {sin['id'].iloc[0]}): no se evalúan.")
        mal = cob[cob["frac_sin_lidar"] > UMBRAL_SIN_COBERTURA]
        for zona, g in mal.groupby("zona"):
            total = int((cob["zona"] == zona).sum())
            avisos.aviso(
                f"LiDAR INCOMPLETO en '{zona}': {len(g)} de {total} parches de "
                f"test tienen más del {100 * UMBRAL_SIN_COBERTURA:.0f} % de su "
                f"superficie sin ningún punto (media {100 * g['frac_sin_lidar'].mean():.0f} %). "
                "Descarga los LAZ que faltan para cubrir la ortofoto; mientras "
                "tanto esos parches solo se evalúan en la parte cubierta.")
    tabla = df_test.groupby(["zona", "gsd_bin"]).size().rename("n_parches").reset_index()
    pocos = tabla[tabla["n_parches"] < MIN_PARCHES_ESTRATO]
    if len(pocos):
        por_gsd = pocos.groupby("gsd_bin")["zona"].count()
        detalle = ", ".join(f"GSD {g}: {n} zonas" for g, n in por_gsd.items())
        avisos.aviso(f"Estratos zona x GSD con menos de {MIN_PARCHES_ESTRATO} "
                     f"parches de test ({detalle}). Sus métricas tienen respaldo "
                     "débil; ver parches_por_estrato.csv.")
    por_zona = df_test.groupby("zona").size()
    escasas = por_zona[por_zona < MIN_PARCHES_ESTRATO]
    if len(escasas):
        avisos.aviso(f"Zonas con menos de {MIN_PARCHES_ESTRATO} parches de test: "
                     + ", ".join(f"{z} ({n})" for z, n in escasas.items()) + ".")
    return tabla


def main() -> int:
    t0 = time.time()
    avisos = bc.Avisos()
    bc.titulo("02 · EVALUACIÓN")
    salida = bc.dir_evaluacion()
    salida.mkdir(parents=True, exist_ok=True)

    df = bc.leer_manifest(avisos)
    modelos = bc.modelos_en_cache()
    if MODELOS_A_EVALUAR != "todos":
        modelos = {k: v for k, v in modelos.items() if k in MODELOS_A_EVALUAR}
    if not modelos:
        print(f"No hay predicciones en {bc.dir_inferencia() / 'predicciones'}. "
              "Ejecuta antes 01_inferencia.py.")
        return 1
    print(f"Modelos en caché: {len(modelos)} -> {', '.join(modelos)}")
    for sistema, partes in SISTEMAS.items():
        if all(p in modelos for p in partes.values()):
            print(f"Sistema '{sistema}' = {partes['mdt']} + {partes['mdsn']}")

    print(f"Partición: {bc.MODO_PARTICION}"
          + (f" (por píxel, con {bc.BLOQUES_CSV})" if bc.MODO_PARTICION == "bloques" else ""))
    if bc.MODO_PARTICION == "bloques":
        de_test = df[df["particion"] == "test"]
        n_limpios = int((de_test["contacto"] == "sin_entrenamiento").sum())
        print(f"  {len(de_test)} parches de test; {len(de_test) - n_limpios} contienen "
              f"también píxeles de entrenamiento (no se evalúan) y {n_limpios} no.")
        if 0 < len(de_test) and n_limpios < MIN_PARCHES_ESTRATO:
            avisos.aviso(f"Solo {n_limpios} parches de test no tocan entrenamiento: el "
                         "estrato 'sin_entrenamiento' (la comparación limpia entre el "
                         "fine-tuning y los modelos sin ajustar) tiene poco respaldo.")

    fuga = bc.comprobar_fuga(df)
    if len(fuga):
        fuga.to_csv(salida / "fuga_espacial.csv", index=False)
        texto = (f"FUGA: {fuga['id_test'].nunique()} parches de test solapan con "
                 "entrenamiento o validación (fuga_espacial.csv).")
        if DETENER_SI_FUGA:
            print(f"\n{texto}\nSe detiene. Corrige la partición o pon "
                  "DETENER_SI_FUGA = False para evaluar igualmente.")
            return 1
        avisos.aviso(texto + " Los resultados están inflados.")
    elif df["x"].isna().all():
        avisos.aviso("Sin coordenadas en el manifest: no se puede comprobar que "
                     "test no solape con entrenamiento.")

    df_test = df[df["particion"] == "test"]
    df_val = df[df["particion"] == "val"]
    if df_test.empty:
        print("No hay parches de test en el manifest.")
        return 1
    hay_val = len(df_val) > 0
    if not hay_val:
        avisos.aviso("Sin partición de validación: P1 y el MDP conservador se "
                     "calibran dejando fuera la zona evaluada. Con pocas zonas "
                     "la calibración es inestable.")
        if df_test["zona"].nunique() < 2:
            avisos.aviso("Una sola zona y sin validación: P1 no se puede "
                         "calcular. Solo habrá P0 y P2.")
    print(f"Parches: {len(df_test)} de test, {len(df_val)} de validación. "
          f"Procesos: {N_PROCESOS}.")

    _EST["modelos"] = modelos
    # ---- Pasada 1: calibración ------------------------------------------------
    bc.titulo("Pasada 1 de 2 · calibración de P1")
    df_cal = df_val if hay_val else df_test
    partes = _ejecutar(_calibrar_trozo, df_cal.to_dict("records"), "calibración")
    acum = _fusionar([p[0] for p in partes])
    calibrador = Calibrador(acum, hay_val)
    _EST["calibrador"] = calibrador

    # ---- Pasada 2: evaluación -------------------------------------------------
    bc.titulo("Pasada 2 de 2 · métricas y obstáculos")
    filas_eval = df_test.to_dict("records") + df_val.to_dict("records")
    partes = _ejecutar(_evaluar_trozo, filas_eval, "evaluación")
    filas = [f for p in partes for f in p["filas"]]
    if not filas:
        print("No se ha podido evaluar ningún parche: revisa que las etiquetas "
              "existan y que los ids de la caché coincidan con el manifest.")
        return 1
    dfp = pd.DataFrame(filas)
    faltan = _fusionar([p["faltan"] for p in partes])
    for nombre, n in sorted(faltan.items()):
        avisos.aviso(f"{nombre}: faltan {int(n)} predicciones en la caché "
                     "(parches sin inferir). Sus cifras salen de menos parches; "
                     "relanza 01_inferencia.py para completarlo.")

    # ---- Estratos derivados ---------------------------------------------------
    for col in ("media_pred", "media_ref", "p95_pred", "p95_ref", "cob_pred",
                "cob_ref", "corr_residuo", "relieve"):
        if col not in dfp:
            dfp[col] = np.nan
    d = pd.to_numeric(dfp["desfase"], errors="coerce")
    dfp["desfase_bin"] = np.select(
        [d <= 3, d <= 6, d <= 9, d > 9], ["<=3 años", "4-6 años", "7-9 años",
                                          ">=10 años"], default="")
    idx = np.digitize(dfp["relieve"].fillna(-1), RELIEVE_BORDES)
    dfp["relieve_bin"] = np.where(dfp["relieve"].notna(),
                                  np.array(NOMBRES_RELIEVE)[idx], "")
    dfp["siose"] = dfp["siose"].fillna("").astype(str)
    dfp["contacto"] = dfp["contacto"].fillna("").astype(str)

    # ---- Tablas ---------------------------------------------------------------
    bc.titulo("Agregación y escritura de tablas")
    resumen = _resumir(dfp)
    tiene_p0 = set(map(tuple, dfp.loc[dfp["protocolo"] == "P0",
                                      ["tarea", "modelo", "variante"]].to_numpy()))
    resumen["principal"] = [
        p == ("P0" if (t, m, v) in tiene_p0 else "P1")
        for t, m, v, p in zip(resumen["tarea"], resumen["modelo"],
                              resumen["variante"], resumen["protocolo"])]
    refs = _referencias(resumen)
    boot = _bootstrap(dfp, refs, avisos)

    primeras = _CLAVE + ["id", "zona", "gsd", "gsd_bin", "siose", "desfase", "bloque"]
    dfp[primeras + [c for c in dfp.columns if c not in primeras]].to_csv(
        salida / "metricas_parche.csv", index=False, float_format="%.6g")
    resumen.to_csv(salida / "resumen.csv", index=False, float_format="%.6g")
    for tarea in TAREAS:
        r = _ranking(resumen, boot, dfp, tarea)
        if len(r):
            r.to_csv(salida / f"ranking_{tarea}.csv", index=False, float_format="%.6g")

    g = dfp[dfp["tarea"] == "mdsn"]
    if len(g):
        filas_h = []
        ag = g.groupby(["modelo", "variante", "protocolo"])
        for k, nombre in enumerate(NOMBRES_ALTURA):
            s = ag[[f"n_h{k}", f"sae_h{k}", f"se_h{k}"]].sum().reset_index()
            s["estrato_altura"] = nombre
            s["orden"] = k
            s["n"] = s[f"n_h{k}"]
            s["mae"] = s[f"sae_h{k}"] / s["n"].where(s["n"] > 0)
            s["sesgo"] = s[f"se_h{k}"] / s["n"].where(s["n"] > 0)
            filas_h.append(s[["modelo", "variante", "protocolo", "estrato_altura",
                              "orden", "n", "mae", "sesgo"]])
        pd.concat(filas_h).to_csv(salida / "mdsn_por_altura.csv", index=False,
                                  float_format="%.6g")

    obst = _tabla_obstaculos(_fusionar([p["obst"] for p in partes]))
    if len(obst):
        obst.to_csv(salida / "obstaculos.csv", index=False, float_format="%.6g")
    sev = _fusionar([p["sev"] for p in partes])
    if sev:
        s = pd.DataFrame([list(k) + list(v) for k, v in sev.items()], columns=[
            "zona", "gsd_bin", "modelo", "variante", "protocolo", "celda_m",
            "n", "n_menor", "n_mayor", "suma_dif", "suma_abs"])
        s = s.groupby(["modelo", "variante", "protocolo", "celda_m"])[
            ["n", "n_menor", "n_mayor", "suma_dif", "suma_abs"]].sum().reset_index()
        s[["n", "n_menor", "n_mayor"]] = s[["n", "n_menor", "n_mayor"]].round().astype("int64")
        s["frac_pendiente_menor_que_real"] = s["n_menor"] / s["n"]
        s["frac_pendiente_mayor_que_real"] = s["n_mayor"] / s["n"]
        s["frac_dentro_del_margen"] = 1 - (s["n_menor"] + s["n_mayor"]) / s["n"]
        s["sesgo_grados"] = s["suma_dif"] / s["n"]
        s["mae_grados"] = s["suma_abs"] / s["n"]
        s.drop(columns=["suma_dif", "suma_abs"]).to_csv(
            salida / "severidad_pendiente.csv", index=False, float_format="%.6g")
    curva, elegidos = _tablas_mdp(_fusionar([p["mdp"] for p in partes]), hay_val)
    if len(curva):
        curva.to_csv(salida / "mdp_curva.csv", index=False, float_format="%.6g")
    if len(elegidos):
        elegidos.to_csv(salida / "mdp_conservador.csv", index=False, float_format="%.6g")
    fallos = _fusionar([p["fallos"] for p in partes])
    if fallos:
        nb = len(BORDES_FALLOS_M) - 1
        filas_f = []
        for (mod, var, pro, cri), v in fallos.items():
            for i in range(nb):
                sup = BORDES_FALLOS_M[i + 1]
                filas_f.append(dict(
                    modelo=mod, variante=var, protocolo=pro, criterio=cri,
                    orden=i, altura=(f"{BORDES_FALLOS_M[i]:g}-{sup:g} m"
                                     if sup < 1e8 else f">{BORDES_FALLOS_M[i]:g} m"),
                    n_no_detectados=int(v[i]), n_obstaculos=int(v[nb + i]),
                    frac_no_detectada=v[i] / v[nb + i] if v[nb + i] > 0 else np.nan))
        pd.DataFrame(filas_f).to_csv(salida / "fallos_por_altura.csv", index=False,
                                     float_format="%.6g")
    brecha = _fusionar([p["brecha"] for p in partes])
    if brecha:
        b = pd.DataFrame([list(k) + list(v) for k, v in brecha.items()], columns=[
            "zona", "celda_m", "umbral_pendiente", "umbral_altura", "tolerancia_m",
            "n_val", "n_alto", "n_alto_no_visto", "n_pend"])
        claves = ["celda_m", "umbral_pendiente", "umbral_altura", "tolerancia_m"]
        tot = b.groupby(claves)[["n_val", "n_alto", "n_alto_no_visto", "n_pend"]].sum().reset_index()
        tot.insert(0, "zona", "todas")
        b = pd.concat([tot, b], ignore_index=True)
        cuentas = ["n_val", "n_alto", "n_alto_no_visto", "n_pend"]
        b[cuentas] = b[cuentas].round().astype("int64")
        b["frac_obstaculo_por_altura"] = b["n_alto"] / b["n_val"]
        b["frac_obstaculo_por_pendiente"] = b["n_pend"] / b["n_val"]
        b["frac_altura_no_vista_por_pendiente"] = b["n_alto_no_visto"] / b["n_alto"].where(b["n_alto"] > 0)
        b.to_csv(salida / "criterio_pendiente_vs_altura.csv", index=False,
                 float_format="%.6g")

    filas_c = []
    for (nombre, tarea, variante) in sorted(calibrador.indice):
        for gb in sorted(df_test["gsd_bin"].unique()):
            zonas = [None] if hay_val else sorted(df_test["zona"].unique())
            for z in zonas:
                par = calibrador.parametros(nombre, tarea, variante, gb, z)
                if par:
                    filas_c.append(dict(
                        modelo=nombre, tarea=tarea, variante=variante, gsd_bin=gb,
                        zona_excluida=z or "", escala=par["a"],
                        desplazamiento=par["b"], ventana_m=par["ventana"],
                        n_pix=par["n"], agrupa_todos_los_gsd=par["agrupado"],
                        escala_negativa=bool(par["a"] < 0)))
    pd.DataFrame(filas_c).to_csv(salida / "calibracion.csv", index=False,
                                 float_format="%.6g")

    cob = pd.DataFrame([c for p in partes for c in p["cob"]])
    cob.to_csv(salida / "cobertura.csv", index=False, float_format="%.4g")
    _avisos_de_muestra(df_test, cob, avisos).to_csv(
        salida / "parches_por_estrato.csv", index=False)

    hist = _fusionar([p["hist"] for p in partes])
    if hist:
        np.savez_compressed(salida / "hist2d.npz", bordes=_BORDES_HIST,
                            **{k: v.astype(np.float32) for k, v in hist.items()})

    neg = pd.DataFrame(filas_c)
    if len(neg):
        malos = neg[neg["escala_negativa"] & np.array([_es_real(m) for m in neg["modelo"]])]
        for (m, t), _ in malos.groupby(["modelo", "tarea"]):
            avisos.aviso(f"{m} en {t}: la calibración P1 da escala NEGATIVA. El "
                         "modelo ordena las alturas al revés de lo esperado por "
                         "su tipo de salida; en nadir no tiene noción estable.")

    config = dict(
        fecha=time.strftime("%Y-%m-%d %H:%M"), hay_validacion=hay_val,
        n_test=int(len(df_test)), n_val=int(len(df_val)),
        zonas=sorted(df_test["zona"].unique().tolist()),
        gsd=sorted(df_test["gsd_bin"].unique().tolist()),
        modelos={k: v.get("salida") for k, v in modelos.items()},
        tareas_evaluadas=sorted(dfp["tarea"].unique().tolist()),
        referencias={k: list(v) for k, v in refs.items()},
        umbrales_pendiente=UMBRALES_PENDIENTE, umbrales_altura=UMBRALES_ALTURA,
        celdas_pendiente_m=CELDAS_PENDIENTE_M, tolerancias_m=TOLERANCIAS_M,
        mdp=dict(celda_m=MDP_CELDA_M, umbral=MDP_UMBRAL, altura=MDP_ALTURA,
                 tolerancia_m=MDP_TOLERANCIA_M, recall_objetivo=MDP_RECALL_OBJETIVO),
        nombres_altura=NOMBRES_ALTURA, nombres_relieve=NOMBRES_RELIEVE,
        margen_severidad=MARGEN_SEVERIDAD, min_parches_estrato=MIN_PARCHES_ESTRATO,
        mdt_zero_shot=MDT_ZERO_SHOT, modo_particion=bc.MODO_PARTICION,
        mdt_benchmark=bc.MDT_BENCHMARK, min_frac_fase=bc.MIN_FRAC_FASE,
        dataset=str(bc.DATASET))
    (salida / "configuracion.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---- Resumen por consola --------------------------------------------------
    for tarea in TAREAS:
        f = salida / f"ranking_{tarea}.csv"
        if not f.exists():
            continue
        r = pd.read_csv(f)
        print(f"\n{tarea.upper()} · habilidad frente a la línea base trivial "
              "(1 = perfecto, 0 = igual que no hacer nada, <0 = peor):")
        vista = r[["modelo", "variante", "protocolo", "habilidad_mae",
                   "habilidad_oraculo_P2", "mae", "n_parches"]].head(12)
        print(vista.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    avisos.resumen()
    avisos.guardar(salida / "avisos.txt")
    print(f"\nHecho en {(time.time() - t0) / 60:.1f} min. Tablas en {salida}")
    print("Siguiente paso: python 03_figuras_e_informe.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())

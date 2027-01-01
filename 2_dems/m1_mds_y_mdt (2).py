"""
m1: de las nubes de puntos LiDAR (LAZ/LAS) de una zona y la ortofoto PNOA, genera las etiquetas de altura sobre la rejilla de la
ortofoto (la de 0,25 m):

  nDSM  (MDSn) altura sobre el suelo = MDS - MDT, a la resolución de la ortofoto (0,25 m). MDS = z máxima de los puntos en el
        píxel (árboles, edificios...). Hay huecos donde ningún punto cae en el píxel (NO se rellenan). Se guarda SIN recortar.
        Bandas: 1 = nDSM (m) | 2 = 1 si el suelo de esa celda es medido (0 = interpolado) | 3 = 1 si es inconsistente (< NDSM_INCONSISTENTE_M).
        Solo se marca como inconsistente lo MUY negativo: un valor entre -2 y 0 m puede ser real (zanjas, cunetas, cauces) o error del MDT.
  MDT   terreno desnudo: media de los puntos de suelo en celdas de cada RES de RES_MDT_LISTA (0,5 y 1 m), interpolado donde faltan
        puntos (hasta BUSQUEDA_M metros del dato más cercano). Bandas: 1 = MDT (m) | 2 = nº de puntos de suelo de la celda (0 = interpolada).
        El nDSM usa el MDT de RES_MDT_LISTA[0] (0,5 m) interpolado bilinealmente a 0,25 m.
  MDS   superficie (terreno + objetos): z máxima de los puntos en cada píxel de 0,25 m, con huecos. Se guarda (GUARDAR_MDS = True) porque
        m2 saca de él la etiqueta 'mds' (superficie relativa a la media del parche). Una banda, misma rejilla que el nDSM.

Una zona = UN bloque contiguo de teselas de 1 x 1 km (p. ej. 4 x 4). Cambios importantes respecto a la versión anterior:
  - La zona se procesa entera: si las teselas no son contiguas da un ERROR que lo explica (con ellas separadas habría que rellenar
    kilómetros sin medir o dejar bordes falsos). Si faltan teselas DENTRO del bloque, sigue y esas celdas quedan sin etiqueta: la
    máscara de cobertura sale de las huellas de las teselas (nombre XXX-YYYY = xmin_km-ymax_km) y no se interpola entre teselas ausentes.
  - Si un LAZ cae parcial o totalmente fuera de la ortofoto: AVISO (no bloquea); solo se genera la parte que cubre la ortofoto.
  - NODATA es numérico (-9999). Con None, las comparaciones del MDT/m2 fallaban sin avisar.
  - Clase 12 (solape entre pasadas): se acepta como suelo si está a <= TOL_SOLAPE_M del terreno medido (USAR_CLASE_SOLAPE_COMO_SUELO). Se
    informa del efecto (celdas medidas antes/después y cuánto cambia el MDT).
  - Test de RGB: compara el color que lleva cada punto del LAZ con la ortofoto (en una ventana central). Si son la misma imagen no
    hace nada más. Si son distintas, además guarda el color del LAZ como ráster de 0,5 m (rgb_laz_0.5m_<caso>.tif) para usarlo como
    segunda imagen. El resultado queda en rgb_test_<caso>.json (m2 lo lee). Si no se puede leer la ortofoto: NO_CONCLUYENTE.
  - Guarda bloque_<caso>.json con las teselas y la extensión (m2 lo usa para elegir el bloque de test).

Salidas por zona en OUTPUT_DIR: ndsm_0.25m_<caso>.tif, mds_0.25m_<caso>.tif, mdt_0.5m_<caso>.tif, mdt_1m_<caso>.tif, bloque_<caso>.json, rgb_test_<caso>.json,
<caso>_comprobacion.png y, solo si el color del LAZ es distinto: rgb_laz_0.5m_<caso>.tif.

Memoria: para 16 km² a 0,25 m hacen falta unos 3-4 GB de RAM en el pico (MDS + sumas del MDT + clase 12).

Uso:  python3 -u m1_mds_y_mdt.py > salida_m1.log 2>&1      (después: python3 resumen_log_m1.py salida_m1.log)
Perfil de parámetros (opcional): PERFIL=perfil_90gb.json python3 -u m1_mds_y_mdt.py ...  cambia las variables que diga ese archivo (ver perfil.py).
Solo usa laspy, numpy, rasterio y matplotlib.
"""

import glob
import json
import re
import sys
from pathlib import Path

import laspy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio import Affine
from rasterio.errors import RasterioError
from rasterio.fill import fillnodata
from rasterio.windows import Window, transform as transformada_ventana

# =====================================================
# CONFIGURACIÓN
# =====================================================

OUTPUT_DIR = "mds_y_mdt"
CLASES_RUIDO = (7, 18)              # se descartan SIEMPRE (ASPRS: 7 = ruido bajo, 18 = ruido alto)
CLASE_SUELO = 2
CLASE_SOLAPE = 12                   # puntos de solape entre pasadas (ya no llevan su clase original)
USAR_CLASE_SOLAPE_COMO_SUELO = True # aceptar como suelo los de clase 12 a <= TOL_SOLAPE_M del terreno (ver docstring)
TOL_SOLAPE_M = 0.15
RES_MDT_LISTA = (0.5, 1.0)          # m por celda de los MDT a guardar; múltiplos del píxel de la ortofoto y de la primera de la lista
                                    # (la primera es el MDT de referencia del nDSM y la base de acumulación)
BUSQUEDA_M = 100.0                  # distancia máx. (EN METROS) al dato más cercano para interpolar; más allá queda NODATA
SUAVIZADO_RELLENO = 3               # pasadas de suavizado SOLO sobre las celdas interpoladas; 0 = nada
CHUNK = 5_000_000                   # puntos leídos de golpe (baja si te quedas sin RAM)
NODATA = -9999.0                    # NUMÉRICO (con None se rompen las comparaciones de m1/m2)
NDSM_INCONSISTENTE_M = -2.0         # nDSM por debajo de esto: marcado como inconsistente (banda 3); no se recorta nada
GUARDAR_MDS = True                  # guarda mds_0.25m_<caso>.tif (MDS bruto, ~1 GB por zona de 16 km²). m2 lo NECESITA para la etiqueta 'mds'
LADO_COMPROBACION_M = 400           # lado (m) de la zona central de la figura de comprobación
LADO_TESELA_M = 1000.0

# test de RGB (color del LAZ vs ortofoto)
RGB_VENTANA_M = 500.0               # lado de la ventana central donde se compara
RGB_MAX_PUNTOS = 200_000
RGB_TOL_MEDIANA = 4.0               # niveles (0-255): mediana de |LAZ - ortofoto| (media de los 3 canales) para decir "igual" (cabe JPEG)
RGB_TOL_P90 = 25.0                  # y percentil 90 de lo mismo
RES_RGB_LAZ = 0.5                   # m por píxel del ráster de color del LAZ
RGB_BUSQUEDA_CELDAS = 4             # relleno de huecos de ese ráster (celdas)

# Cada zona: "lidar" = carpetas con las teselas (todas las .laz/.las que haya dentro, recursivo), patrones con * o ficheros sueltos;
# "ortofoto" = la ortofoto de 0,25 m cuya rejilla se usa.

direccion_pnoa = rf"/home/jovyan/A10_benchmark_depth/PNOAs"

casos = {
    # "1. La Marañosa (Madrid)": {
    #    "lidar": [rf"{direccion_pnoa}/dem_1_PNOA_ANUAL_2020_OF_ETRS89_HU30_h25_0582"],
    #    "ortofoto": rf"{direccion_pnoa}/1. La Marañosa (Madrid)/PNOA_ANUAL_2020_OF_ETRS89_HU30_h25_0582-2.tif"
    # },
    # "2. Valsaín (Segovia)": {
    #    "lidar": [rf"{direccion_pnoa}/dem_2_PNOA_ANUAL_2020_OF_ETRS89_HU30_h25_0483-4"],
    #    "ortofoto": rf"{direccion_pnoa}/2. Valsaín (Segovia)/PNOA_ANUAL_2020_OF_ETRS89_HU30_h25_0483-4.tif"
    # },
    # "3. Selva de Irati (Navarra)": {
    #    "lidar": [rf"{direccion_pnoa}/dem_3_PNOA_ANUAL_2014_OF_ETRS89_HU30_h25_0117-1"],
    #    "ortofoto": rf"{direccion_pnoa}/3. Selva de Irati (Navarra)/PNOA_ANUAL_2020_OF_ETRS89_HU30_h25_0117-1.tif"
    # },
    # "4. Monfragüe (Cáceres) Dehesa": {
    #     "lidar": [rf"{direccion_pnoa}/dem_4_H30_PNOA_ANUAL_2012_OF_ETRS89_HU30_h25_0623-4"],
    #     "ortofoto": rf"{direccion_pnoa}/4. Monfragüe (Cáceres)/PNOA_ANUAL_2019_OF_ETRS89_HU30_h25_0623-4.tif"
    # },
    # "5. Sierra de Cazorla (Jaén)": { 
    #    "lidar": [rf"{direccion_pnoa}/dem_5_PNOA_ANUAL_2016_OF_ETRS89_HU30_h25_0928-2"],
    #    "ortofoto": rf"{direccion_pnoa}/5. Sierra de Cazorla (Jaén)/PNOA_ANUAL_2019_OF_ETRS89_HU30_h25_0928-2.tif"
    # },
    # "6. Los Monegros (Zaragoza)": {
    #     "lidar": [rf"{direccion_pnoa}/dem_6_PNOA_H30_ANUAL_2015_OF_ETRS89_HU30_h25_0386-3"],
    #     "ortofoto": rf"{direccion_pnoa}/6. Los Monegros (Zaragoza)/PNOA_ANUAL_2021_OF_ETRS89_HU30_h25_0386-3.tif"
    # },
    # "7. Desierto de Tabernas (Almería)": {
    #     "lidar": [rf"{direccion_pnoa}/dem_7_PNOA_ANUAL_2019_OF_ETRS89_HU30_h25_1030-1"],
    #     "ortofoto": rf"{direccion_pnoa}/7. Desierto de Tabernas (Almería)/PNOA_ANUAL_2019_OF_ETRS89_HU30_h25_1030-1.tif"
    # },
    # "8. Tablas de Daimiel (Ciudad Real)": {
    #     "lidar": [rf"{direccion_pnoa}/dem_8_PNOA_ANUAL_2015_OF_ETRS89_HU30_h25_0760-2"],
    #     "ortofoto": rf"{direccion_pnoa}/8. Tablas de Daimiel (Ciudad Real)/PNOA_ANUAL_2021_OF_ETRS89_HU30_h25_0760-2.tif"
    # },
    # "9. Doñana (Huelva)": {
    #     "lidar": [rf"{direccion_pnoa}/dem_9_PNOA_AND_ANUAL_2013_OF_ETRS89_HU29_h25_1033-1"],
    #     "ortofoto": rf"{direccion_pnoa}/9. Donana (Huelva)/PNOA_ANUAL_2016_OF_ETRS89_HU29_h25_1033-1.tif"
    # },
    "A. Sierra Nevada (Granada)": { #FALTA
        "lidar": [rf"{direccion_pnoa}/zonaA"],
        "ortofoto": rf"{direccion_pnoa}/A. Sierra Nevada (Granada)/PNOA_ANUAL_2019_OF_ETRS89_HU30_h25_1027-1.tif"
     }
}

SUFIJOS_LIDAR = (".laz", ".las")

import perfil
perfil.aplicar(globals(), "m1_mds_y_mdt")


# =====================================================
# TESELAS, CONTIGÜIDAD Y COBERTURA
# =====================================================

def expandir_lidar(entradas):
    """Carpetas -> sus .laz/.las (recursivo); patrones con * -> glob; ficheros -> tal cual. Sin duplicados, ordenados."""
    out = []
    for e in entradas:
        p = Path(e)
        if p.is_dir():
            out += [f for f in p.rglob("*") if f.suffix.lower() in SUFIJOS_LIDAR]
        elif any(ch in str(e) for ch in "*?["):
            out += [Path(f) for f in glob.glob(str(e), recursive=True) if Path(f).suffix.lower() in SUFIJOS_LIDAR]
        else:
            out.append(p)
    return sorted({str(f) for f in out})


def info_laz(ruta):
    """Extensión, nº de puntos, EPSG (si lo trae) y si lleva color, leyendo solo la cabecera."""
    with laspy.open(ruta) as f:
        h = f.header
        try:
            crs = h.parse_crs()
            epsg = crs.to_epsg() if crs is not None else None
        except Exception:
            epsg = None
        color = "red" in h.point_format.dimension_names
        return float(h.mins[0]), float(h.mins[1]), float(h.maxs[0]), float(h.maxs[1]), int(h.point_count), epsg, color


def huella_tesela(ruta, hdr):
    """Huella (xmin, ymin, xmax, ymax). Por el nombre XXX-YYYY (= xmin_km - ymax_km); si no cuadra con la cabecera, la de la cabecera."""
    m = re.search(r"(?<!\d)(\d{3})-(\d{4})(?!\d)", Path(ruta).name)
    xmin_h, ymin_h, xmax_h, ymax_h = hdr[:4]
    if m:
        x0, y1 = int(m.group(1)) * LADO_TESELA_M, int(m.group(2)) * LADO_TESELA_M
        r = (x0, y1 - LADO_TESELA_M, x0 + LADO_TESELA_M, y1)
        if xmin_h >= r[0] - 50 and xmax_h <= r[2] + 50 and ymin_h >= r[1] - 50 and ymax_h <= r[3] + 50:
            return r, "nombre"
        print(f"⚠️  {Path(ruta).name}: la huella que da el nombre {tuple(int(v) for v in r)} no contiene los puntos de la cabecera "
              f"{tuple(int(v) for v in hdr[:4])}; uso la de la cabecera.")
    return (xmin_h, ymin_h, xmax_h, ymax_h), "cabecera"


def componentes(rects, tol=1.0):
    """Grupos de rectángulos conectados (comparten borde con longitud > 0)."""
    n = len(rects)
    padre = list(range(n))

    def raiz(i):
        while padre[i] != i:
            padre[i] = padre[padre[i]]
            i = padre[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            a, b = rects[i], rects[j]
            ox, oy = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
            if (ox > tol and oy >= -tol) or (oy > tol and ox >= -tol):
                padre[raiz(i)] = raiz(j)
    grupos = {}
    for i in range(n):
        grupos.setdefault(raiz(i), []).append(i)
    return list(grupos.values())


def mascara_cobertura(rects, c0, f0, res, hg, wg):
    """Celdas (centro dentro de alguna huella) cubiertas por teselas. Rejilla: esquina sup. izq. (c0, f0), celdas de `res` m."""
    m = np.zeros((hg, wg), dtype=bool)
    for x0, y0, x1, y1 in rects:
        ca, cb = max(0, int(np.ceil((x0 - c0) / res - 0.5))), min(wg, int(np.ceil((x1 - c0) / res - 0.5)))
        ra, rb = max(0, int(np.floor((f0 - y1) / res - 0.5)) + 1), min(hg, int(np.floor((f0 - y0) / res - 0.5)) + 1)
        if cb > ca and rb > ra:
            m[ra:rb, ca:cb] = True
    return m


# =====================================================
# UTILIDADES NUMÉRICAS
# =====================================================

def pendiente_grados(mdt, res):
    gy, gx = np.gradient(mdt, res)
    return np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)


def estadisticas_pendiente(M, res):
    """Mediana y p95 de la pendiente de M (NaN = sin dato), por franjas para no gastar memoria."""
    vals = []
    for a in range(0, M.shape[0], 1024):
        lo, hi = max(0, a - 1), min(M.shape[0], a + 1025)
        p = pendiente_grados(M[lo:hi], res)[a - lo:a - lo + min(1024, M.shape[0] - a)]
        vals.append(p[np.isfinite(p)][::7])
    v = np.concatenate(vals)
    return tuple(np.percentile(v, [50, 95])) if v.size else (float("nan"), float("nan"))


def agregar(a, k, dtype=None):
    """Suma bloques k x k (rellena con 0 hasta múltiplo de k)."""
    h, w = a.shape
    hp, wp = -(-h // k) * k, -(-w // k) * k
    if (hp, wp) != (h, w):
        a = np.pad(a, ((0, hp - h), (0, wp - w)))
    return a.reshape(hp // k, k, wp // k, k).sum(axis=(1, 3), dtype=dtype or a.dtype)


def interpolar_mdt(suma, cuenta, cobertura, res):
    """MDT por celda: media de los puntos de suelo; huecos interpolados hasta BUSQUEDA_M; fuera de cobertura, NODATA."""
    medido = cuenta > 0
    mdt = np.full(suma.shape, NODATA, dtype=np.float32)
    mdt[medido] = (suma[medido] / cuenta[medido]).astype(np.float32)
    if medido.any():
        mdt = fillnodata(mdt, mask=medido.astype(np.uint8), max_search_distance=max(1.0, BUSQUEDA_M / res),
                         smoothing_iterations=SUAVIZADO_RELLENO)
    mdt[~cobertura] = NODATA
    return mdt


def muestrear_bilineal(G, x, y, res, nodata_nan=True):
    """G (h, w) con NaN = sin dato, celdas de `res` m con (0, 0) en la esquina sup. izq.; x, y = distancia a esa esquina (y hacia abajo).
    Interpolación bilineal entre centros de celda; NaN si algún vecino es NaN."""
    h, w = G.shape
    u, v = x / res - 0.5, y / res - 0.5
    i0, j0 = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    fu, fv = (u - i0).astype(np.float32), (v - j0).astype(np.float32)
    ia, ib = np.clip(i0, 0, w - 1), np.clip(i0 + 1, 0, w - 1)
    ja, jb = np.clip(j0, 0, h - 1), np.clip(j0 + 1, 0, h - 1)
    return (G[ja, ia] * (1 - fu) * (1 - fv) + G[ja, ib] * fu * (1 - fv) + G[jb, ia] * (1 - fu) * fv + G[jb, ib] * fu * fv)


def ndsm_filas(mds, G, medido, j0, j1, k):
    """nDSM (y marca de suelo medido) para las filas j0..j1 de la rejilla fina: MDS - MDT bilineal. G: MDT de referencia (NaN sin dato),
    k = píxeles finos por celda de G. Devuelve (nd con NaN sin dato, suelo_medido float32)."""
    hh, ww = mds.shape
    hg, wg = G.shape
    j = np.arange(j0, j1)
    p = (j + 0.5) / k - 0.5
    i0 = np.floor(p).astype(np.int64)
    fr = (p - i0).astype(np.float32)
    A = G[np.clip(i0, 0, hg - 1)] * (1 - fr)[:, None] + G[np.clip(i0 + 1, 0, hg - 1)] * fr[:, None]
    c = np.arange(ww)
    q = (c + 0.5) / k - 0.5
    ci = np.floor(q).astype(np.int64)
    cf = (q - ci).astype(np.float32)
    ref = A[:, np.clip(ci, 0, wg - 1)] * (1 - cf) + A[:, np.clip(ci + 1, 0, wg - 1)] * cf
    m = mds[j0:j1]
    nd = np.where(np.isfinite(m) & np.isfinite(ref), m - ref, np.nan).astype(np.float32)
    med = medido[np.clip(j // k, 0, hg - 1)][:, np.clip(c // k, 0, wg - 1)].astype(np.float32)
    return nd, med


# =====================================================
# TEST DE RGB (color del LAZ vs ortofoto)
# =====================================================

def color_8bit(rgb):
    """Color de LAS (16 bit) a 0-255. Si todo son múltiplos de 256 (8 bit desplazado), /256; si no, escala 65535."""
    rgb = np.asarray(rgb, dtype=np.int64)
    if rgb.size == 0:
        return rgb
    if (rgb % 256 == 0).all():
        return rgb // 256
    if rgb.max() > 255:
        return np.round(rgb / 257.0).astype(np.int64)
    return rgb


def test_rgb(nombre, ruta_laz, ortofoto, T, W, H, tesela_rect):
    """Compara el color de los puntos de la ventana central de UNA tesela con los píxeles de la ortofoto en ese punto."""
    res = {"resultado": "NO_CONCLUYENTE", "motivo": ""}
    px, py = T.a, -T.e
    cx, cy = (tesela_rect[0] + tesela_rect[2]) / 2, (tesela_rect[1] + tesela_rect[3]) / 2
    xa, xb, ya, yb = cx - RGB_VENTANA_M / 2, cx + RGB_VENTANA_M / 2, cy - RGB_VENTANA_M / 2, cy + RGB_VENTANA_M / 2
    xs, ys, rgbs = [], [], []
    with laspy.open(ruta_laz) as f:
        for pts in f.chunk_iterator(CHUNK):
            x, y = np.asarray(pts.x), np.asarray(pts.y)
            s = (x >= xa) & (x < xb) & (y >= ya) & (y < yb) & ~np.isin(np.asarray(pts.classification), CLASES_RUIDO)
            if s.any():
                xs.append(x[s]); ys.append(y[s])
                rgbs.append(np.stack([np.asarray(pts.red)[s], np.asarray(pts.green)[s], np.asarray(pts.blue)[s]], 1))
    if not xs:
        res["motivo"] = "no hay puntos en la ventana central de la tesela"
        return res
    x, y, rgb = np.concatenate(xs), np.concatenate(ys), color_8bit(np.concatenate(rgbs))
    if len(x) > RGB_MAX_PUNTOS:
        s = np.random.default_rng(0).choice(len(x), RGB_MAX_PUNTOS, replace=False)
        x, y, rgb = x[s], y[s], rgb[s]
    if rgb.max() == 0:
        res.update(resultado="SIN_COLOR", motivo="el LAZ lleva RGB pero todo es 0")
        return res
    col, fil = np.floor((x - T.c) / px).astype(np.int64), np.floor((T.f - y) / py).astype(np.int64)
    dentro = (col >= 0) & (col < W) & (fil >= 0) & (fil < H)
    if dentro.sum() < 1000:
        res["motivo"] = "la ventana central cae fuera de la ortofoto"
        return res
    x, y, rgb, col, fil = x[dentro], y[dentro], rgb[dentro], col[dentro], fil[dentro]
    c0, c1, r0, r1 = col.min(), col.max() + 1, fil.min(), fil.max() + 1
    try:
        with rasterio.open(ortofoto) as src:
            orto = np.moveaxis(src.read([1, 2, 3], window=Window(c0, r0, c1 - c0, r1 - r0)), 0, -1).astype(np.int64)
    except (RasterioError, ValueError, OSError) as e:
        res["motivo"] = f"no se pudo leer la ortofoto ({type(e).__name__}: ¿fichero truncado o dañado?)"
        return res
    ref = orto[fil - r0, col - c0]
    valido = ref.max(axis=1) > 0
    if valido.sum() < 1000:
        res["motivo"] = "la ortofoto es nodata (0) en la ventana"
        return res
    d = np.abs(ref[valido] - rgb[valido]).mean(axis=1)
    med, p90 = float(np.median(d)), float(np.percentile(d, 90))
    # ¿el color del LAZ es constante por píxel de la ortofoto? (indica que se muestreó de un ráster de esa rejilla)
    clave = fil[valido] * 10_000_000 + col[valido]
    o = np.argsort(clave, kind="stable")
    k, v = clave[o], rgb[valido][o]
    ini = np.r_[0, np.nonzero(np.diff(k))[0] + 1]
    multi = np.diff(np.r_[ini, len(k)]) > 1
    cte = float(((np.maximum.reduceat(v, ini, axis=0) == np.minimum.reduceat(v, ini, axis=0)).all(axis=1))[multi].mean()) if multi.any() else float("nan")
    igual = med <= RGB_TOL_MEDIANA and p90 <= RGB_TOL_P90
    res.update(resultado="IGUAL" if igual else "DISTINTA", n_puntos=int(valido.sum()), mediana=med, p90=p90,
               color_constante_por_pixel=cte, motivo="")
    return res


# =====================================================
# GENERACIÓN DE UNA ZONA
# =====================================================

def generar(nombre, lidar_entradas, ortofoto):
    out = Path(OUTPUT_DIR)
    lidar_files = expandir_lidar(lidar_entradas)
    if not lidar_files:
        raise ValueError(f"no hay ningún .laz/.las en {lidar_entradas}")
    with rasterio.open(ortofoto) as src:
        T, crs, W, H, b = src.transform, src.crs, src.width, src.height, src.bounds
    if T.b != 0 or T.d != 0:
        raise ValueError("La ortofoto está girada; este script no lo soporta")
    px, py = T.a, -T.e
    base = RES_MDT_LISTA[0]
    for r in RES_MDT_LISTA:
        for ref, txt in ((px, "el tamaño de píxel de la ortofoto"), (base, "la primera resolución de RES_MDT_LISTA")):
            if abs(r / ref - round(r / ref)) > 1e-6 or round(r / ref) < 1:
                raise ValueError(f"RES_MDT_LISTA contiene {r} m, que no es múltiplo de {txt} ({ref} m)")
    kb = int(round(base / px))                       # píxeles finos por celda del MDT base

    infos = [info_laz(p) for p in lidar_files]
    nominales, huellas = [], []                      # nominales: la tesela de 1 km; huellas: lo que realmente cubre (incluye puntos fuera del nominal)
    for p, i in zip(lidar_files, infos):
        r, _ = huella_tesela(p, i)
        nominales.append(r)
        huellas.append((min(r[0], i[0]), min(r[1], i[1]), max(r[2], i[2]), max(r[3], i[3])))
    xmin, ymin = min(r[0] for r in huellas), min(r[1] for r in huellas)
    xmax, ymax = max(r[2] for r in huellas), max(r[3] for r in huellas)
    print(f"Ortofoto: x {b.left:.0f}-{b.right:.0f} | y {b.bottom:.0f}-{b.top:.0f} | {W}x{H} px a {px:g} m | EPSG {crs.to_epsg()}")
    print(f"LiDAR   : {len(lidar_files)} fichero(s) | x {xmin:.0f}-{xmax:.0f} | y {ymin:.0f}-{ymax:.0f} | {sum(i[4] for i in infos):,} puntos | "
          f"EPSG {sorted({i[5] for i in infos if i[5]}) or 'no indicado'}")
    epsg_laz = {i[5] for i in infos if i[5]}
    if epsg_laz and crs.to_epsg() not in epsg_laz:
        print(f"⚠️  El EPSG del LiDAR {sorted(epsg_laz)} no coincide con el de la ortofoto ({crs.to_epsg()}): habría que reproyectar.")

    # --- duplicados, contigüidad ---
    for i in range(len(infos)):
        for j in range(i + 1, len(infos)):
            if infos[i][:5] == infos[j][:5]:
                print(f"⚠️  {Path(lidar_files[i]).name} y {Path(lidar_files[j]).name} tienen la misma extensión y nº de puntos: parecen la "
                      f"misma nube (p. ej. dos niveles NPC). Usa solo una para no contar los puntos dos veces.")
            elif huellas[i] == huellas[j]:
                print(f"⚠️  {Path(lidar_files[i]).name} y {Path(lidar_files[j]).name} cubren la MISMA tesela: se suman sus puntos. "
                      f"Comprueba que no son la misma nube.")
    grupos = componentes(huellas)
    if len(grupos) > 1:
        det = " | ".join("[" + ", ".join(Path(lidar_files[i]).name for i in g) + "]" for g in grupos)
        raise ValueError(
            f"los LAZ de esta zona NO forman un único bloque contiguo ({len(grupos)} grupos separados: {det}). m1 procesa cada zona como "
            f"UN bloque con una sola rejilla; con grupos separados habría que etiquetar o interpolar kilómetros sin medir. Descarga las "
            f"teselas que faltan entre ellos o declara cada grupo como una zona distinta en `casos`.")
    area_teselas = len({(round(r[0]), round(r[1])) for r in nominales}) * LADO_TESELA_M ** 2
    n_hueco = round(((xmax - xmin) * (ymax - ymin) - area_teselas) / (LADO_TESELA_M ** 2))
    if n_hueco > 0:
        print(f"⚠️  Faltan ~{n_hueco} tesela(s) DENTRO del rectángulo del bloque: esas celdas quedan sin etiqueta (no se interpola entre teselas ausentes).")

    # --- LiDAR vs ortofoto ---
    fuera = []
    for p, r in zip(lidar_files, huellas):
        ix = max(0.0, min(r[2], b.right) - max(r[0], b.left)) * max(0.0, min(r[3], b.top) - max(r[1], b.bottom))
        frac = ix / max((r[2] - r[0]) * (r[3] - r[1]), 1.0)
        if frac < 0.999:
            fuera.append((Path(p).name, frac))
    for n_, frac in fuera:
        print(f"⚠️  {n_}: " + ("cae TOTALMENTE fuera de la ortofoto." if frac < 0.001 else f"solo el {100 * frac:.0f} % cae dentro de la ortofoto.")
              + " Solo se genera la parte que cubre la ortofoto (descarga más ortofoto si la necesitas).")
    ix0, iy0, ix1, iy1 = max(xmin, b.left), max(ymin, b.bottom), min(xmax, b.right), min(ymax, b.top)
    if ix0 >= ix1 or iy0 >= iy1:
        print("⚠️  El LiDAR NO se solapa con la ortofoto: revisa las rutas o el sistema de coordenadas (huso). No se genera nada.")
        return {"estado": "SIN SOLAPE"}

    col0, col1 = max(0, int(np.floor((ix0 - T.c) / px))), min(W, int(np.ceil((ix1 - T.c) / px)))
    row0, row1 = max(0, int(np.floor((T.f - iy1) / py))), min(H, int(np.ceil((T.f - iy0) / py)))
    ww, hh = col1 - col0, row1 - row0
    wT = transformada_ventana(Window(col0, row0, ww, hh), T)
    hg, wg = -(-hh // kb), -(-ww // kb)
    print(f"Zona con LiDAR: columnas {col0}-{col1}, filas {row0}-{row1} ({ww}x{hh} px; MDT: {wg}x{hg} celdas de {base:g} m)")
    GB = (ww * hh * 4 + hg * wg * (8 + 4 + 4) * 2) / 1e9
    print(f"Memoria estimada (pico): ~{GB * 1.6:.1f} GB")

    # ---------- test de RGB (antes del paso principal: decide si hay que acumular el color) ----------
    tiene_color = all(i[6] for i in infos)
    rgb_res = {"resultado": "SIN_COLOR", "motivo": "algún LAZ no lleva campos de color"}
    if tiene_color:
        # tesela con mayor solape con la ortofoto, la más cercana al centro del bloque
        cxm, cym = (ix0 + ix1) / 2, (iy0 + iy1) / 2
        cand = []
        for k_, r in enumerate(nominales):
            ix = max(0.0, min(r[2], ix1) - max(r[0], ix0)) * max(0.0, min(r[3], iy1) - max(r[1], iy0))
            cand.append((-ix, (r[0] + r[2]) / 2 - cxm, k_))
        cand.sort(key=lambda t: (t[0], abs(t[1])))
        k_t = cand[0][2]
        print(f"Test RGB LAZ vs ortofoto con la tesela {Path(lidar_files[k_t]).name} (ventana central de {RGB_VENTANA_M:.0f} m)...")
        rgb_res = test_rgb(nombre, lidar_files[k_t], ortofoto, T, W, H, nominales[k_t])
    if rgb_res["resultado"] in ("IGUAL", "DISTINTA"):
        print(f"RGB: {rgb_res['resultado']} | |LAZ - ortofoto| mediana {rgb_res['mediana']:.1f} niveles, p90 {rgb_res['p90']:.1f} "
              f"(umbrales {RGB_TOL_MEDIANA:g} / {RGB_TOL_P90:g}) | {rgb_res['n_puntos']:,} puntos | "
              f"color constante por píxel de la ortofoto en el {100 * rgb_res['color_constante_por_pixel']:.0f} % de los píxeles con >1 punto")
    else:
        print(f"⚠️  RGB: {rgb_res['resultado']}: {rgb_res['motivo']}. Se usará solo la ortofoto como imagen.")
    acumular_rgb = rgb_res["resultado"] == "DISTINTA"
    (out / f"rgb_test_{nombre}.json").write_text(json.dumps(rgb_res, indent=1, ensure_ascii=False), encoding="utf-8")

    # ---------- paso principal: MDS, suelo y (opcional) color ----------
    mds = np.full((hh, ww), -np.inf, dtype=np.float32)
    plano = mds.ravel()
    suma = np.zeros(hg * wg, dtype=np.float64)
    cuenta = np.zeros(hg * wg, dtype=np.int32)
    n12 = 0                                            # puntos de clase 12 dentro de la zona
    if acumular_rgb:
        c_sum = np.zeros((3, hg * wg), dtype=np.float32)
        c_cnt = np.zeros(hg * wg, dtype=np.int32)
    clases = np.zeros(256, dtype=np.int64)
    n_total = n_ruido = n_usados = n_suelo = 0
    for ruta in lidar_files:
        print(f"Leyendo {ruta}")
        with laspy.open(ruta) as f:
            for pts in f.chunk_iterator(CHUNK):
                cl = np.asarray(pts.classification).astype(np.int64)
                clases += np.bincount(cl, minlength=256)[:256]
                bueno = ~np.isin(cl, CLASES_RUIDO)
                n_total += cl.size
                n_ruido += int(cl.size - bueno.sum())
                x, y, z, cl = np.asarray(pts.x)[bueno], np.asarray(pts.y)[bueno], np.asarray(pts.z)[bueno], cl[bueno]
                col = np.floor((x - wT.c) / px).astype(np.int64)
                fil = np.floor((wT.f - y) / py).astype(np.int64)
                dentro = (fil >= 0) & (fil < hh) & (col >= 0) & (col < ww)
                n_usados += int(dentro.sum())
                np.maximum.at(plano, fil[dentro] * ww + col[dentro], z[dentro].astype(np.float32))

                colg, filg = col // kb, fil // kb          # celda del MDT base (el píxel fino ya está alineado a la rejilla)
                idx = filg * wg + colg
                s = dentro & (cl == CLASE_SUELO)
                np.add.at(suma, idx[s], z[s])
                np.add.at(cuenta, idx[s], 1)
                n_suelo += int(s.sum())
                if USAR_CLASE_SOLAPE_COMO_SUELO:
                    n12 += int((dentro & (cl == CLASE_SOLAPE)).sum())
                if acumular_rgb:
                    s = dentro
                    col8 = color_8bit(np.stack([np.asarray(pts.red)[bueno][s], np.asarray(pts.green)[bueno][s], np.asarray(pts.blue)[bueno][s]], 1))
                    for ch in range(3):
                        np.add.at(c_sum[ch], idx[s], col8[:, ch].astype(np.float32))
                    np.add.at(c_cnt, idx[s], 1)

    print("Clases en la nube (código: puntos):")
    for c in np.nonzero(clases)[0]:
        print(f"  {c:>3}: {clases[c]:>12,}" + ("   <- descartada (ruido)" if c in CLASES_RUIDO else "")
              + ("   <- suelo (MDT)" if c == CLASE_SUELO else "") + ("   <- solape entre pasadas" if c == CLASE_SOLAPE else ""))
    cob_base = mascara_cobertura(huellas, wT.c, wT.f, base, hg, wg)
    area_cub_px = cob_base.sum() * (base / px) ** 2        # píxeles de 0,25 m cubiertos por teselas
    area_cub_px = min(area_cub_px, ww * hh)
    print(f"Puntos: {n_total:,} | ruido descartado: {n_ruido:,} ({100 * n_ruido / max(n_total, 1):.3f} %) | dentro de la zona: {n_usados:,}")
    print(f"Densidad: {n_usados / area_cub_px:.2f} puntos/píxel ({n_usados / (area_cub_px * px * py):.1f} puntos/m²)")
    res = {"estado": "OK", "rgb": rgb_res["resultado"]}
    if not suma.any() and not n12:
        print(f"⚠️  No hay puntos de clase {CLASE_SUELO}: no se genera el MDT ni el nDSM (¿nube sin clasificar? mira la tabla de clases).")
        return {"estado": "SIN SUELO"}

    # ---------- MDT base, clase 12 y MDT final ----------
    S, C = suma.reshape(hg, wg), cuenta.reshape(hg, wg)
    medido0 = C > 0
    mdt_b = interpolar_mdt(S, C, cob_base, base)
    n12_ok = 0
    if USAR_CLASE_SOLAPE_COMO_SUELO and n12:
        G = np.where(mdt_b == NODATA, np.nan, mdt_b).astype(np.float32)
        S2, C2 = S.copy(), C.copy()
        for ruta in lidar_files:
            print(f"Clase 12, segunda lectura: {Path(ruta).name}", flush=True)
            with laspy.open(ruta) as f:
                for pts in f.chunk_iterator(CHUNK):
                    s12 = np.asarray(pts.classification) == CLASE_SOLAPE
                    if not s12.any():
                        continue
                    x, y, z = np.asarray(pts.x)[s12], np.asarray(pts.y)[s12], np.asarray(pts.z)[s12]
                    col = np.floor((x - wT.c) / px).astype(np.int64)
                    fil = np.floor((wT.f - y) / py).astype(np.int64)
                    dentro = (fil >= 0) & (fil < hh) & (col >= 0) & (col < ww)
                    blq = np.stack([x[dentro] - wT.c, wT.f - y[dentro], z[dentro]], 1).astype(np.float32)
                    zr = muestrear_bilineal(G, blq[:, 0], blq[:, 1], base)
                    ok = np.isfinite(zr) & (np.abs(blq[:, 2] - zr) <= TOL_SOLAPE_M)
                    if ok.any():
                        cc = np.clip((blq[ok, 0] // base).astype(np.int64), 0, wg - 1)
                        rr = np.clip((blq[ok, 1] // base).astype(np.int64), 0, hg - 1)
                        np.add.at(S2, (rr, cc), blq[ok, 2].astype(np.float64))
                        np.add.at(C2, (rr, cc), 1)
                        n12_ok += int(ok.sum())
        medido1 = C2 > 0
        mdt_nuevo = interpolar_mdt(S2, C2, cob_base, base)
        en_ambos = medido0 & medido1 & cob_base
        dif = np.abs(mdt_nuevo[en_ambos] - mdt_b[en_ambos]) if en_ambos.any() else np.array([0.0])
        print(f"Clase 12 como suelo (a <= {TOL_SOLAPE_M * 100:.0f} cm del terreno): {n12_ok:,} de {n12:,} puntos aceptados ({100 * n12_ok / max(n12, 1):.1f} %) | "
              f"celdas de {base:g} m medidas: {100 * medido0[cob_base].mean():.1f} % -> {100 * medido1[cob_base].mean():.1f} % | "
              f"cambio del MDT en celdas ya medidas: mediana {np.median(dif) * 100:.1f} cm, p95 {np.percentile(dif, 95) * 100:.1f} cm")
        S, C, mdt_b = S2, C2, mdt_nuevo
        del S2, C2
    elif USAR_CLASE_SOLAPE_COMO_SUELO:
        print("Clase 12: no hay puntos de solape en la zona.")
    sumas = {base: (S, C, mdt_b)}
    for r in RES_MDT_LISTA[1:]:
        k = int(round(r / base))
        Sr, Cr = agregar(S, k, np.float64), agregar(C, k, np.int64).astype(np.int32)
        cr = mascara_cobertura(huellas, wT.c, wT.f, r, Sr.shape[0], Sr.shape[1])
        sumas[r] = (Sr, Cr, interpolar_mdt(Sr, Cr, cr, r))
    del suma, cuenta

    mdt_stats = {}
    for r, (Sr, Cr, M) in sumas.items():
        cr = mascara_cobertura(huellas, wT.c, wT.f, r, M.shape[0], M.shape[1]) if r != base else cob_base
        med, sin = (Cr > 0) & cr, (M == NODATA) & cr
        n = max(int(cr.sum()), 1)
        p_med, p_sin = 100 * med.sum() / n, 100 * sin.sum() / n
        print(f"MDT {r:g} m: celdas medidas {p_med:.1f} % | interpoladas {100 - p_med - p_sin:.1f} % | sin dato {p_sin:.1f} %")
        Mn = np.where(M == NODATA, np.nan, M)
        if np.isfinite(Mn).any():
            p50, p95 = estadisticas_pendiente(Mn, r)
            print(f"MDT {r:g} m: z {np.nanmin(Mn):.1f}-{np.nanmax(Mn):.1f} m | pendiente mediana {p50:.1f}° | p95 {p95:.1f}°")
        mdt_stats[r] = {"medido_%": float(p_med), "sin_dato_%": float(p_sin)}
    print(f"Suelo: {n_suelo:,} puntos ({100 * n_suelo / max(n_usados, 1):.1f} % de los de la zona)")
    res["mdt"] = mdt_stats

    # ---------- escritura del MDT y del ráster de color ----------
    for r, (Sr, Cr, M) in sumas.items():
        salida = out / f"mdt_{r:g}m_{nombre}.tif"
        with rasterio.open(salida, "w", driver="GTiff", height=M.shape[0], width=M.shape[1], count=2, dtype="float32", crs=crs,
                           transform=Affine(r, 0, wT.c, 0, -r, wT.f), nodata=NODATA, compress="lzw", BIGTIFF="YES") as dst:
            dst.write(M, 1)
            dst.write(Cr.astype(np.float32), 2)
            dst.set_band_description(1, "mdt_m")
            dst.set_band_description(2, "puntos_suelo_en_celda (0 = interpolada)")
        print(f"Guardado: {salida}")
    if acumular_rgb:
        cnt = c_cnt.reshape(hg, wg)
        img = np.zeros((3, hg, wg), dtype=np.uint8)
        for ch in range(3):
            plano_c = np.where(cnt > 0, c_sum[ch].reshape(hg, wg) / np.maximum(cnt, 1), 0).astype(np.float32)
            plano_c = fillnodata(plano_c, mask=(cnt > 0).astype(np.uint8), max_search_distance=RGB_BUSQUEDA_CELDAS, smoothing_iterations=0)
            img[ch] = np.clip(np.round(plano_c), 0, 255).astype(np.uint8)
        img[:, ~cob_base] = 0
        salida = out / f"rgb_laz_{base:g}m_{nombre}.tif"
        with rasterio.open(salida, "w", driver="GTiff", height=hg, width=wg, count=3, dtype="uint8", crs=crs,
                           transform=Affine(base, 0, wT.c, 0, -base, wT.f), compress="deflate", BIGTIFF="YES") as dst:
            dst.write(img)
        print(f"Guardado (color del LAZ, segunda imagen): {salida} | celdas con algún punto: {100 * (cnt > 0)[cob_base].mean():.1f} %")
        del c_sum, c_cnt, img

    # ---------- nDSM por franjas ----------
    G = np.where(mdt_b == NODATA, np.nan, mdt_b).astype(np.float32)
    med_g = C > 0
    cob_mds = float(np.isfinite(mds).sum() / max(area_cub_px, 1))
    print(f"MDS: píxeles con dato {100 * cob_mds:.1f} %")
    res["cobertura_mds"] = cob_mds
    salida_nd = out / f"ndsm_{px:g}m_{nombre}.tif"
    muestra, n_val, n_inc, n_neg, n_med = [], 0, 0, 0, 0
    with rasterio.open(salida_nd, "w", driver="GTiff", height=hh, width=ww, count=3, dtype="float32", crs=crs, transform=wT, nodata=NODATA,
                       compress="deflate", predictor=3, tiled=True, blockxsize=256, blockysize=256, BIGTIFF="YES") as dst:
        for j0 in range(0, hh, 1024):
            j1 = min(hh, j0 + 1024)
            nd, med = ndsm_filas(mds, G, med_g, j0, j1, kb)
            ok = np.isfinite(nd)
            inc = ok & (nd < NDSM_INCONSISTENTE_M)
            n_val += int(ok.sum()); n_inc += int(inc.sum()); n_neg += int((ok & (nd < -0.3)).sum()); n_med += int((ok & (med > 0.5)).sum())
            muestra.append(nd[ok][::50])
            win = Window(0, j0, ww, j1 - j0)
            dst.write(np.where(ok, nd, NODATA).astype(np.float32), 1, window=win)
            dst.write(np.where(ok, med, 0.0).astype(np.float32), 2, window=win)
            dst.write(inc.astype(np.float32), 3, window=win)
        dst.set_band_description(1, "ndsm_m")
        dst.set_band_description(2, "suelo_medido (1 = la celda del MDT tiene puntos de suelo)")
        dst.set_band_description(3, f"inconsistente (nDSM < {NDSM_INCONSISTENTE_M:g} m)")
    m = np.concatenate(muestra) if muestra else np.array([np.nan])
    if n_val:
        p = np.percentile(m, [50, 95, 99])
        print(f"nDSM: {n_val:,} píxeles con dato | mediana {p[0]:.2f} m, p95 {p[1]:.1f} m, p99 {p[2]:.1f} m, máx. {m.max():.1f} m (muestra) | "
              f"> 2 m: {100 * (m > 2).mean():.1f} % | < -0,3 m: {100 * n_neg / n_val:.2f} % | inconsistente (< {NDSM_INCONSISTENTE_M:g} m): {100 * n_inc / n_val:.2f} % | "
              f"con suelo medido: {100 * n_med / n_val:.0f} %")
    else:
        print("⚠️  nDSM: ningún píxel con dato.")
    print(f"Guardado: {salida_nd}")
    res.update(ndsm_inconsistente_pct=100 * n_inc / max(n_val, 1))

    if GUARDAR_MDS:
        mds_w = np.where(np.isfinite(mds), mds, NODATA).astype(np.float32)
        s2 = out / f"mds_{px:g}m_{nombre}.tif"
        with rasterio.open(s2, "w", driver="GTiff", height=hh, width=ww, count=1, dtype="float32", crs=crs, transform=wT, nodata=NODATA,
                           compress="deflate", predictor=3, tiled=True, blockxsize=256, blockysize=256, BIGTIFF="YES") as dst:
            dst.write(mds_w, 1)
        print(f"Guardado: {s2}")

    # ---------- figura de comprobación (no bloqueante) ----------
    try:
        guardar_comprobacion(ortofoto, mds, G, med_g, hh, ww, col0, row0, px, kb, base, out / f"{nombre}_comprobacion.png", nombre)
    except Exception as e:
        print(f"⚠️  No se pudo dibujar la figura de comprobación ({type(e).__name__}: {e}); las etiquetas están guardadas igualmente.")

    # ---------- bloque.json para m2 ----------
    (out / f"bloque_{nombre}.json").write_text(json.dumps({
        "zona": nombre, "crs": str(crs), "pixel_m": px, "origen": [wT.c, wT.f], "ancho_px": ww, "alto_px": hh,
        "limites": [wT.c, wT.f - hh * py, wT.c + ww * px, wT.f],
        "teselas": [{"fichero": Path(p).name, "rect": list(r), "rect_cobertura": list(h)} for p, r, h in zip(lidar_files, nominales, huellas)],
        "rgb": rgb_res, "res_mdt": list(RES_MDT_LISTA), "nodata": NODATA}, indent=1, ensure_ascii=False), encoding="utf-8")
    return res


def guardar_comprobacion(ortofoto, mds, G, med_g, hh, ww, col0, row0, px, kb, base, ruta_png, titulo):
    n = min(int(LADO_COMPROBACION_M / px), hh, ww) // (2 * kb) * (2 * kb)
    if n < 2 * kb:
        return
    r0, c0 = ((hh - n) // 2) // kb * kb, ((ww - n) // 2) // kb * kb
    lado = n * px
    nd, _ = ndsm_filas(mds, G, med_g, r0, r0 + n, kb)
    nd = nd[:, c0:c0 + n]
    rg0, cg0, ng = r0 // kb, c0 // kb, n // kb
    mdt_c = G[rg0:rg0 + ng, cg0:cg0 + ng]
    pend = pendiente_grados(mdt_c, base)
    try:
        with rasterio.open(ortofoto) as src:
            rgb = np.moveaxis(src.read([1, 2, 3], window=Window(col0 + c0, row0 + r0, n, n)), 0, -1)
    except Exception:
        rgb = np.full((n, n, 3), 128, dtype=np.uint8)
        print("⚠️  No se pudo leer la ortofoto para la figura (¿fichero truncado?): el panel de la ortofoto va en gris.")
    cmap = plt.get_cmap("viridis").copy(); cmap.set_bad("magenta")
    ext = (0, lado, lado, 0)
    fig, ax = plt.subplots(1, 4, figsize=(24, 6.6))
    ax[0].imshow(rgb, extent=ext); ax[0].set_title(f"Ortofoto ({lado:.0f} m de lado)")
    vmax = max(float(np.nanpercentile(nd, 99)), 1.0) if np.isfinite(nd).any() else 1.0
    im1 = ax[1].imshow(np.ma.masked_invalid(nd), cmap=cmap, vmin=0, vmax=vmax, extent=ext, interpolation="nearest")
    ax[1].set_title(f"nDSM (m) | con dato: {100 * np.isfinite(nd).mean():.1f} % (magenta = sin punto)")
    v = mdt_c[np.isfinite(mdt_c)]
    im2 = ax[2].imshow(np.ma.masked_invalid(mdt_c), cmap="terrain", vmin=np.percentile(v, 2) if v.size else 0, vmax=np.percentile(v, 98) if v.size else 1,
                       extent=ext, interpolation="nearest")
    ax[2].set_title(f"MDT {base:g} m (cota, m)")
    im3 = ax[3].imshow(np.ma.masked_invalid(pend), cmap="magma", vmin=0, vmax=45, extent=ext, interpolation="nearest")
    ax[3].set_title(f"Pendiente del MDT | mediana {np.nanmedian(pend):.1f}°" if np.isfinite(pend).any() else "Pendiente del MDT")
    for a in ax:
        a.axis("off")
    for im, a, lab in ((im1, ax[1], "m"), (im2, ax[2], "m"), (im3, ax[3], "grados")):
        fig.colorbar(im, ax=a, shrink=0.7, label=lab)
    fig.suptitle(titulo)
    fig.savefig(ruta_png, dpi=100, bbox_inches="tight")
    plt.close(fig)


def procesar_casos(casos):
    faltan = []
    for n, c in casos.items():
        if not Path(c["ortofoto"]).exists():
            faltan.append(f"  - {n}: {c['ortofoto']}")
        for e in c["lidar"]:
            if not any(ch in str(e) for ch in "*?[") and not Path(e).exists():
                faltan.append(f"  - {n}: {e}")
    if faltan:
        print("⚠️  No existen estos ficheros o carpetas (revisa mayúsculas, tildes y rutas) y no se ha procesado nada:")
        print("\n".join(faltan))
        sys.exit(1)

    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    resumen = []
    for nombre, c in casos.items():
        print("\n" + "=" * 60 + f"\n{nombre}\n" + "=" * 60, flush=True)
        try:
            r = generar(nombre, c["lidar"], c["ortofoto"])
        except Exception as e:
            print(f"  ❌ ERROR: {type(e).__name__}: {e}")
            r = {"estado": f"ERROR ({type(e).__name__})"}
        resumen.append((nombre, r))

    print("\n" + "=" * 60 + "\nRESUMEN\n" + "=" * 60)
    for nombre, r in resumen:
        extra = ""
        if "cobertura_mds" in r:
            extra += f" | nDSM/MDS con dato: {100 * r['cobertura_mds']:.1f} %"
        for rr, s in r.get("mdt", {}).items():
            extra += f" | MDT {rr:g} m medido: {s['medido_%']:.1f} %"
        if "rgb" in r:
            extra += f" | RGB LAZ: {r['rgb']}"
        print(f"{r['estado']:<14} {nombre}{extra}")


if __name__ == "__main__":
    procesar_casos(casos)

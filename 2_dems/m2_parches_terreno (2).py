"""
m2: genera los parches de entrenamiento a partir de lo que dejó m1 (nDSM, MDS, MDT 0,5 y 1 m, bloque, test de RGB) y de las ortofotos.
UN solo conjunto de parches (un "pool") con CUATRO etiquetas sobre cada parche:
    ndsm   altura sobre el suelo (MDSn), ABSOLUTA (sin restar nada), a 0,25 m con huecos enmascarados y promediada si el GSD es mayor
    mds    superficie (terreno + objetos), cota RELATIVA a la media del parche; mismos píxeles con dato que el nDSM. Es lo más parecido
           a lo que predice una red de profundidad ("MDS con origen en la cámara" salvo una constante que la foto no da, y el signo)
    mdt05  terreno desnudo, cota RELATIVA a la media del parche, con el MDT de 0,5 m
    mdt1   lo mismo con el MDT de 1 m
(son experimentos: m3 entrena una red por etiqueta, GEOMETRICO = "ndsm" | "mds" | "mdt05" | "mdt1").

Cambios respecto a la versión anterior:
  - Etiqueta 'mds' (necesita mds_0.25m_<caso>.tif: m1 con GUARDAR_MDS = True).
  - Una ortofoto de ZONAS que no esté en disco se OMITE con un aviso (OMITIR_ORTOFOTOS_AUSENTES), en vez de detenerlo todo. Así se puede
    trabajar solo con las de 0,25 m.
  - SIOSE: si existe SIOSE_RECORTADO_DIR/<zona>_<siose_anio>.gpkg (lo genera m0_recortar_siose.py) se usa ese en vez del GeoPackage
    provincial. Con SIOSE_OBLIGATORIO = False, una ortofoto sin SIOSE se procesa SIN filtro de edificación/agua, SIN tope por cobertura
    dominante y con el mapa `cobertura` a 255 (m3 y el benchmark no podrán dar métricas por cobertura en esos parches).

GSD de los parches: continuo, estratificado en log2 entre GSD_MIN y GSD_MAX (0,25-2 m) con muchos valores intermedios (0,3, 0,41, 0,67...),
más un 10 % exactamente a la resolución nativa de la ortofoto. N_POR_ORTOFOTO = 600 por zona y ortofoto (60 nativos + el resto repartido en
log2: con 0,25 nativo son 180 por octava). La imagen se remuestrea a PATCH_PX x PATCH_PX (518) desde la ortofoto; la etiqueta, desde su
propia resolución (nDSM 0,25 m; MDT 0,5 / 1 m): promedio ponderado por la parte con dato al reducir, bilineal al ampliar.
  - Ortofotos antiguas de 0,5 m: SOLO etiqueta MDT (el nDSM y el MDS salen del LiDAR actual y la ortofoto antigua no coincide en el tiempo).
  - Si m1 encontró que el color del LAZ es DISTINTO del de la ortofoto, además se generan N_POR_ORTOFOTO * 25 % parches más usando el color
    del LAZ (ráster de 0,5 m) como imagen (solo GSD 0,5-2 m), con las mismas etiquetas. Si es igual, no se usa.

SIOSE (obligatorio salvo SIOSE_OBLIGATORIO = False): antes de generar nada se COMPRUEBA la estructura del GeoPackage de cada ortofoto (siose_modulo.py); si no es la
asumida, el programa se detiene. Con SIOSE se hace:
  - filtro de parches: más de MAX_FRAC_EDIFICACION de edificación/infraestructura (no urbano), más de MAX_FRAC_AGUA de agua, o menos de
    MIN_SIOSE_CUBIERTA del parche dentro de polígonos SIOSE -> se descarta (URBANO = True quita el filtro de edificación);
  - estratificación: ninguna cobertura dominante pasa de MAX_PROP_CLASE_DOMINANTE de los parches de una zona y ortofoto;
  - cada parche guarda en meta/ un mapa `cobertura` (clase dominante del polígono bajo cada píxel) para las métricas por cobertura de m3.
Qué cambiar si SIOSE no pasa:
  * la comprobación de estructura se detiene con un mensaje que dice el caso (A-F). Cada caso y su remedio están en el docstring de
    siose_modulo.py (nombres de tablas/columnas, jerarquía de coberturas, códigos sin mapear en SIOSE_TO_TARGET, rutas por zona en ZONAS).
    `python3 m2_parches_terreno.py --comprobar` ejecuta SOLO las comprobaciones (ficheros y SIOSE) sin generar nada.
  * si la estructura pasa pero el filtro descarta demasiados parches (m2 imprime los motivos de rechazo por ortofoto): sube MAX_FRAC_EDIFICACION /
    MAX_FRAC_AGUA, baja MIN_SIOSE_CUBIERTA o sube MAX_PROP_CLASE_DOMINANTE (aquí arriba). Si una zona queda con menos parches de los pedidos, m2 lo avisa.

PARTICIÓN (bloques.csv): bloques de BLOQUE_M (250 m) por zona. En cada zona, una ESQUINA de 2 x 2 teselas (2 x 2 km) es el TEST, rodeada por una banda
de exclusión de BUFFER_M (500 m); el resto se reparte en train y val por bloques (val = FRAC_VAL al azar). Ese reparto solo lo usa el modo
"bloques" de m3; los modos "zonas" y "gsd" no lo necesitan. Se calcula una vez por zona y se respeta al relanzar; si el bloque de m1 cambió
(p. ej. añadiste más LAZ) da ERROR en vez de usar números de bloque desalineados.

Cada parche: imagen .jpg, etiquetas .npz (altura float32 con NaN sin etiqueta, fiabilidad uint8, densidad uint8) y meta .npz (bloque uint16,
cobertura uint8). manifest.csv con una fila por parche y una columna por estadística útil (composición SIOSE, fracción en cada fase...).

Uso:
    python3 m2_parches_terreno.py                    # todas las zonas
    python3 m2_parches_terreno.py 9_donana           # solo esas (fusiona con el manifest existente, con copia de seguridad)
    python3 m2_parches_terreno.py --comprobar        # solo ficheros + estructura de SIOSE
    PERFIL=perfil_90gb.json python3 m2_parches_terreno.py    # con un perfil de parámetros (ver perfil.py)
Requisitos: numpy, pandas, rasterio, Pillow, geopandas, shapely (con pyogrio o fiona).
"""

import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from rasterio import Affine
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.warp import reproject
from rasterio.windows import Window, from_bounds

import siose_modulo as siose

# =====================================================
# CONFIGURACIÓN
# =====================================================

OUTPUT_DIR = Path("dataset_terrenov4")
M1_DIR = Path("mds_y_mdt")                 # donde m1 dejó ndsm_*, mdt_*, bloque_*.json, rgb_test_*.json
RES_MDT_LISTA = (0.5, 1.0)                 # tienen que ser las que generó m1
PATCH_PX = 518                             # 37 x 14 (múltiplo del parche de 14 px de Depth Anything)
GSD_MIN, GSD_MAX = 0.25, 2.0
N_POR_ORTOFOTO = 600
FRAC_NATIVO = 0.10                         # parte de N a exactamente el GSD nativo
FRAC_EXTRA_RGB_LAZ = 0.25                  # parches extra con el color del LAZ si es distinto de la ortofoto
GSD_RGB_LAZ_MIN = 0.5                      # el ráster de color del LAZ es de 0,5 m: no se usa por debajo
MAX_INTENTOS_POR_PARCHE = 60
MIN_COBERTURA_MDT = 0.5                    # fracción mínima de píxeles del parche con MDT (las etiquetas de cada MDT)
MIN_PESO_ETIQUETA = 0.5                    # un píxel de la etiqueta MDT cuenta si al menos esta fracción de su área tiene dato
MIN_PESO_NDSM = 0.05                       # un píxel de la etiqueta nDSM cuenta si al menos esta fracción de sus subpíxeles tiene dato
MIN_COBERTURA_NDSM_GUARDAR = 0.02          # se guarda la etiqueta nDSM si al menos esta fracción del parche tiene dato
MIN_IMAGEN_VALIDA = 0.9                    # fracción mínima de píxeles de imagen que no sean nodata (0 en las 3 bandas)
JPEG_QUALITY = 90
COMPRIMIR_ETIQUETAS = False                # True: etiquetas .npz comprimidas (menos disco, algo más lento de leer al entrenar). m3 y el
                                           # benchmark leen las dos formas sin cambiar nada
OMITIR_ORTOFOTOS_AUSENTES = True           # True: una ortofoto de ZONAS que no está en disco se omite con aviso; False: error (como antes)

# SIOSE
SIOSE_OBLIGATORIO = True                   # False: una ortofoto sin SIOSE se procesa sin filtros ni estratificación (ver docstring)
SIOSE_RECORTADO_DIR = Path(rf"/home/jovyan/A10_benchmark_depth/PNOAs")   # recortes de m0_recortar_siose.py: <zona>_<siose_anio>.gpkg (tienen preferencia)
URBANO = False                             # True = no filtrar edificación (zonas urbanas como extra)
MAX_FRAC_EDIFICACION = 0.05
MAX_FRAC_AGUA = 0.30
MIN_SIOSE_CUBIERTA = 0.80
MAX_PROP_CLASE_DOMINANTE = 0.45
SUPERMUESTREO_SIOSE = 2

# partición
BLOQUE_M = 250.0
FRAC_VAL = 0.15
MIN_VALIDO_BLOQUE = 0.25                   # bloque con menos fracción de MDT queda "ignorar"
LADO_TEST_M = 2000.0
BUFFER_M = 500.0
ESQUINA_TEST = {}                          # p. ej. {"1_maranosa": "NE"}; por defecto "auto" = la esquina con más MDT válido (NO, NE, SO, SE)
SEED = 42
SPLIT_COD = {"train": 0, "val": 1, "test": 2, "ignorar": 3, "buffer": 4}
SIN_BLOQUE = 65535

# Zonas: caso = nombre del caso en m1; cada ortofoto lleva su SIOSE (emparejamiento según tu tabla zona/año).
ZONAS = {
    # "1_maranosa": {"caso": "1. La Marañosa (Madrid)", "ortofotos": [
    #     {"anio": 2020, "tif": "1. La Marañosa (Madrid)/PNOA_ANUAL_2020_OF_ETRS89_HU30_h25_0582-2.tif", "gsd_nativo": 0.25,
    #      "siose": "1. La Marañosa (Madrid)/SAR2020_28_MADRID_GPKG.zip", "siose_anio": 2020}]},
    # "2_valsain": {"caso": "2. Valsaín (Segovia)", "ortofotos": [
    #     {"anio": 2020, "tif": "2. Valsaín (Segovia)/PNOA_ANUAL_2020_OF_ETRS89_HU30_h25_0483-4.tif", "gsd_nativo": 0.25,
    #      "siose": "2. Valsaín (Segovia)/SAR2020_40_SEGOVIA_GPKG.zip", "siose_anio": 2020}]},
    # "3_selva_irati": {"caso": "3. Selva de Irati (Navarra)", "ortofotos": [
    #     {"anio": 2020, "tif": "3. Selva de Irati (Navarra)/PNOA_ANUAL_2020_OF_ETRS89_HU30_h25_0117-1.tif", "gsd_nativo": 0.25,
    #      "siose": "3. Selva de Irati (Navarra)/SAR2020_31_NAVARRA_GPKG.zip", "siose_anio": 2020},
    #     {"anio": 2014, "tif": "3. Selva de Irati (Navarra)/PNOA_ANUAL_2014_OF_ETRS89_HU30_h25_0117-1.tif", "gsd_nativo": 0.5,
    #      "siose": "3. Selva de Irati (Navarra)/SAR2017_31_Navarra_GPKG.zip", "siose_anio": 2017}]},
    # "4_monfrague": {"caso": "4. Monfragüe (Cáceres) Dehesa", "ortofotos": [
    #     {"anio": 2019, "tif": "4. Monfragüe (Cáceres)/PNOA_ANUAL_2019_OF_ETRS89_HU30_h25_0623-4.tif", "gsd_nativo": 0.25,
    #      "siose": "4. Monfragüe (Cáceres)/SAR2020_10_CACERES_GPKG.zip", "siose_anio": 2020},
    #     {"anio": 2012, "tif": "4. Monfragüe (Cáceres)/PNOA_ANUAL_2012_OF_ETRS89_HU30_h25_0623-4.tif", "gsd_nativo": 0.5,
    #      "siose": "4. Monfragüe (Cáceres)/SAR2017_10_Caceres_GPKG.zip", "siose_anio": 2017}]},
    # "5_sierra_cazorla": {"caso": "5. Sierra de Cazorla (Jaén)", "ortofotos": [
    #     {"anio": 2019, "tif": "5. Sierra de Cazorla (Jaén)/PNOA_ANUAL_2019_OF_ETRS89_HU30_h25_0928-2.tif", "gsd_nativo": 0.25,
    #      "siose": "5. Sierra de Cazorla (Jaén)/SAR2017_23_Jaen_GPKG.zip", "siose_anio": 2017},
    #     {"anio": 2016, "tif": "5. Sierra de Cazorla (Jaén)/PNOA_ANUAL_2016_OF_ETRS89_HU30_h25_0928-2.tif", "gsd_nativo": 0.5,
    #      "siose": "5. Sierra de Cazorla (Jaén)/SAR2017_23_Jaen_GPKG.zip", "siose_anio": 2017}]},
    # "6_monegros": {"caso": "6. Los Monegros (Zaragoza)", "ortofotos": [
    #     {"anio": 2021, "tif": "6. Los Monegros (Zaragoza)/PNOA_ANUAL_2021_OF_ETRS89_HU30_h25_0386-3.tif", "gsd_nativo": 0.25,
    #      "siose": "6. Los Monegros (Zaragoza)/SAR2020_22_HUESCA_GPKG.zip", "siose_anio": 2020},
    #     {"anio": 2015, "tif": "6. Los Monegros (Zaragoza)/PNOA_ANUAL_2015_OF_ETRS89_HU30_h25_0386-3.tif", "gsd_nativo": 0.5,
    #      "siose": "6. Los Monegros (Zaragoza)/SAR2017_22_HUESCA_GPKG.zip", "siose_anio": 2017}]},
    # "7_desierto_tabernas": {"caso": "7. Desierto de Tabernas (Almería)", "ortofotos": [
    #     {"anio": 2019, "tif": "7. Desierto de Tabernas (Almería)/PNOA_ANUAL_2019_OF_ETRS89_HU30_h25_1030-1.tif", "gsd_nativo": 0.25,
    #      "siose": "7. Desierto de Tabernas (Almería)/SAR2017_04_Almeria_GPKG.zip", "siose_anio": 2017},
    #     {"anio": 2016, "tif": "7. Desierto de Tabernas (Almería)/PNOA_ANUAL_2016_OF_ETRS89_HU30_h25_1030-1.tif", "gsd_nativo": 0.5,
    #      "siose": "7. Desierto de Tabernas (Almería)/SAR2017_04_Almeria_GPKG.zip", "siose_anio": 2017}]},
    # "8_tablas_daimiel": {"caso": "8. Tablas de Daimiel (Ciudad Real)", "ortofotos": [
    #     {"anio": 2021, "tif": "8. Tablas de Daimiel (Ciudad Real)/PNOA_ANUAL_2021_OF_ETRS89_HU30_h25_0760-2.tif", "gsd_nativo": 0.25,
    #      "siose": "8. Tablas de Daimiel (Ciudad Real)/SAR2020_13_CREAL_GPKG.zip", "siose_anio": 2020},
    #     {"anio": 2015, "tif": "8. Tablas de Daimiel (Ciudad Real)/PNOA_ANUAL_2015_OF_ETRS89_HU30_h25_0760-2.tif", "gsd_nativo": 0.5,
    #      "siose": "8. Tablas de Daimiel (Ciudad Real)/SAR2017_13_CREAL_GPKG.zip", "siose_anio": 2017}]},
    # "9_donana": {"caso": "9. Doñana (Huelva)", "ortofotos": [
    #     {"anio": 2016, "tif": "9. Donana (Huelva)/PNOA_ANUAL_2016_OF_ETRS89_HU29_h25_1033-1.tif", "gsd_nativo": 0.25,
    #      "siose": "9. Donana (Huelva)/SAR2017_21_Huelva_GPKG.zip", "siose_anio": 2017},
    #     {"anio": 2013, "tif": "9. Donana (Huelva)/PNOA_ANUAL_2013_OF_ETRS89_HU29_h25_1033-1.tif", "gsd_nativo": 0.5,
    #      "siose": "9. Donana (Huelva)/SAR2017_21_Huelva_GPKG.zip", "siose_anio": 2017}]},
    "A_sierra_nevada": {"caso": "A. Sierra Nevada (Granada)", "ortofotos": [
        {"anio": 2019, "tif": "A. Sierra Nevada (Granada)/PNOA_ANUAL_2019_OF_ETRS89_HU30_h25_1027-1.tif", "gsd_nativo": 0.25,
         "siose": "A. Sierra Nevada (Granada)/SAR2017_18_Granada_GPKG.zip", "siose_anio": 2017},
        {"anio": 2016, "tif": "A. Sierra Nevada (Granada)/PNOA_ANUAL_2016_OF_ETRS89_HU30_h25_1027-1.tif", "gsd_nativo": 0.5,
         "siose": "A. Sierra Nevada (Granada)/SAR2017_18_Granada_GPKG.zip", "siose_anio": 2017}]},
}

PNOAS = Path("/home/jovyan/A10_benchmark_depth/PNOAs")
for _z in ZONAS.values():
    for _e in _z["ortofotos"]:
        _e["tif"] = str(PNOAS / _e["tif"])
        _e["siose"] = str(PNOAS / _e["siose"])


import perfil
perfil.aplicar(globals(), "m2_parches_terreno")


def nombre_geom(r):
    return "mdt" + f"{r:g}".replace(".", "")          # 0.5 -> mdt05, 1.0 -> mdt1


def guardar_etiqueta(ruta, **arrays):
    (np.savez_compressed if COMPRIMIR_ETIQUETAS else np.savez)(ruta, **arrays)


# =====================================================
# CARGA DE LO QUE DEJÓ m1
# =====================================================

def ficheros_m1(caso, px=0.25):
    f = {"bloque": M1_DIR / f"bloque_{caso}.json", "rgb": M1_DIR / f"rgb_test_{caso}.json", "ndsm": M1_DIR / f"ndsm_{px:g}m_{caso}.tif",
         "mds": M1_DIR / f"mds_{px:g}m_{caso}.tif"}
    for r in RES_MDT_LISTA:
        f[f"mdt{r:g}"] = M1_DIR / f"mdt_{r:g}m_{caso}.tif"
    return f


def ruta_siose(zona, e):
    """SIOSE de una ortofoto: el recorte de m0 si existe; si no, el 'siose' de ZONAS si está en disco; None si no hay ninguno."""
    rec = SIOSE_RECORTADO_DIR / f"{zona}_{e['siose_anio']}.gpkg"
    if rec.exists():
        return rec
    p = e.get("siose")
    return Path(p) if p and Path(p).exists() else None


def validar_ficheros(zonas):
    """Comprueba lo que hace falta y devuelve las zonas solo con las ortofotos que se pueden procesar."""
    faltan, omitidas, utiles = [], [], {}
    for zona, z in zonas.items():
        for k, ruta in ficheros_m1(z["caso"]).items():
            if k != "rgb" and not ruta.exists():
                extra = " y GUARDAR_MDS = True" if k == "mds" else ""
                faltan.append(f"  - {zona}: falta {ruta} (¿ejecutaste m1 con esa zona, RES_MDT_LISTA = {RES_MDT_LISTA}{extra}?)")
        presentes = []
        for e in z["ortofotos"]:
            if not Path(e["tif"]).exists():
                if OMITIR_ORTOFOTOS_AUSENTES:
                    omitidas.append(f"  - {zona} ({e['anio']}, {e['gsd_nativo']:g} m): {e['tif']}")
                else:
                    faltan.append(f"  - {zona} ({e['anio']}): ortofoto {e['tif']}")
                continue
            if ruta_siose(zona, e) is None and SIOSE_OBLIGATORIO:
                faltan.append(f"  - {zona} ({e['anio']}): SIOSE. No existe ni el recorte {SIOSE_RECORTADO_DIR / (zona + '_' + str(e['siose_anio']) + '.gpkg')} "
                              f"(m0_recortar_siose.py) ni {e.get('siose')}. Sube uno de los dos o pon SIOSE_OBLIGATORIO = False.")
            presentes.append(e)
        if not presentes and not any(zona in f for f in faltan):
            faltan.append(f"  - {zona}: no está en disco ninguna de sus ortofotos")
        utiles[zona] = {**z, "ortofotos": presentes}
    if omitidas:
        print(f"⚠️  {len(omitidas)} ortofoto(s) de ZONAS no están en disco y se OMITEN (no se generan sus parches):")
        print("\n".join(omitidas))
    if faltan:
        print("⚠️  Faltan ficheros (revisa mayúsculas, tildes y rutas) y no se ha procesado nada:")
        print("\n".join(faltan))
        sys.exit(1)
    return utiles


def cargar_zona(zona, z):
    f = ficheros_m1(z["caso"])
    blq = json.loads(f["bloque"].read_text(encoding="utf-8"))
    if sorted(blq["res_mdt"]) != sorted(RES_MDT_LISTA):
        raise ValueError(f"m1 generó MDT a {blq['res_mdt']} m y RES_MDT_LISTA de m2 es {list(RES_MDT_LISTA)}")
    nodata = float(blq["nodata"])
    crs = CRS.from_string(blq["crs"])
    mdts = {}
    for r in RES_MDT_LISTA:
        with rasterio.open(f[f"mdt{r:g}"]) as s:
            alt, cnt, T = s.read(1), s.read(2), s.transform
        v = alt != nodata
        mdts[r] = {"alt": np.where(v, alt, np.nan).astype(np.float32), "med": np.where(v, cnt > 0, 0).astype(np.float32), "T": T, "res": r}
    rgb = json.loads(f["rgb"].read_text(encoding="utf-8")) if f["rgb"].exists() else {"resultado": "NO_CONCLUYENTE"}
    ruta_rgb = M1_DIR / f"rgb_laz_{RES_MDT_LISTA[0]:g}m_{z['caso']}.tif"
    return {"blq": blq, "crs": crs, "nodata": nodata, "mdts": mdts, "ndsm": f["ndsm"], "mds": f["mds"], "rgb": rgb["resultado"],
            "ruta_rgb_laz": ruta_rgb if (rgb["resultado"] == "DISTINTA" and ruta_rgb.exists()) else None,
            "lim": tuple(blq["limites"]), "px": float(blq["pixel_m"])}


# =====================================================
# PARTICIÓN: BLOQUES, TEST Y BUFFER
# =====================================================

def elegir_esquina(zona, lim, valido_fn):
    minx, miny, maxx, maxy = lim
    L = LADO_TEST_M
    esquinas = {"NO": (minx, maxy - L, minx + L, maxy), "NE": (maxx - L, maxy - L, maxx, maxy),
                "SO": (minx, miny, minx + L, miny + L), "SE": (maxx - L, miny, maxx, miny + L)}
    pedida = ESQUINA_TEST.get(zona, "auto")
    if pedida != "auto":
        if pedida not in esquinas:
            raise ValueError(f"ESQUINA_TEST[{zona!r}] = {pedida!r}: usa NO, NE, SO, SE o 'auto'")
        return pedida, esquinas[pedida]
    mejor = max(esquinas, key=lambda k: (valido_fn(esquinas[k]), -list(esquinas).index(k)))
    return mejor, esquinas[mejor]


def crear_bloques(zona, d):
    lim = d["lim"]
    ox, oy = lim[0], lim[3]
    ncol, nrow = int(math.ceil((lim[2] - lim[0]) / BLOQUE_M)), int(math.ceil((lim[3] - lim[1]) / BLOQUE_M))
    if nrow * ncol >= SIN_BLOQUE:
        raise ValueError(f"{zona}: {nrow * ncol} bloques: sube BLOQUE_M")
    m = d["mdts"][RES_MDT_LISTA[0]]
    T, res = m["T"], m["res"]
    ok = np.isfinite(m["alt"])

    def frac_valida(rect):
        c0, c1 = max(0, int((rect[0] - T.c) / res)), min(ok.shape[1], int(math.ceil((rect[2] - T.c) / res)))
        r0, r1 = max(0, int((T.f - rect[3]) / res)), min(ok.shape[0], int(math.ceil((T.f - rect[1]) / res)))
        sub = ok[r0:r1, c0:c1]
        return float(sub.mean()) if sub.size else 0.0

    esquina, test = elegir_esquina(zona, lim, frac_valida)
    buf = (test[0] - BUFFER_M, test[1] - BUFFER_M, test[2] + BUFFER_M, test[3] + BUFFER_M)
    if (test[2] - test[0]) * (test[3] - test[1]) > 0.40 * (lim[2] - lim[0]) * (lim[3] - lim[1]):
        print(f"⚠️  {zona}: el test ({LADO_TEST_M:g} x {LADO_TEST_M:g} m) ocupa más del 40 % del bloque; con un bloque de 4 x 4 teselas sería el 25 %.")
    filas = []
    for r in range(nrow):
        for c in range(ncol):
            b = (ox + c * BLOQUE_M, oy - (r + 1) * BLOQUE_M, ox + (c + 1) * BLOQUE_M, oy - r * BLOQUE_M)
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            fila = {"zona": zona, "bloque": r * ncol + c, "minx": b[0], "miny": b[1], "maxx": b[2], "maxy": b[3], "origen_x": ox, "origen_y": oy,
                    "valido": frac_valida(b), "esquina_test": esquina}
            if test[0] <= cx < test[2] and test[1] <= cy < test[3]:
                fila["split"] = "test"
            elif buf[0] <= cx < buf[2] and buf[1] <= cy < buf[3]:
                fila["split"] = "buffer"
            else:
                fila["split"] = "train" if fila["valido"] >= MIN_VALIDO_BLOQUE else "ignorar"
            filas.append(fila)
    tabla = pd.DataFrame(filas)
    cand = tabla.index[tabla["split"] == "train"].to_numpy().copy()
    rng = np.random.default_rng(SEED + sum(map(ord, zona)))
    rng.shuffle(cand)
    n_val = max(1, round(FRAC_VAL * len(cand))) if len(cand) >= 4 else 0
    tabla.loc[cand[:n_val], "split"] = "val"
    return tabla


def tabla_lut(tabla):
    lut = np.full(65536, SPLIT_COD["ignorar"], dtype=np.uint8)
    for b, s in zip(tabla["bloque"], tabla["split"]):
        lut[int(b)] = SPLIT_COD[s]
    return lut


def mapa_bloques(lim, bounds, gsd, ncol, nrow):
    minx, _, _, maxy = bounds
    xs = minx + (np.arange(PATCH_PX) + 0.5) * gsd
    ys = maxy - (np.arange(PATCH_PX) + 0.5) * gsd
    bc = np.floor((xs - lim[0]) / BLOQUE_M).astype(np.int64)
    br = np.floor((lim[3] - ys) / BLOQUE_M).astype(np.int64)
    dentro = (br[:, None] >= 0) & (br[:, None] < nrow) & (bc[None, :] >= 0) & (bc[None, :] < ncol)
    return np.where(dentro, br[:, None] * ncol + bc[None, :], SIN_BLOQUE).astype(np.uint16)


# =====================================================
# ETIQUETAS
# =====================================================

def remuestrear(valores, validez, T_src, crs, T_dst, forma, metodo):
    """Media ponderada por la parte con dato: (promedio de valor*validez) / (promedio de validez). Devuelve (valor, peso 0-1)."""
    a = np.where(validez, valores, 0.0).astype(np.float32)
    w = validez.astype(np.float32)
    oa, ow = np.zeros(forma, np.float32), np.zeros(forma, np.float32)
    kw = dict(src_transform=T_src, src_crs=crs, dst_transform=T_dst, dst_crs=crs, resampling=metodo)
    reproject(a, oa, **kw)
    reproject(w, ow, **kw)
    return np.where(ow > 1e-6, oa / np.maximum(ow, 1e-6), np.nan).astype(np.float32), ow


def recortar(arr, T, res, bounds, margen=2):
    minx, miny, maxx, maxy = bounds
    h, w = arr.shape
    c0, c1 = int(math.floor((minx - T.c) / res)) - margen, int(math.ceil((maxx - T.c) / res)) + margen
    r0, r1 = int(math.floor((T.f - maxy) / res)) - margen, int(math.ceil((T.f - miny) / res)) + margen
    c0, c1, r0, r1 = max(c0, 0), min(c1, w), max(r0, 0), min(r1, h)
    if c1 <= c0 or r1 <= r0:
        return None
    return (r0, r1, c0, c1), Affine(res, 0, T.c + c0 * res, 0, -res, T.f - r0 * res)


def etiqueta_mdt(m, crs, bounds, gsd):
    """MDT (relativo a la media del parche) y fiabilidad (fracción medida) a la rejilla del parche. None si no hay etiqueta suficiente."""
    cr = recortar(m["alt"], m["T"], m["res"], bounds)
    if cr is None:
        return None
    (r0, r1, c0, c1), Ts = cr
    alt, med = m["alt"][r0:r1, c0:c1], m["med"][r0:r1, c0:c1]
    dst = Affine(gsd, 0, bounds[0], 0, -gsd, bounds[3])
    forma = (PATCH_PX, PATCH_PX)
    ampliar = gsd < m["res"] - 1e-9
    v, w = remuestrear(alt, np.isfinite(alt), Ts, crs, dst, forma, Resampling.bilinear if ampliar else Resampling.average)
    valido = np.isfinite(v) & (w >= MIN_PESO_ETIQUETA)
    if not valido.any():
        return None
    if ampliar:                                   # medido/interpolado es propiedad de la celda de origen: vecino más próximo
        f = np.zeros(forma, np.float32)
        reproject(med, f, src_transform=Ts, src_crs=crs, dst_transform=dst, dst_crs=crs, resampling=Resampling.nearest)
    else:
        f, _ = remuestrear(med, np.isfinite(alt), Ts, crs, dst, forma, Resampling.average)
        f = np.nan_to_num(f)
    z_media = float(v[valido].mean())
    rel = np.where(valido, v - z_media, np.nan).astype(np.float32)
    return rel, valido, np.where(valido, np.clip(f, 0, 1), 0).astype(np.float32), z_media, np.clip(w, 0, 1)


def etiqueta_ndsm(src, nodata, bounds, gsd):
    """nDSM absoluto promediado sobre los subpíxeles con dato (y consistentes). None si casi no hay dato."""
    px = src.res[0]
    minx, miny, maxx, maxy = bounds
    c0, c1 = int(math.floor((minx - src.transform.c) / px)) - 1, int(math.ceil((maxx - src.transform.c) / px)) + 1
    r0, r1 = int(math.floor((src.transform.f - maxy) / px)) - 1, int(math.ceil((src.transform.f - miny) / px)) + 1
    win = Window(c0, r0, c1 - c0, r1 - r0)
    arr = src.read([1, 2, 3], window=win, boundless=True, fill_value=nodata)
    nd, med, inc = arr[0], arr[1], arr[2]
    valido = (nd != nodata) & (inc < 0.5)
    if not valido.any():
        return None
    Ts = Affine(px, 0, src.transform.c + c0 * px, 0, -px, src.transform.f - r0 * px)
    dst = Affine(gsd, 0, minx, 0, -gsd, maxy)
    forma = (PATCH_PX, PATCH_PX)
    v, w = remuestrear(nd, valido, Ts, src.crs, dst, forma, Resampling.average)
    f, _ = remuestrear(med, valido, Ts, src.crs, dst, forma, Resampling.average)
    ok = np.isfinite(v) & (w >= MIN_PESO_NDSM)
    if ok.mean() < MIN_COBERTURA_NDSM_GUARDAR:
        return None
    return np.where(ok, v, np.nan).astype(np.float32), ok, np.where(ok, np.clip(np.nan_to_num(f), 0, 1), 0).astype(np.float32), np.clip(w, 0, 1)


def etiqueta_mds(src_mds, src_nd, nodata, bounds, gsd):
    """MDS (superficie: terreno + objetos) RELATIVO a la media del parche, promediado sobre los subpíxeles con dato. Se usan los mismos
    subpíxeles que en el nDSM (con punto LiDAR, con MDT debajo y no inconsistentes), para que las dos etiquetas describan lo mismo.
    Devuelve (relativo, válido, fiabilidad = fracción con suelo medido, cota media, peso) o None si casi no hay dato."""
    if src_mds.transform != src_nd.transform or src_mds.shape != src_nd.shape:
        raise ValueError("el MDS y el nDSM de m1 no comparten rejilla: vuelve a ejecutar m1 para esta zona")
    px = src_mds.res[0]
    minx, miny, maxx, maxy = bounds
    c0, c1 = int(math.floor((minx - src_mds.transform.c) / px)) - 1, int(math.ceil((maxx - src_mds.transform.c) / px)) + 1
    r0, r1 = int(math.floor((src_mds.transform.f - maxy) / px)) - 1, int(math.ceil((src_mds.transform.f - miny) / px)) + 1
    win = Window(c0, r0, c1 - c0, r1 - r0)
    z = src_mds.read(1, window=win, boundless=True, fill_value=nodata)
    arr = src_nd.read([1, 2, 3], window=win, boundless=True, fill_value=nodata)
    valido = (z != nodata) & (arr[0] != nodata) & (arr[2] < 0.5)
    if not valido.any():
        return None
    z0 = float(np.median(z[valido]))                  # se resta antes de promediar: en float32, a 2000 m de cota se perderían décimas de mm
    Ts = Affine(px, 0, src_mds.transform.c + c0 * px, 0, -px, src_mds.transform.f - r0 * px)
    dst = Affine(gsd, 0, minx, 0, -gsd, maxy)
    forma = (PATCH_PX, PATCH_PX)
    v, w = remuestrear(np.where(valido, z - z0, 0.0), valido, Ts, src_mds.crs, dst, forma, Resampling.average)
    f, _ = remuestrear(arr[1], valido, Ts, src_mds.crs, dst, forma, Resampling.average)
    ok = np.isfinite(v) & (w >= MIN_PESO_NDSM)
    if ok.mean() < MIN_COBERTURA_NDSM_GUARDAR:
        return None
    media = float(v[ok].mean())
    rel = np.where(ok, v - media, np.nan).astype(np.float32)
    return rel, ok, np.where(ok, np.clip(np.nan_to_num(f), 0, 1), 0).astype(np.float32), z0 + media, np.clip(w, 0, 1)


def leer_imagen(src, bounds):
    ventana = from_bounds(*bounds, transform=src.transform)
    img = src.read([1, 2, 3], window=ventana, out_shape=(3, PATCH_PX, PATCH_PX), resampling=Resampling.average, boundless=True, fill_value=0)
    return np.moveaxis(img, 0, -1)


def u8(x):
    return np.clip(np.round(np.nan_to_num(x) * 255), 0, 255).astype(np.uint8)


# =====================================================
# OBJETIVOS DE GSD
# =====================================================

def objetivos_gsd(nativo, n, rng, gsd_min=None, nativo_exacto=True):
    """Lista de n GSD: FRAC_NATIVO exactamente el nativo (si procede) y el resto estratificado en log2 entre el nativo y GSD_MAX."""
    lo = max(nativo, gsd_min or GSD_MIN)
    n_nat = int(round(FRAC_NATIVO * n)) if nativo_exacto else 0
    n_res = n - n_nat
    span = math.log2(GSD_MAX / lo)
    u = (np.arange(n_res) + rng.random(n_res)) / n_res
    gs = [lo] * n_nat + [round(lo * 2 ** (span * x), 3) for x in u]
    gs = [min(max(g, lo), GSD_MAX) for g in gs]
    rng.shuffle(gs)
    return gs


def alinear(bounds, ox, oy, paso=0.25):
    """Mueve la esquina del parche a la rejilla de `paso` m del bloque (<= paso/2 de desplazamiento)."""
    lado = bounds[2] - bounds[0]
    minx = ox + round((bounds[0] - ox) / paso) * paso
    maxy = oy - round((oy - bounds[3]) / paso) * paso
    return (minx, maxy - lado, minx + lado, maxy)


# =====================================================
# GENERACIÓN DE UNA ORTOFOTO (O DEL COLOR DEL LAZ) DE UNA ZONA
# =====================================================

def generar_fuente(zona, d, e, fuente, ruta_img, gdf, tabla, ncol, nrow, lut, n_obj, gsds, semilla):
    """fuente = 'ortofoto' o 'laz_rgb'. e = entrada de la ortofoto (para año, nativo y si lleva nDSM)."""
    filas, rng = [], np.random.default_rng(semilla)
    usar_ndsm = e["gsd_nativo"] <= GSD_MIN + 1e-9
    sufijo = str(e["anio"]) + ("_laz" if fuente == "laz_rgb" else "")
    carpeta = OUTPUT_DIR / zona / sufijo
    sub = ["images", "meta"] + [f"labels_{nombre_geom(r)}" for r in RES_MDT_LISTA] + (["labels_ndsm", "labels_mds"] if usar_ndsm else [])
    for s in sub:
        (carpeta / s).mkdir(parents=True, exist_ok=True)
    lim = d["lim"]
    cuota = math.ceil(MAX_PROP_CLASE_DOMINANTE * n_obj)
    n_clase = {}
    rechazos = {"sin_mdt": 0, "siose_cubierta": 0, "edificacion": 0, "agua": 0, "cuota_cobertura": 0, "imagen_nodata": 0}
    sd = None if usar_ndsm is False else rasterio.open(d["ndsm"])
    sm = rasterio.open(d["mds"]) if usar_ndsm else None
    sin_siose = np.zeros(len(siose.TARGET_CLASSES), dtype=np.float64)
    sin_siose[siose.BACKGROUND_INDEX] = 1.0
    try:
        with rasterio.open(ruta_img) as src:
            for gsd in gsds:
                lado = PATCH_PX * gsd
                guardado = False
                for _ in range(MAX_INTENTOS_POR_PARCHE):
                    cx, cy = rng.uniform(lim[0], lim[2]), rng.uniform(lim[1], lim[3])
                    bounds = alinear((cx - lado / 2, cy - lado / 2, cx + lado / 2, cy + lado / 2), lim[0], lim[3])
                    if gdf is None:                   # sin SIOSE (SIOSE_OBLIGATORIO = False): ni filtros ni tope por cobertura
                        frac, cubierta = sin_siose, 0.0
                        cob = np.full((PATCH_PX, PATCH_PX), siose.SIN_POLIGONO, dtype=np.uint8)
                        dom = siose.BACKGROUND_INDEX
                    else:
                        frac, cubierta, cob = siose.etiquetar_parche(gdf, bounds, gsd, PATCH_PX, SUPERMUESTREO_SIOSE)   # lo más barato primero
                        if cubierta < MIN_SIOSE_CUBIERTA:
                            rechazos["siose_cubierta"] += 1
                            continue
                        if not URBANO and frac[siose.TARGET_CLASSES.index(siose.CLASE_EDIFICACION)] > MAX_FRAC_EDIFICACION:
                            rechazos["edificacion"] += 1
                            continue
                        if frac[siose.TARGET_CLASSES.index(siose.CLASE_AGUA)] > MAX_FRAC_AGUA:
                            rechazos["agua"] += 1
                            continue
                        dom = int(np.argmax(frac))
                        if n_clase.get(dom, 0) >= cuota:
                            rechazos["cuota_cobertura"] += 1
                            continue
                    img = leer_imagen(src, bounds)
                    nd_img = float(np.all(img == 0, axis=-1).mean())
                    if nd_img > 1 - MIN_IMAGEN_VALIDA:
                        rechazos["imagen_nodata"] += 1
                        continue
                    etq = {}
                    for r in RES_MDT_LISTA:
                        etq[r] = etiqueta_mdt(d["mdts"][r], d["crs"], bounds, gsd)
                    if any(v is None or v[1].mean() < MIN_COBERTURA_MDT for v in etq.values()):
                        rechazos["sin_mdt"] += 1
                        continue

                    stem = f"{zona}_{sufijo}_gsd{gsd:.3f}_{bounds[0]:.2f}_{bounds[1]:.2f}"
                    img_path = carpeta / "images" / f"{stem}.jpg"
                    Image.fromarray(img.astype(np.uint8)).save(img_path, format="JPEG", quality=JPEG_QUALITY)
                    ids = mapa_bloques(lim, bounds, gsd, ncol, nrow)
                    meta_path = carpeta / "meta" / f"{stem}.npz"
                    np.savez_compressed(meta_path, bloque=ids, cobertura=cob)
                    cod = lut[ids]
                    fila = {"zone": zona, "pnoa_year": e["anio"], "fuente_img": fuente, "gsd": gsd, "native_gsd": e["gsd_nativo"],
                            "is_native_gsd": bool(fuente == "ortofoto" and abs(gsd - e["gsd_nativo"]) < 1e-9),
                            "octava": int(math.floor(math.log2(gsd / GSD_MIN) + 1e-9)),
                            "minx": bounds[0], "miny": bounds[1], "maxx": bounds[2], "maxy": bounds[3], "patch_px": PATCH_PX,
                            "img_path": str(img_path), "meta_path": str(meta_path), "nodata_img": nd_img,
                            "siose_anio": e["siose_anio"], "con_siose": gdf is not None, "siose_cubierta": cubierta,
                            "cobertura_dominante": siose.TARGET_CLASSES[dom]}
                    for c, v in zip(siose.TARGET_CLASSES, frac):
                        fila[f"frac_{c}"] = float(v)
                    for nombre_f, cd in (("train", 0), ("val", 1), ("test", 2), ("buffer", 4)):
                        fila[f"frac_{nombre_f}"] = float((cod == cd).mean())
                    for r in RES_MDT_LISTA:
                        rel, valido, fiab, zmedia, w = etq[r]
                        g = nombre_geom(r)
                        ruta = carpeta / f"labels_{g}" / f"{stem}.npz"
                        guardar_etiqueta(ruta, altura=rel, fiabilidad=u8(fiab), densidad=u8(w))
                        fila.update({f"lbl_path_{g}": str(ruta), f"cob_{g}": float(valido.mean()), f"z_media_{g}": zmedia,
                                     f"fiab_media_{g}": float(fiab[valido].mean())})
                    fila.update({"lbl_path_ndsm": "", "cob_ndsm": 0.0, "z_media_ndsm": np.nan, "fiab_media_ndsm": np.nan,
                                 "h_media_ndsm": np.nan, "h_p95_ndsm": np.nan,
                                 "lbl_path_mds": "", "cob_mds": 0.0, "z_media_mds": np.nan, "fiab_media_mds": np.nan})
                    if usar_ndsm:
                        en = etiqueta_ndsm(sd, d["nodata"], bounds, gsd)
                        if en is not None:
                            alt, ok, fiab, w = en
                            ruta = carpeta / "labels_ndsm" / f"{stem}.npz"
                            guardar_etiqueta(ruta, altura=alt, fiabilidad=u8(fiab), densidad=u8(w))
                            fila.update({"lbl_path_ndsm": str(ruta), "cob_ndsm": float(ok.mean()), "fiab_media_ndsm": float(fiab[ok].mean()),
                                         "h_media_ndsm": float(alt[ok].mean()), "h_p95_ndsm": float(np.percentile(alt[ok], 95))})
                        em = etiqueta_mds(sm, sd, d["nodata"], bounds, gsd)
                        if em is not None:
                            rel, ok, fiab, zmedia, w = em
                            ruta = carpeta / "labels_mds" / f"{stem}.npz"
                            guardar_etiqueta(ruta, altura=rel, fiabilidad=u8(fiab), densidad=u8(w))
                            fila.update({"lbl_path_mds": str(ruta), "cob_mds": float(ok.mean()), "z_media_mds": zmedia,
                                         "fiab_media_mds": float(fiab[ok].mean())})
                    filas.append(fila)
                    n_clase[dom] = n_clase.get(dom, 0) + 1
                    guardado = True
                    break
                if not guardado:
                    rechazos["_objetivos_sin_parche"] = rechazos.get("_objetivos_sin_parche", 0) + 1
    finally:
        for s in (sd, sm):
            if s is not None:
                s.close()
    falta = len(gsds) - len(filas)
    aviso = f"  ⚠️ faltan {falta} (se agotaron los {MAX_INTENTOS_POR_PARCHE} intentos por parche)" if falta else ""
    por_oct = pd.Series([f["octava"] for f in filas]).value_counts().sort_index().to_dict() if filas else {}
    print(f"[{zona} {sufijo}] {len(filas)}/{len(gsds)} parches | por octava de GSD: {por_oct} | dominantes: "
          f"{ {siose.TARGET_CLASSES[k]: v for k, v in sorted(n_clase.items())} }{aviso}", flush=True)
    print(f"    rechazos por intento: { {k: v for k, v in rechazos.items() if v} }", flush=True)
    return filas


def fusionar(ruta, nuevo, claves, tipo):
    """Escribe `nuevo` en `ruta` sustituyendo las filas de las mismas claves; copia de seguridad previa."""
    if ruta.exists():
        previo = pd.read_csv(ruta)
        copia = ruta.with_name(f"{ruta.stem}_backup_{datetime.now():%Y%m%d_%H%M%S}.csv")
        previo.to_csv(copia, index=False)
        nuevas = set(map(tuple, nuevo[claves].astype(str).to_numpy()))
        mantener = [tuple(r) not in nuevas for r in previo[claves].astype(str).to_numpy()]
        nuevo = pd.concat([previo[mantener], nuevo], ignore_index=True)
        print(f"Copia de seguridad: {copia.name}")
    nuevo.to_csv(ruta, index=False)
    print(f"{ruta.name} actualizado: {len(nuevo)} {tipo} en total")


def comprobar_siose(zonas):
    """Estructura de SIOSE de cada ortofoto, ANTES de generar nada. Si algo falla, el programa se detiene."""
    errores, cargados = [], {}
    margen = PATCH_PX * GSD_MAX / 2
    for zona, z in zonas.items():
        try:
            blq = json.loads(ficheros_m1(z["caso"])["bloque"].read_text(encoding="utf-8"))
        except Exception as ex:
            errores.append(f"{zona}: no se pudo leer el bloque de m1 ({ex})")
            continue
        crs = CRS.from_string(blq["crs"])
        for e in z["ortofotos"]:
            fuente = ruta_siose(zona, e)
            if fuente is None:                            # solo se llega aquí con SIOSE_OBLIGATORIO = False
                cargados[(zona, e["anio"])] = None
                print(f"⚠️  SIN SIOSE {zona} {e['anio']}: sus parches se generan sin filtro de edificación/agua, sin tope por cobertura y sin mapa de cobertura.")
                continue
            try:
                gdf, info = siose.cargar_siose(fuente, crs, tuple(blq["limites"]), margen)
                cargados[(zona, e["anio"])] = gdf
                print(f"SIOSE OK {zona} {e['anio']}: {info['gpkg']} | {info['poligonos']} polígonos | modo '{info['modo']}' | "
                      f"suma ~100 % en {info['suma_ok_%']:.1f} % | códigos mapeados {info['mapeado_%']:.1f} %")
            except siose.SioseEsquemaError as ex:
                errores.append(f"{zona} ({e['anio']}) {fuente}:\n  {ex}")
            except Exception as ex:
                errores.append(f"{zona} ({e['anio']}) {fuente}: {type(ex).__name__}: {ex}")
    if errores:
        print("\n❌ SIOSE NO PASA LA COMPROBACIÓN DE ESTRUCTURA: no se genera nada. Qué cambiar: docstring de siose_modulo.py (casos A-F).\n")
        print("\n\n".join(errores))
        sys.exit(1)
    return cargados


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    solo_comprobar = "--comprobar" in sys.argv
    zonas = ZONAS
    if args:
        if set(args) - set(ZONAS):
            print(f"⚠️  Zona(s) desconocidas: {sorted(set(args) - set(ZONAS))}. Disponibles: {sorted(ZONAS)}")
            sys.exit(1)
        zonas = {k: v for k, v in ZONAS.items() if k in args}
    zonas = validar_ficheros(zonas)
    cargados = comprobar_siose(zonas)
    if solo_comprobar:
        print("\nComprobaciones OK (ficheros y SIOSE). No se ha generado nada (--comprobar).")
        return
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    ruta_bloques = OUTPUT_DIR / "bloques.csv"
    bloques = pd.read_csv(ruta_bloques) if ruta_bloques.exists() else pd.DataFrame(columns=["zona", "bloque", "split"])
    todas = list(ZONAS)
    filas, fallos, bloques_nuevos = [], [], []
    for zona, z in zonas.items():
        print("\n" + "=" * 60 + f"\n{zona}\n" + "=" * 60, flush=True)
        try:
            d = cargar_zona(zona, z)
            lim = d["lim"]
            ncol, nrow = int(math.ceil((lim[2] - lim[0]) / BLOQUE_M)), int(math.ceil((lim[3] - lim[1]) / BLOQUE_M))
            tabla = bloques[bloques["zona"] == zona]
            if tabla.empty:
                tabla = crear_bloques(zona, d)
                bloques_nuevos.append(tabla)
            else:
                if "origen_x" not in tabla.columns or "esquina_test" not in tabla.columns:
                    raise ValueError(f"bloques.csv de {zona} es de una versión anterior de m2 (sin origen_x/esquina_test): borra esa zona de bloques.csv "
                                     f"y regenera sus parches.")
                ancho = float((tabla["maxx"] - tabla["minx"]).iloc[0])
                if abs(ancho - BLOQUE_M) > 1e-6 or abs(float(tabla["origen_x"].iloc[0]) - lim[0]) > 1e-6 or abs(float(tabla["origen_y"].iloc[0]) - lim[3]) > 1e-6 \
                        or len(tabla) != ncol * nrow:
                    raise ValueError(f"bloques.csv de {zona} no cuadra con el bloque actual de m1 (BLOQUE_M {BLOQUE_M:g}, origen {lim[0]:.0f},{lim[3]:.0f}, "
                                     f"{ncol * nrow} bloques): cambió la extensión de LiDAR o BLOQUE_M, y los números de bloque quedarían desalineados. Borra esa zona de "
                                     f"bloques.csv Y regenera sus parches.")
                print(f"Reparto de bloques existente en bloques.csv ({len(tabla)} bloques): se respeta.")
            lut = tabla_lut(tabla)
            print("Bloques:", tabla["split"].value_counts().to_dict(), f"| esquina de test: {tabla['esquina_test'].iloc[0]} | nDSM y MDS: sí | "
                  f"color del LAZ: {d['rgb']}")
        except Exception as ex:
            print(f"  ❌ ERROR en {zona}: {type(ex).__name__}: {ex}")
            fallos.append((zona, "bloques/etiquetas", str(ex)))
            continue
        for e in z["ortofotos"]:
            rng0 = np.random.default_rng(SEED + 1000 * todas.index(zona) + e["anio"])
            gdf = cargados[(zona, e["anio"])]
            try:
                gs = objetivos_gsd(e["gsd_nativo"], N_POR_ORTOFOTO, rng0)
                filas += generar_fuente(zona, d, e, "ortofoto", e["tif"], gdf, tabla, ncol, nrow, lut, N_POR_ORTOFOTO, gs, SEED + 1000 * todas.index(zona) + e["anio"])
                if d["ruta_rgb_laz"] is not None and e["gsd_nativo"] <= GSD_MIN + 1e-9:
                    n_x = int(round(FRAC_EXTRA_RGB_LAZ * N_POR_ORTOFOTO))
                    gs = objetivos_gsd(GSD_RGB_LAZ_MIN, n_x, rng0, gsd_min=GSD_RGB_LAZ_MIN)
                    filas += generar_fuente(zona, d, e, "laz_rgb", d["ruta_rgb_laz"], gdf, tabla, ncol, nrow, lut, n_x, gs, SEED + 7000 + 1000 * todas.index(zona) + e["anio"])
            except Exception as ex:
                print(f"  ❌ ERROR en {zona} ({e['anio']}): {type(ex).__name__}: {ex}")
                fallos.append((zona, e["anio"], str(ex)))

    print()
    if bloques_nuevos:
        fusionar(ruta_bloques, pd.concat(bloques_nuevos, ignore_index=True), ["zona"], "bloques")
    if filas:
        fusionar(OUTPUT_DIR / "manifest.csv", pd.DataFrame(filas), ["zone", "pnoa_year", "fuente_img"], "parches")
    else:
        print("No se generó ningún parche nuevo: manifest.csv se deja como estaba.")
    if fallos:
        print(f"\n⚠️  {len(fallos)} fallo(s):")
        for zona, anio, err in fallos:
            print(f"  - {zona} ({anio}): {err}")


if __name__ == "__main__":
    main()

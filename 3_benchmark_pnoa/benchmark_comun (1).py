# -*- coding: utf-8 -*-
"""
benchmark_comun.py
==================

Módulo común del benchmark "profundidad monocular frente a fine-tuning sobre
ortofotos PNOA". No se ejecuta: lo importan los scripts numerados.

    00_descargar_modelos.py      descarga los pesos de Hugging Face
    01_inferencia.py             corre cada modelo y guarda su salida cruda
    02_evaluacion.py             alinea, mide y calibra (sin GPU)
    03_figuras_e_informe.py      figuras e INFORME.md con la interpretación

Qué contiene este archivo
-------------------------
1. CONFIGURACIÓN COMPARTIDA (en mayúsculas, justo debajo): rutas de datos,
   nombres de columnas del manifest, carpeta de resultados y catálogo de
   modelos. Es lo primero que hay que revisar antes de ejecutar nada.
2. Lectura de datos. El benchmark lee DIRECTAMENTE el dataset que genera
   m2_parches_terreno.py (manifest.csv, bloques.csv, JPEG, etiquetas y meta).
   `leer_manifest()` y `leer_parche()` son las ÚNICAS funciones que conocen ese
   formato. Si cambia, se cambia solo ahí.
3. Caché de predicciones (lo que une la inferencia con la evaluación).
4. Geometría y estadística: ajuste afín, apertura morfológica, agregación a
   celdas, pendiente de Horn, plano de mejor ajuste, Spearman, etc.

Convenciones
------------
- Todas las alturas en metros. Los ángulos en grados.
- "MDSn" = altura sobre el suelo; "MDT" = terreno; "MDS" = MDT + MDSn.
- Una "salida" de modelo puede ser:
    disparidad    mayor = más cerca de la cámara = más alto   (signo +1)
    profundidad   mayor = más lejos = más bajo                (signo -1)
    altura_m      metros de altura sobre el suelo (MDSn)      (signo +1)
    mdt_m         metros de terreno relativo                  (signo +1)
    mds_m         metros de superficie relativa (MDT + MDSn)  (signo +1)
  El signo se fija aquí, a priori; nunca se ajusta con los datos de test.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

# =============================================================================
# 1. CONFIGURACIÓN COMPARTIDA  (revisar antes de ejecutar)
# =============================================================================

RAIZ = Path(__file__).resolve().parent

# --- Datos -------------------------------------------------------------------
# El benchmark lee el dataset de m2_parches_terreno.py tal cual. Disposición
# que se supone por defecto (el benchmark DENTRO de la carpeta de trabajo):
#     trabajo/dataset_terrenov4/      manifest.csv, bloques.csv, parches   (m2)
#     trabajo/entrenamientos_dem/     entrenamiento_N_geometrico_X         (m3)
#     trabajo/benchmark_pnoa/         este proyecto, con modelos/ y resultados/
# Si no es así, cambia DATASET y ENTRENAMIENTOS.
DATASET = RAIZ.parent / "2_dems" / "dataset_terrenov4"
ENTRENAMIENTOS = RAIZ.parent / "2_dems" / "entrenamientos_dem"

# Un manifest por geometría (en el dataset de m2 es el mismo archivo). Usa None
# para omitir una tarea.
MANIFEST = {
    "mdsn": DATASET / "manifest.csv",
    "mdt": DATASET / "manifest.csv",
}

# Las rutas del manifest de m2 son relativas a la carpeta desde la que se lanzó
# m2 (la que CONTIENE el dataset). None = se deduce sola, probando la carpeta
# madre del manifest, la del manifest y la carpeta actual.
BASE_RUTAS = None

# MDT con el que se evalúa la tarea `mdt` (m2 genera dos: "mdt05" y "mdt1").
# El fine-tuning de MDT que se compara debe haberse entrenado con este.
MDT_BENCHMARK = "mdt05"

# Nombres de columna en el manifest de m2. Solo COL_IMAGEN y COL_GSD son
# obligatorias; si falta otra, lo que dependa de ella se omite con un aviso.
COL_ID = "id"                      # m2 no la escribe: se usa el nombre del JPEG
COL_IMAGEN = "img_path"
COL_ETIQUETA = {"mdsn": "lbl_path_ndsm", "mdt": f"lbl_path_{MDT_BENCHMARK}"}
COL_META = "meta_path"             # .npz con el mapa `bloque` de cada parche
COL_ZONA = "zone"
COL_GSD = "gsd"
COL_SIOSE = "cobertura_dominante"
COL_ANIO_PNOA = "pnoa_year"
COL_ANIO_LIDAR = "anio_lidar"      # m2 no la escribe: ver ANIO_LIDAR_POR_ZONA
COL_X = "minx"                     # UTM, metros
COL_Y = "maxy"
COORDENADAS = "esquina_sup_izq"    # o "centro" o "esquina_inf_izq"
COL_FUENTE = "fuente_img"          # "ortofoto" o "laz_rgb"
FUENTES_ADMITIDAS = ("ortofoto",)  # None = todas. Los parches con el color del
                                   # LAZ como imagen no son ortofotos PNOA.

# Año del vuelo LiDAR de cada zona, para estratificar por desfase temporal
# entre la ortofoto y el LiDAR. m2 no lo guarda; rellénalo a mano (es el año
# de la tercera cobertura en cada zona) o déjalo vacío y se omite ese estrato.
ANIO_LIDAR_POR_ZONA =  { # p. ej. {"1_maranosa": 2024, "9_donana": 2023}
    "1_maranosa": 2024,
    "2_valsain": 2024,
    "3_selva_irati": 2024,
    "4_monfrague": 2023,
    "5_sierra_cazorla": 2024,
    "6_monegros": 2023,
    "7_desierto_tabernas": 2024,
    "8_tablas_daimiel": 2025,
    "9_donana": 2024,
    "A_sierra_nevada": 2024
    }

# --- Partición: tiene que ser LA MISMA con la que se entrenó el fine-tuning ---
#   "bloques"  (MODO_PARTICION = "bloques" de m3) Por PÍXEL: el mapa `bloque`
#              de cada parche y bloques.csv dicen qué píxeles son de test, de
#              validación o de entrenamiento. Un parche entra en test si al
#              menos MIN_FRAC_FASE de sus píxeles son de test (si no, en
#              validación con el mismo criterio) y SOLO se evalúan sus píxeles
#              de esa fase. El resto del parche se ignora.
#   "zonas"    (modo "zonas" de m3) Zonas enteras: ZONAS_VAL y ZONAS_TEST.
#   "columna"  Una columna COL_PARTICION con train / val / test por parche.
# El modo "gsd" de m3 no está implementado aquí.
MODO_PARTICION = "bloques"
BLOQUES_CSV = DATASET / "bloques.csv"
MIN_FRAC_FASE = 0.15               # el mismo valor que en m3
COL_FRAC = {"train": "frac_train", "val": "frac_val", "test": "frac_test"}
CLAVE_BLOQUE_META = "bloque"
ZONAS_VAL = ["A_sierra_nevada"]    # solo con MODO_PARTICION = "zonas"
ZONAS_TEST = ["6_monegros"]
COL_PARTICION = "particion"        # solo con MODO_PARTICION = "columna"

# Valores admitidos en la columna de partición (en minúsculas).
NOMBRES_PARTICION = {
    "train": {"train", "entrenamiento", "entreno"},
    "val": {"val", "valid", "validacion", "validación", "validation"},
    "test": {"test", "prueba"},
}

# Claves dentro de cada .npz de etiqueta.
CLAVES_NPZ = {
    "mdsn": {"altura": "altura", "fiabilidad": "fiabilidad", "bloque": "bloque"},
    "mdt": {"altura": "altura", "fiabilidad": "fiabilidad", "bloque": "bloque"},
}

# Un píxel es válido si su altura no es NaN y fiabilidad >= este mínimo.
# En el dataset de m2 `fiabilidad` es la fracción del píxel con suelo MEDIDO
# (no interpolado), de 0 a 255.
#   MDT : 128 = al menos la mitad medida. Es el UMBRAL_MEDIDO = 0.5 de m3, así
#         que el benchmark y metricas_test.csv de m3 miran los mismos píxeles.
#   MDSn: basta con que la altura no sea NaN (hueco = sin punto LiDAR).
FIABILIDAD_MIN = {"mdsn": 0, "mdt": 128}

TAM_PARCHE = 518

# Máximo de parches por zona en cada partición, p. ej. {"test": 150, "val": 30}.
# None = todos. Se eligen al azar con semilla fija, repartidos entre los
# intervalos de GSD y dando preferencia a los parches que tienen etiqueta de
# MDSn (los de ortofotos antiguas solo valen para la tarea mdt). La elección es
# la misma para la inferencia, la evaluación y el informe. Sirve para acotar el
# tamaño de la caché de predicciones (unos 0,5 MB por parche y modelo).
MAX_PARCHES_POR_ZONA = None
SEMILLA_MUESTRA = 0

# Agrupación del GSD continuo en intervalos para tablas y calibración.
BORDES_GSD = [0.0, 0.30, 0.42, 0.60, 0.85, 1.20, 1.70, 1e9]
ETIQUETAS_GSD = ["0.25", "0.35", "0.50", "0.70", "1.00", "1.40", "2.00"]

# --- Resultados y modelos ----------------------------------------------------
CARPETA_RESULTADOS = RAIZ / "resultados"
NOMBRE_DIR_INFERENCIA = "01_inferencia"
NOMBRE_DIR_EVALUACION = "02_evaluacion"
NOMBRE_DIR_INFORME = "03_informe"

#CARPETA_MODELOS = RAIZ / "modelos"            # pesos, una subcarpeta por modelo
CARPETA_MODELOS = rf"/home/jovyan/A10_benchmark_depth/modelos"
#CARPETA_CODIGO = RAIZ / "modelos" / "codigo"  # repositorios clonados (Metric3D)
CARPETA_CODIGO = rf"/home/jovyan/A10_benchmark_depth/modelos/codigo"
COMPRIMIR_CACHE = False            # True: predicciones comprimidas (menos disco,
                                   # algo más lento). Se leen igual de las dos formas


def _aplicar_perfil() -> None:
    """Cambia variables de esta configuración desde un archivo aparte.

        PERFIL=../perfil_90gb.json python 01_inferencia.py

    El archivo es un JSON; se lee su sección "benchmark_comun". Es el mismo
    mecanismo (y puede ser el mismo archivo) que usan m1, m2 y m3; ver
    perfil.py. Sin la variable de entorno PERFIL no hace nada.
    """
    ruta = os.environ.get("PERFIL", "").strip()
    if not ruta:
        return
    if not Path(ruta).exists():
        raise SystemExit(f"ERROR: PERFIL={ruta} no existe (ruta relativa a la "
                         "carpeta desde la que lanzas el script).")
    cambios = {k: v for k, v in json.loads(Path(ruta).read_text(encoding="utf-8"))
               .get("benchmark_comun", {}).items() if not k.startswith("_")}
    desconocidas = [k for k in cambios if k not in globals()]
    if desconocidas:
        raise SystemExit(f"ERROR: el perfil {ruta} cambia variables que no existen "
                         f"en benchmark_comun: {desconocidas}")
    for k, v in cambios.items():
        if isinstance(globals()[k], Path) and isinstance(v, str):
            v = Path(v)                 # JSON no tiene rutas ni tuplas
        elif isinstance(globals()[k], tuple) and isinstance(v, list):
            v = tuple(v)
        antes, ahora = repr(globals()[k]), repr(v)
        corto = lambda s: s if len(s) <= 90 else s[:87] + "..."      # noqa: E731
        print(f"[perfil {Path(ruta).name}] {k}: {corto(antes)} -> {corto(ahora)}", flush=True)
        globals()[k] = v


_aplicar_perfil()

# --- Catálogo de modelos -----------------------------------------------------
# prioridad: 1 imprescindible, 2 recomendado, 3 opcional.
# vram_gb : estimación conservadora para lote 1 a 518 px (solo para el aviso).
# ruta    : None = CARPETA_MODELOS / <nombre>. Pon una ruta absoluta si los
#           pesos están en otro sitio.
CATALOGO = {
    # ---- Profundidad genérica (transformers) ----
    "dav2_large": dict(
        hf="depth-anything/Depth-Anything-V2-Large-hf", adaptador="hf",
        salida="disparidad", vram_gb=3.0, prioridad=1),
    "dav2_base": dict(
        hf="depth-anything/Depth-Anything-V2-Base-hf", adaptador="hf",
        salida="disparidad", vram_gb=2.0, prioridad=1),
    "dav2_small": dict(
        hf="depth-anything/Depth-Anything-V2-Small-hf", adaptador="hf",
        salida="disparidad", vram_gb=1.5, prioridad=1),
    "dav2_metric_outdoor_large": dict(
        hf="depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf",
        adaptador="hf", salida="profundidad", vram_gb=3.0, prioridad=1),
    "depth_pro": dict(
        hf="apple/DepthPro-hf", adaptador="hf", salida="profundidad",
        vram_gb=10.0, prioridad=1),
    "midas31_beit_large_512": dict(
        hf="Intel/dpt-beit-large-512", adaptador="hf", salida="disparidad",
        vram_gb=3.0, prioridad=2),
    "dav1_large": dict(
        hf="LiheYoung/depth-anything-large-hf", adaptador="hf",
        salida="disparidad", vram_gb=3.0, prioridad=2),
    "zoedepth_nk": dict(
        hf="Intel/zoedepth-nyu-kitti", adaptador="hf", salida="profundidad",
        vram_gb=3.0, prioridad=3),
    "midas30_dpt_large": dict(
        hf="Intel/dpt-large", adaptador="hf", salida="disparidad",
        vram_gb=3.0, prioridad=3),
    # ---- Profundidad genérica (paquetes propios) ----
    "da3_mono_large": dict(
        hf="depth-anything/DA3MONO-LARGE", adaptador="da3",
        salida="profundidad", vram_gb=4.0, prioridad=1,
        # 518 = 37 x 14: el parche entra sin reescalar (el defecto del paquete
        # es 504, que obligaría a un remuestreo innecesario).
        opciones=dict(process_res=518)),
    "da3_metric_large": dict(
        hf="depth-anything/DA3METRIC-LARGE", adaptador="da3",
        salida="profundidad", vram_gb=4.0, prioridad=2,
        opciones=dict(process_res=518)),
    "moge2_vitl": dict(
        hf="Ruicheng/moge-2-vitl-normal", adaptador="moge",
        salida="profundidad", vram_gb=4.0, prioridad=1,
        opciones=dict(version=2)),
    "moge3_vitl": dict(
        hf="Ruicheng/moge-3-vitl", adaptador="moge", salida="profundidad",
        vram_gb=5.0, prioridad=3, opciones=dict(version=3)),
    "unidepth_v2_vitl": dict(
        hf="lpiccinelli/unidepth-v2-vitl14", adaptador="unidepth",
        salida="profundidad", vram_gb=4.0, prioridad=2),
    "metric3d_v2_vitl": dict(
        hf="JUGGHM/Metric3D", adaptador="metric3d", salida="profundidad",
        vram_gb=5.0, prioridad=2,
        archivos=["metric_depth_vit_large_800k.pth"],
        opciones=dict(archivo="metric_depth_vit_large_800k.pth",
                      entrada_hub="metric3d_vit_large",
                      repo_codigo="Metric3D")),
    "marigold_v1_1": dict(
        hf="prs-eth/marigold-depth-v1-1", adaptador="marigold",
        salida="profundidad", vram_gb=8.0, prioridad=2,
        # Solo la variante fp16: el repositorio completo pesa ~14 GB.
        archivos=["*.json", "*.txt", "*fp16*"]),
    # ---- Altura de dosel (dominio teledetección) ----
    # Nota: la ficha de Depth Any Canopy no dice en qué unidades sale. Se trata
    # como metros; si no lo fueran, P0 saldrá mal y P1 lo delatará.
    "depth_any_canopy_base": dict(
        hf="DarthReca/depth-any-canopy-base", adaptador="hf",
        salida="altura_m", vram_gb=2.0, prioridad=1),
    "depth_any_canopy_small": dict(
        hf="DarthReca/depth-any-canopy-small", adaptador="hf",
        salida="altura_m", vram_gb=1.5, prioridad=2),
    "chmv2": dict(
        hf="facebook/dinov3-vitl16-chmv2-dpt-head", adaptador="hf",
        salida="altura_m", vram_gb=4.0, prioridad=1,
        # Teselas de 16: se rellena por reflexión a 528 y se recorta al salir.
        opciones=dict(relleno_multiplo=16)),
    # ---- Tu fine-tuning (carpetas de entrenamiento de m3) ----
    # ruta=None: se busca sola en ENTRENAMIENTOS la carpeta
    # entrenamiento_N_geometrico_<geometrico> que tenga checkpoints/mejor.pt.
    # Si hay más de una con esa geometría hay que elegir: pon aquí su ruta.
    "finetuning_mdsn": dict(
        hf=None, adaptador="finetuning", salida="altura_m", vram_gb=4.0,
        prioridad=1, ruta=None, opciones=dict(geometrico="ndsm")),
    "finetuning_mdt": dict(
        hf=None, adaptador="finetuning", salida="mdt_m", vram_gb=4.0,
        prioridad=1, ruta=None, opciones=dict(geometrico=MDT_BENCHMARK)),
    "finetuning_mds": dict(
        hf=None, adaptador="finetuning", salida="mds_m", vram_gb=4.0,
        prioridad=1, ruta=None, opciones=dict(geometrico="mds")),
    # ---- Línea base sin pesos: "lo oscuro es alto" ----
    "base_luminancia": dict(
        hf=None, adaptador="luminancia", salida="disparidad", vram_gb=0.0,
        prioridad=1, ruta="(sin pesos)"),
}

SIGNO = {"disparidad": 1.0, "profundidad": -1.0, "altura_m": 1.0, "mdt_m": 1.0,
         "mds_m": 1.0}

# =============================================================================
# 2. UTILIDADES GENERALES
# =============================================================================


def dir_inferencia() -> Path:
    return Path(CARPETA_RESULTADOS) / NOMBRE_DIR_INFERENCIA


def dir_evaluacion() -> Path:
    return Path(CARPETA_RESULTADOS) / NOMBRE_DIR_EVALUACION


def dir_informe() -> Path:
    return Path(CARPETA_RESULTADOS) / NOMBRE_DIR_INFORME


def entrenamientos_candidatos(nombre: str) -> list[Path]:
    """Carpetas de m3 con checkpoints/mejor.pt de la geometría de `nombre`."""
    geom = CATALOGO[nombre].get("opciones", {}).get("geometrico")
    raiz = Path(ENTRENAMIENTOS)
    if not geom or not raiz.exists():
        return []
    return sorted(d for d in raiz.iterdir()
                  if d.is_dir() and d.name.endswith(f"_geometrico_{geom}")
                  and (d / "checkpoints" / "mejor.pt").exists())


def ruta_modelo(nombre: str) -> Path | None:
    """Carpeta local de los pesos de un modelo del catálogo (o None)."""
    cfg = CATALOGO[nombre]
    if cfg.get("adaptador") == "finetuning" and not cfg.get("ruta"):
        candidatos = entrenamientos_candidatos(nombre)
        return candidatos[0] if len(candidatos) == 1 else None
    if "ruta" in cfg:
        return Path(cfg["ruta"]) if cfg["ruta"] else None
    return Path(CARPETA_MODELOS) / nombre


class Avisos:
    """Recoge avisos para imprimirlos, repetirlos al final y guardarlos."""

    def __init__(self, silencioso: bool = False) -> None:
        self.lista: list[str] = []
        self.silencioso = silencioso

    def aviso(self, texto: str) -> None:
        if texto not in self.lista:
            self.lista.append(texto)
        if not self.silencioso:
            print(f"  [AVISO] {texto}", flush=True)

    def resumen(self) -> None:
        if not self.lista:
            print("\nSin avisos.")
            return
        print(f"\n{'=' * 78}\nAVISOS ({len(self.lista)})\n{'=' * 78}")
        for t in self.lista:
            print(f"  - {t}")

    def guardar(self, ruta: Path) -> None:
        Path(ruta).parent.mkdir(parents=True, exist_ok=True)
        Path(ruta).write_text("\n".join(self.lista) + ("\n" if self.lista else ""),
                              encoding="utf-8")


def titulo(texto: str) -> None:
    print(f"\n{'=' * 78}\n{texto}\n{'=' * 78}", flush=True)


def bin_gsd(gsd: float) -> str:
    i = int(np.searchsorted(BORDES_GSD, float(gsd), side="right")) - 1
    return ETIQUETAS_GSD[max(0, min(i, len(ETIQUETAS_GSD) - 1))]


def _id_seguro(texto: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(texto)).strip("_")


# =============================================================================
# 3. LECTURA DE DATOS
# =============================================================================


def _ruta_abs(valor, base: Path) -> str:
    if valor is None or (isinstance(valor, float) and np.isnan(valor)):
        return ""
    v = str(valor).strip()
    if not v or v.lower() == "nan":
        return ""
    p = Path(v)
    return str(p if p.is_absolute() else (base / p))


def _base_de_rutas(ruta_manifest: Path, ejemplo: str) -> Path:
    """Carpeta respecto a la que están escritas las rutas del manifest."""
    if BASE_RUTAS is not None:
        return Path(BASE_RUTAS)
    carpeta = Path(ruta_manifest).parent
    if Path(ejemplo).is_absolute():
        return carpeta
    for base in (carpeta.parent, carpeta, Path.cwd()):
        if (base / ejemplo).exists():
            return base
    raise FileNotFoundError(
        f"No encuentro '{ejemplo}' (primera imagen del manifest) ni desde "
        f"{carpeta.parent} ni desde {carpeta} ni desde la carpeta actual. m2 "
        "escribe las rutas relativas a la carpeta desde la que se lanzó: pon "
        "esa carpeta en BASE_RUTAS (benchmark_comun.py).")


def _particion_del_manifest(crudo: pd.DataFrame, ruta: Path,
                            avisos: Avisos) -> tuple[list, list]:
    """(partición, contacto con entrenamiento) de cada parche."""
    n = len(crudo)
    if MODO_PARTICION == "bloques":
        faltan = [c for c in COL_FRAC.values() if c not in crudo.columns]
        if faltan:
            raise KeyError(
                f"MODO_PARTICION = 'bloques' necesita las columnas {faltan} en "
                f"{ruta} (las escribe m2). Si la partición es otra, cambia "
                "MODO_PARTICION en benchmark_comun.py.")
        ft, fv, fe = (pd.to_numeric(crudo[COL_FRAC[k]], errors="coerce")
                      .fillna(0.0).to_numpy() for k in ("test", "val", "train"))
        part = np.where(ft >= MIN_FRAC_FASE, "test",
                        np.where(fv >= MIN_FRAC_FASE, "val",
                                 np.where(fe >= MIN_FRAC_FASE, "train", "otro")))
        contacto = np.where(fe > 0, "toca_entrenamiento", "sin_entrenamiento")
        return list(part), list(contacto)
    if MODO_PARTICION == "zonas":
        zonas = crudo[COL_ZONA].astype(str)
        if set(ZONAS_VAL) & set(ZONAS_TEST):
            raise ValueError("ZONAS_VAL y ZONAS_TEST comparten zonas.")
        desconocidas = (set(ZONAS_VAL) | set(ZONAS_TEST)) - set(zonas)
        if desconocidas:
            avisos.aviso(f"ZONAS_VAL / ZONAS_TEST nombran zonas que no están en "
                         f"el manifest: {sorted(desconocidas)}.")
        part = np.where(zonas.isin(ZONAS_TEST), "test",
                        np.where(zonas.isin(ZONAS_VAL), "val", "train"))
        return list(part), [""] * n
    if MODO_PARTICION != "columna":
        raise ValueError(f"MODO_PARTICION no válido: {MODO_PARTICION!r}")
    if COL_PARTICION in crudo.columns:
        inverso = {v: k for k, vs in NOMBRES_PARTICION.items() for v in vs}
        return ([inverso.get(str(v).strip().lower(), "otro")
                 for v in crudo[COL_PARTICION]], [""] * n)
    avisos.aviso(f"El manifest {Path(ruta).name} no tiene columna de "
                 f"partición ('{COL_PARTICION}'): todos los parches se "
                 "tratan como test y la calibración P1 se hace dejando "
                 "fuera la zona evaluada.")
    return ["test"] * n, [""] * n


def _normalizar_manifest(ruta: Path, avisos: Avisos) -> pd.DataFrame:
    crudo = pd.read_csv(ruta)
    for col in (COL_IMAGEN, COL_GSD):
        if col not in crudo.columns:
            raise KeyError(
                f"El manifest {ruta} no tiene la columna obligatoria '{col}'. "
                f"Columnas presentes: {list(crudo.columns)}. Ajusta COL_* en "
                "benchmark_comun.py.")
    if FUENTES_ADMITIDAS and COL_FUENTE in crudo.columns:
        admitida = crudo[COL_FUENTE].astype(str).isin(FUENTES_ADMITIDAS)
        if not admitida.all():
            print(f"  {int((~admitida).sum())} parches con imagen de otra fuente "
                  f"({sorted(set(crudo.loc[~admitida, COL_FUENTE].astype(str)))}) "
                  "quedan fuera del benchmark (FUENTES_ADMITIDAS).", flush=True)
        crudo = crudo[admitida].reset_index(drop=True)
    if crudo.empty:
        raise ValueError(f"El manifest {ruta} no tiene ningún parche utilizable.")
    base = _base_de_rutas(ruta, str(crudo[COL_IMAGEN].iloc[0]))
    df = pd.DataFrame()
    df["imagen"] = [_ruta_abs(v, base) for v in crudo[COL_IMAGEN]]
    if COL_ID in crudo.columns:
        df["id"] = [_id_seguro(v) for v in crudo[COL_ID]]
    else:
        df["id"] = [_id_seguro(Path(v).stem) for v in df["imagen"]]
    if df["id"].duplicated().any():
        # Mismo nombre de archivo en carpetas distintas: usar la ruta relativa.
        df["id"] = [_id_seguro(str(v)) for v in crudo[COL_IMAGEN]]
    for tarea, col in COL_ETIQUETA.items():
        if col in crudo.columns:
            df[f"etiqueta_{tarea}"] = [_ruta_abs(v, base) for v in crudo[col]]
    df["gsd"] = pd.to_numeric(crudo[COL_GSD], errors="coerce").to_numpy()

    def opcional(col, defecto, numerica=False):
        if col in crudo.columns:
            if numerica:
                return pd.to_numeric(crudo[col], errors="coerce").to_numpy()
            return crudo[col].astype(str).to_numpy()
        avisos.aviso(f"El manifest {Path(ruta).name} no tiene la columna "
                     f"'{col}': se omite lo que dependa de ella.")
        return np.full(len(crudo), defecto, dtype=float if numerica else object)

    df["zona"] = opcional(COL_ZONA, "zona_unica")
    df["siose"] = opcional(COL_SIOSE, "")
    df["anio_pnoa"] = opcional(COL_ANIO_PNOA, np.nan, numerica=True)
    if COL_ANIO_LIDAR in crudo.columns:
        df["anio_lidar"] = pd.to_numeric(crudo[COL_ANIO_LIDAR], errors="coerce").to_numpy()
    else:
        df["anio_lidar"] = [float(ANIO_LIDAR_POR_ZONA.get(z, np.nan))
                            for z in df["zona"]]
        sin_anio = sorted(set(df.loc[df["anio_lidar"].isna(), "zona"]))
        if sin_anio:
            avisos.aviso("Sin año de LiDAR para las zonas "
                         f"{sin_anio} (ANIO_LIDAR_POR_ZONA en benchmark_comun.py): "
                         "en ellas no se estratifica por desfase temporal.")
    df["x"] = opcional(COL_X, np.nan, numerica=True)
    df["y"] = opcional(COL_Y, np.nan, numerica=True)
    df["meta"] = ([_ruta_abs(v, base) for v in crudo[COL_META]]
                  if COL_META in crudo.columns else "")
    df["particion"], df["contacto"] = _particion_del_manifest(crudo, ruta, avisos)
    return df


def leer_manifest(avisos: Avisos | None = None) -> pd.DataFrame:
    """Lee el o los manifests y devuelve una tabla normalizada.

    Columnas de salida: id, imagen, meta, etiqueta_mdsn, etiqueta_mdt, gsd,
    gsd_bin, zona, siose, anio_pnoa, anio_lidar, desfase, x, y, particion,
    contacto.
    """
    avisos = avisos or Avisos()
    rutas = {t: Path(p) for t, p in MANIFEST.items() if p}
    if not rutas:
        raise ValueError("MANIFEST no apunta a ningún archivo.")
    tablas: dict[Path, pd.DataFrame] = {}
    for ruta in dict.fromkeys(rutas.values()):
        if not ruta.exists():
            raise FileNotFoundError(
                f"No existe el manifest {ruta}. Ajusta MANIFEST en "
                "benchmark_comun.py.")
        tablas[ruta] = _normalizar_manifest(ruta, avisos)
    lista = list(tablas.values())
    df = lista[0]
    for otra in lista[1:]:
        df = df.merge(otra, on="id", how="outer", suffixes=("", "_b"))
        for col in [c for c in df.columns if c.endswith("_b")]:
            orig = col[:-2]
            df[orig] = df[orig].where(df[orig].notna() & (df[orig] != ""), df[col])
            df = df.drop(columns=col)
    for tarea in COL_ETIQUETA:
        col = f"etiqueta_{tarea}"
        if col not in df.columns:
            df[col] = ""
            avisos.aviso(f"No hay columna de etiqueta para '{tarea}' "
                         f"('{COL_ETIQUETA[tarea]}'): esa tarea no se evalúa.")
        df[col] = df[col].fillna("").astype(str)
    malos = df["gsd"].isna() | (df["gsd"] <= 0)
    if malos.any():
        avisos.aviso(f"{int(malos.sum())} parches sin GSD válido: se descartan.")
        df = df[~malos]
    df = df.reset_index(drop=True)
    df["gsd_bin"] = [bin_gsd(g) for g in df["gsd"]]
    df["desfase"] = df["anio_lidar"] - df["anio_pnoa"]
    if MAX_PARCHES_POR_ZONA:
        df = _limitar_por_zona(df)
    return df


def _limitar_por_zona(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica MAX_PARCHES_POR_ZONA: muestra fija y repartida entre GSD."""
    rng = np.random.default_rng(SEMILLA_MUESTRA)
    orden = df.sort_values("id").assign(_azar=lambda d: rng.random(len(d)))
    # Los parches sin etiqueta de MDSn (ortofotos antiguas: solo sirven para la
    # tarea mdt) van al final de la cola: solo entran si faltan de los otros.
    orden["_azar"] += (orden["etiqueta_mdsn"].astype(str) == "").astype(float)
    # Turno de cada parche dentro de su intervalo de GSD: al quedarse con los
    # primeros turnos, todos los intervalos aportan por igual mientras tengan.
    orden["_turno"] = orden.groupby(["zona", "particion", "gsd_bin"])["_azar"] \
        .rank(method="first")
    conservar = []
    for (zona, part), g in orden.groupby(["zona", "particion"]):
        tope = MAX_PARCHES_POR_ZONA.get(part)
        if tope is None or len(g) <= int(tope):
            conservar += list(g["id"])
        else:
            conservar += list(g.sort_values(["_turno", "_azar"])["id"].head(int(tope)))
    quedan = df[df["id"].isin(set(conservar))].reset_index(drop=True)
    print(f"  MAX_PARCHES_POR_ZONA = {MAX_PARCHES_POR_ZONA}: quedan {len(quedan)} "
          f"parches de {len(df)}.", flush=True)
    return quedan


def _ajustar_forma(arr: np.ndarray, forma: tuple[int, int]) -> np.ndarray:
    """Lleva una etiqueta a la rejilla del parche por vecino más próximo."""
    if arr.shape == forma:
        return arr
    fi = (np.arange(forma[0]) * arr.shape[0] / forma[0]).astype(int)
    ci = (np.arange(forma[1]) * arr.shape[1] / forma[1]).astype(int)
    return arr[np.ix_(fi, ci)]


COD_FASE = {"train": 0, "val": 1, "test": 2, "ignorar": 3, "buffer": 4}
_LUTS: dict | None = None


def tablas_de_bloques() -> dict:
    """zona -> vector de 65536 con la fase de cada número de bloque (bloques.csv)."""
    global _LUTS
    if _LUTS is None:
        if not BLOQUES_CSV or not Path(BLOQUES_CSV).exists():
            raise FileNotFoundError(
                f"MODO_PARTICION = 'bloques' necesita {BLOQUES_CSV} (lo escribe "
                "m2). Ajusta BLOQUES_CSV o MODO_PARTICION en benchmark_comun.py.")
        tabla = pd.read_csv(BLOQUES_CSV)
        _LUTS = {}
        for zona, g in tabla.groupby("zona"):
            lut = np.full(65536, COD_FASE["ignorar"], dtype=np.uint8)
            lut[g["bloque"].to_numpy(dtype=np.int64)] = \
                g["split"].map(COD_FASE).to_numpy(dtype=np.uint8)
            _LUTS[str(zona)] = lut
    return _LUTS


def _fase_del_parche(fila: dict, forma: tuple[int, int]):
    """(máscara de píxeles de la fase del parche, nº de bloque por píxel).

    Devuelve (None, None) si la partición no es por píxel.
    """
    if MODO_PARTICION != "bloques" or fila.get("particion") not in ("val", "test"):
        return None, None
    ruta = fila.get("meta", "")
    if not ruta or not os.path.exists(ruta):
        raise FileNotFoundError(
            f"Falta el .npz de meta del parche {fila['id']} ({ruta or 'sin ruta'}): "
            "sin su mapa de bloques no se sabe qué píxeles son de test.")
    with np.load(ruta) as z:
        ids = _ajustar_forma(np.asarray(z[CLAVE_BLOQUE_META]), forma)
    lut = tablas_de_bloques().get(str(fila["zona"]))
    if lut is None:
        raise KeyError(f"La zona {fila['zona']!r} no está en {BLOQUES_CSV}.")
    fase = lut[ids] == COD_FASE[fila["particion"]]
    return fase, np.where(fase, ids.astype(np.int32), -1)


def leer_parche(fila: dict, con_imagen: bool = True,
                tareas: tuple[str, ...] = ("mdsn", "mdt")) -> dict:
    """Lee un parche del dataset de m2 (junto con leer_manifest, lo único
    que conoce el formato en disco).

    Entrada: una fila del manifest normalizado (dict).
    Salida : dict con
        'imagen'  uint8 [H, W, 3] RGB (si con_imagen)
        'fase'    None, o bool [H, W] con los píxeles que pertenecen a la
                  partición del parche (MODO_PARTICION = "bloques")
        'mdsn'    None o dict(altura float32 [H, W] con NaN = sin etiqueta,
                              fiabilidad uint8 [H, W] o None,
                              bloque int32 [H, W] o None, -1 = fuera de la fase)
        'mdt'     ídem
    Con partición por bloques, la altura de los píxeles que NO son de la fase
    del parche se devuelve como NaN: así nada de lo que venga después puede
    evaluar un píxel de test con datos de entrenamiento, ni al revés.
    Si la etiqueta viene a otra resolución que el parche se replica por vecino
    más próximo.
    """
    salida: dict = {"id": fila["id"], "gsd": float(fila["gsd"])}
    forma = (TAM_PARCHE, TAM_PARCHE)
    if con_imagen:
        from PIL import Image
        with Image.open(fila["imagen"]) as im:
            salida["imagen"] = np.asarray(im.convert("RGB"))
        forma = salida["imagen"].shape[:2]
    fase, bloques = _fase_del_parche(fila, forma) if tareas else (None, None)
    salida["fase"] = fase
    for tarea in tareas:
        ruta = fila.get(f"etiqueta_{tarea}", "")
        if not ruta or not os.path.exists(ruta):
            salida[tarea] = None
            continue
        claves = CLAVES_NPZ[tarea]
        with np.load(ruta) as z:
            altura = _ajustar_forma(z[claves["altura"]].astype(np.float32), forma)
            fiab = (_ajustar_forma(np.asarray(z[claves["fiabilidad"]]), forma)
                    if claves["fiabilidad"] in z else None)
            bloque = (_ajustar_forma(np.asarray(z[claves["bloque"]]), forma)
                      if claves["bloque"] in z else None)
        if fase is not None:
            altura = np.where(fase, altura, np.nan).astype(np.float32)
            bloque = bloques
        salida[tarea] = {"altura": altura, "fiabilidad": fiab, "bloque": bloque}
    return salida


def mascara_valida(etiqueta: dict | None, tarea: str) -> np.ndarray | None:
    """Píxeles con etiqueta utilizable para evaluar."""
    if etiqueta is None:
        return None
    v = np.isfinite(etiqueta["altura"])
    minimo = FIABILIDAD_MIN.get(tarea, 0)
    if minimo > 0 and etiqueta["fiabilidad"] is not None:
        v &= etiqueta["fiabilidad"] >= minimo
    return v


def bloque_del_parche(etiqueta: dict | None) -> int:
    """Identificador de bloque dominante del parche (-1 si no hay)."""
    if etiqueta is None or etiqueta.get("bloque") is None:
        return -1
    b = np.asarray(etiqueta["bloque"]).astype(np.int64)
    b = b[b >= 0]                    # -1 = píxel fuera de la fase del parche
    if b.size == 0:
        return -1
    valores, cuentas = np.unique(b, return_counts=True)
    return int(valores[np.argmax(cuentas)])


def fraccion_sin_cobertura(valida: np.ndarray, gsd: float, lado_m: float = 5.0,
                           dominio: np.ndarray | None = None) -> float:
    """Fracción del parche en bloques grandes sin NINGÚN píxel válido.

    Un MDSn a 0,25 m tiene ~65 % de huecos aunque el LiDAR cubra todo, así que
    contar NaN no sirve. Un bloque de 5 m completamente vacío, en cambio, solo
    ocurre si falta el LAZ (o sobre agua). Con `dominio` (los píxeles de la
    fase del parche) solo cuentan los bloques que caen enteros dentro de él:
    lo que está fuera de la fase no es LiDAR que falte.
    """
    f = max(8, int(np.ceil(lado_m / gsd)))
    h, w = valida.shape[0] // f, valida.shape[1] // f
    if h == 0 or w == 0:
        return float(not valida.any())
    cuenta = valida[:h * f, :w * f].reshape(h, f, w, f).sum(axis=(1, 3))
    if dominio is None:
        return float((cuenta == 0).mean())
    dentro = dominio[:h * f, :w * f].reshape(h, f, w, f).sum(axis=(1, 3)) == f * f
    if not dentro.any():
        return 0.0
    return float((cuenta[dentro] == 0).mean())


def comprobar_fuga(df: pd.DataFrame) -> pd.DataFrame:
    """Parches de test que solapan espacialmente con train o val.

    Devuelve una tabla (id_test, id_otro, particion_otro); vacía si no hay
    solape o si faltan coordenadas. Con MODO_PARTICION = "bloques" no se
    comprueba: los parches solapan por diseño y la separación la garantizan,
    píxel a píxel, el mapa de bloques y bloques.csv (ver leer_parche).
    """
    if MODO_PARTICION == "bloques":
        return pd.DataFrame(columns=["id_test", "id_otro", "particion_otro"])
    if df["x"].isna().all() or df["y"].isna().all():
        return pd.DataFrame(columns=["id_test", "id_otro", "particion_otro"])
    lado = df["gsd"].to_numpy() * TAM_PARCHE
    x, y = df["x"].to_numpy(), df["y"].to_numpy()
    if COORDENADAS == "centro":
        x0, x1, y0, y1 = x - lado / 2, x + lado / 2, y - lado / 2, y + lado / 2
    elif COORDENADAS == "esquina_inf_izq":
        x0, x1, y0, y1 = x, x + lado, y, y + lado
    else:  # esquina_sup_izq: y decrece hacia abajo
        x0, x1, y0, y1 = x, x + lado, y - lado, y
    es_test = (df["particion"] == "test").to_numpy()
    otros = df["particion"].isin(["train", "val"]).to_numpy()
    it, io = np.where(es_test)[0], np.where(otros)[0]
    pares = []
    for i in it:
        if np.isnan(x0[i]):
            continue
        sol = ((x0[io] < x1[i] - 1e-6) & (x1[io] > x0[i] + 1e-6) &
               (y0[io] < y1[i] - 1e-6) & (y1[io] > y0[i] + 1e-6) &
               (df["zona"].to_numpy()[io] == df["zona"].to_numpy()[i]))
        for j in io[sol]:
            pares.append((df["id"].iloc[i], df["id"].iloc[j],
                          df["particion"].iloc[j]))
    return pd.DataFrame(pares, columns=["id_test", "id_otro", "particion_otro"])


# =============================================================================
# 4. CACHÉ DE PREDICCIONES
# =============================================================================


def dir_predicciones(modelo: str) -> Path:
    return dir_inferencia() / "predicciones" / modelo


def ruta_prediccion(modelo: str, id_parche: str) -> Path:
    return dir_predicciones(modelo) / f"{id_parche}.npz"


def guardar_prediccion(ruta: Path, pred: np.ndarray) -> None:
    """Guarda en float16 centrado en la mediana (el desplazamiento va aparte).

    Centrar evita perder resolución: float16 separa 0,06 unidades alrededor de
    80, pero milésimas alrededor de 0.
    """
    pred = np.asarray(pred, dtype=np.float32)
    pred = np.where(np.isfinite(pred), pred, np.nan)
    if np.isfinite(pred).any():
        desplazamiento = np.float32(np.nanmedian(pred))
    else:
        desplazamiento = np.float32(0.0)
    centrada = np.clip(pred - desplazamiento, -6.0e4, 6.0e4).astype(np.float16)
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    temporal = Path(str(ruta) + ".tmp.npz")
    (np.savez_compressed if COMPRIMIR_CACHE else np.savez)(
        temporal, p=centrada, o=desplazamiento)
    os.replace(temporal, ruta)   # escritura atómica: nunca queda a medias


def cargar_prediccion(ruta: Path) -> np.ndarray:
    with np.load(ruta) as z:
        return z["p"].astype(np.float32) + np.float32(z["o"])


def guardar_meta(modelo: str, meta: dict) -> None:
    d = dir_predicciones(modelo)
    d.mkdir(parents=True, exist_ok=True)
    (d / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                                 encoding="utf-8")


def modelos_en_cache() -> dict[str, dict]:
    """Modelos con predicciones guardadas: {nombre: meta}."""
    raiz = dir_inferencia() / "predicciones"
    encontrados = {}
    if not raiz.exists():
        return encontrados
    for d in sorted(p for p in raiz.iterdir() if p.is_dir()):
        f = d / "meta.json"
        if f.exists():
            encontrados[d.name] = json.loads(f.read_text(encoding="utf-8"))
    return encontrados


# =============================================================================
# 5. AJUSTES (ALINEACIÓN)
# =============================================================================


class Acumulador:
    """Sumas suficientes para un ajuste por mínimos cuadrados y ~ a·p + b.

    Permite calibrar sobre millones de píxeles sin guardarlos y sumar
    acumuladores de distintos parches, zonas o intervalos de GSD.
    """

    __slots__ = ("s",)

    def __init__(self, s=None) -> None:
        self.s = np.zeros(6, dtype=np.float64) if s is None else np.asarray(s, float)

    def agregar(self, p: np.ndarray, y: np.ndarray) -> None:
        p = p.astype(np.float64)
        y = y.astype(np.float64)
        self.s += (p.size, p.sum(), y.sum(), (p * p).sum(), (p * y).sum(),
                   (y * y).sum())

    def __add__(self, otro: "Acumulador") -> "Acumulador":
        return Acumulador(self.s + otro.s)

    @property
    def n(self) -> float:
        return self.s[0]

    def afin(self) -> tuple[float, float]:
        """(a, b) de y ~ a·p + b. Si p no varía, a = 0 y b = media de y."""
        n, sp, sy, spp, spy, _ = self.s
        if n < 2:
            return 0.0, 0.0
        var = spp - sp * sp / n
        if var <= 1e-12 * max(spp, 1e-30):
            return 0.0, sy / n
        a = (spy - sp * sy / n) / var
        return float(a), float((sy - a * sp) / n)

    def escala(self) -> float:
        """a de y ~ a·p (sin término independiente, para datos centrados)."""
        spp, spy = self.s[3], self.s[4]
        return float(spy / spp) if spp > 1e-30 else 0.0

    def ecm_afin(self) -> float:
        n, sp, sy, spp, spy, syy = self.s
        if n < 2:
            return np.inf
        a, b = self.afin()
        sse = syy - 2 * a * spy - 2 * b * sy + a * a * spp + 2 * a * b * sp + n * b * b
        return float(max(sse, 0.0) / n)

    def ecm_escala(self) -> float:
        n, _, _, spp, spy, syy = self.s
        if n < 1:
            return np.inf
        a = self.escala()
        return float(max(syy - 2 * a * spy + a * a * spp, 0.0) / n)


def ajuste_afin(p: np.ndarray, y: np.ndarray, no_negativo: bool = False):
    """Mínimos cuadrados y ~ a·p + b sobre vectores. Devuelve (a, b, recortada).

    Con `no_negativo`, una escala negativa (el modelo ordena al revés) se
    sustituye por a = 0, b = media: el modelo cae a la constante óptima.
    """
    ac = Acumulador()
    ac.agregar(p, y)
    a, b = ac.afin()
    if no_negativo and (a < 0 or not np.isfinite(a)):
        return 0.0, float(np.mean(y)) if y.size else 0.0, True
    return a, b, False


def ajuste_escala(p: np.ndarray, y: np.ndarray, no_negativo: bool = False):
    """Mínimos cuadrados y ~ a·p. Devuelve (a, recortada)."""
    ac = Acumulador()
    ac.agregar(p, y)
    a = ac.escala()
    if no_negativo and (a < 0 or not np.isfinite(a)):
        return 0.0, True
    return a, False


# =============================================================================
# 6. MORFOLOGÍA: separar "terreno" y "objetos" en una salida de profundidad
# =============================================================================


def ventana_en_px(ventana_m: float, gsd: float, lado: int = TAM_PARCHE) -> int:
    w = int(round(ventana_m / gsd))
    w = max(3, min(w, lado // 2))
    return w | 1   # impar


def _sin_nan(a: np.ndarray) -> np.ndarray:
    if np.isfinite(a).all():
        return a
    relleno = np.nanmedian(a) if np.isfinite(a).any() else 0.0
    return np.where(np.isfinite(a), a, relleno).astype(np.float32)


def apertura(s: np.ndarray, ventana_px: int) -> np.ndarray:
    """Apertura morfológica en gris: la envolvente inferior de la superficie."""
    return ndimage.grey_opening(_sin_nan(s), size=(ventana_px, ventana_px),
                                mode="nearest")


def top_hat(s: np.ndarray, ventana_px: int) -> np.ndarray:
    """Lo que sobresale de la envolvente inferior: estimación de 'objetos'."""
    s = _sin_nan(s)
    return s - apertura(s, ventana_px)


def envolvente_inferior(s: np.ndarray, ventana_px: int) -> np.ndarray:
    """Apertura suavizada: estimación de 'terreno'."""
    return ndimage.gaussian_filter(apertura(s, ventana_px),
                                   sigma=max(1.0, ventana_px / 4.0),
                                   mode="nearest")


# =============================================================================
# 7. PLANO DE MEJOR AJUSTE
# =============================================================================


def plano_ajustado(z: np.ndarray, valida: np.ndarray,
                   max_puntos: int = 40000) -> np.ndarray:
    """Plano de mínimos cuadrados a z en los píxeles válidos (toda la rejilla)."""
    h, w = z.shape
    yy, xx = np.mgrid[0:h, 0:w]
    xx = (xx / max(w - 1, 1) * 2 - 1).astype(np.float32)
    yy = (yy / max(h - 1, 1) * 2 - 1).astype(np.float32)
    idx = np.flatnonzero(valida)
    if idx.size < 3:
        return np.zeros_like(z, dtype=np.float32)
    if idx.size > max_puntos:
        idx = idx[:: idx.size // max_puntos + 1]
    A = np.stack([xx.ravel()[idx], yy.ravel()[idx], np.ones(idx.size)], axis=1)
    coef, *_ = np.linalg.lstsq(A.astype(np.float64),
                               z.ravel()[idx].astype(np.float64), rcond=None)
    return (coef[0] * xx + coef[1] * yy + coef[2]).astype(np.float32)


def fraccion_varianza_plano(z: np.ndarray) -> float:
    """Parte de la varianza de una salida explicada por un plano inclinado.

    Cerca de 1 delata a un modelo de perspectiva que interpreta la ortofoto
    como un suelo que se aleja.
    """
    v = np.isfinite(z)
    if v.sum() < 10:
        return np.nan
    total = float(np.var(z[v]))
    if total <= 1e-20:
        return np.nan
    resid = z - plano_ajustado(z, v)
    return float(1.0 - np.var(resid[v]) / total)


# =============================================================================
# 8. CELDAS, PENDIENTE Y DISTANCIAS
# =============================================================================


def agregar_celdas(arr: np.ndarray, valida: np.ndarray, f: int,
                   modo: str = "max", min_pix: int = 1) -> np.ndarray:
    """Agrega una rejilla a celdas de f x f píxeles usando solo los válidos.

    modo 'max' para superficies y MDSn (la etiqueta LiDAR ya es un máximo);
    'media' para terreno. Devuelve NaN donde la celda tiene menos de `min_pix`
    píxeles válidos.
    """
    if f <= 1:
        return np.where(valida, arr, np.nan).astype(np.float32)
    h, w = arr.shape[0] // f, arr.shape[1] // f
    a = arr[:h * f, :w * f].reshape(h, f, w, f)
    v = valida[:h * f, :w * f].reshape(h, f, w, f)
    # Reducir primero el eje contiguo (columnas del bloque) es bastante más
    # rápido que reducir los dos ejes a la vez.
    cuenta = v.sum(axis=3).sum(axis=1)
    if modo == "max":
        r = np.where(v, a, -np.inf).max(axis=3).max(axis=1)
    else:
        r = np.where(v, a, 0.0).sum(axis=3).sum(axis=1) / np.maximum(cuenta, 1)
    return np.where(cuenta >= min_pix, r, np.nan).astype(np.float32)


_K3 = np.ones((3, 3), dtype=np.float64)
_KX = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64) / 8.0
_KY = _KX.T.copy()


def pendiente_horn(z: np.ndarray, celda_m: float, min_validas: int = 7,
                   con_orientacion: bool = False):
    """Pendiente en grados con el operador de Horn 3x3.

    Las celdas sin dato se rellenan con la media de sus vecinas válidas solo
    para poder derivar; la pendiente se da por válida si la celda central tiene
    dato y al menos `min_validas` de las 9 de su entorno también.
    """
    valida = np.isfinite(z)
    z0 = np.where(valida, z, 0.0).astype(np.float64)
    suma = ndimage.correlate(z0, _K3, mode="nearest")
    cuenta = ndimage.correlate(valida.astype(np.float64), _K3, mode="nearest")
    relleno = np.where(valida, z0, np.where(cuenta > 0, suma / np.maximum(cuenta, 1), np.nan))
    dzdx = ndimage.correlate(relleno, _KX, mode="nearest") / celda_m
    dzdy = ndimage.correlate(relleno, _KY, mode="nearest") / celda_m
    pend = np.degrees(np.arctan(np.hypot(dzdx, dzdy)))
    ok = valida & (cuenta >= min_validas) & np.isfinite(pend)
    ok[0, :] = ok[-1, :] = False
    ok[:, 0] = ok[:, -1] = False
    pend = np.where(ok, pend, np.nan).astype(np.float32)
    if con_orientacion:
        orient = np.where(ok, np.degrees(np.arctan2(dzdy, dzdx)), np.nan)
        return pend, orient.astype(np.float32)
    return pend


def distancia_a(mascara: np.ndarray) -> np.ndarray:
    """Distancia (en celdas) de cada celda a la celda True más próxima.

    Con ella, dilatar una máscara un radio r es `distancia_a(m) <= r`, y una
    sola transformada sirve para todos los radios.
    """
    if not mascara.any():
        return np.full(mascara.shape, np.inf, dtype=np.float32)
    return ndimage.distance_transform_edt(~mascara).astype(np.float32)


# =============================================================================
# 9. ESTADÍSTICA
# =============================================================================


def spearman(a: np.ndarray, b: np.ndarray, max_n: int = 20000,
             semilla: int = 0) -> float:
    """Correlación de rangos entre dos vectores (submuestreada)."""
    from scipy.stats import rankdata
    n = a.size
    if n < 10:
        return np.nan
    if n > max_n:
        idx = np.random.default_rng(semilla).choice(n, max_n, replace=False)
        a, b = a[idx], b[idx]
    ra, rb = rankdata(a), rankdata(b)
    sa, sb = ra.std(), rb.std()
    if sa < 1e-12 or sb < 1e-12:
        return np.nan
    return float(np.mean((ra - ra.mean()) * (rb - rb.mean())) / (sa * sb))


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 10:
        return np.nan
    sa, sb = a.std(), b.std()
    if sa < 1e-12 or sb < 1e-12:
        return np.nan
    return float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb))


class Reloj:
    """Progreso por consola sin dependencias externas."""

    def __init__(self, total: int, etiqueta: str, cada_s: float = 10.0) -> None:
        self.total, self.etiqueta, self.cada = max(total, 1), etiqueta, cada_s
        self.t0 = self.ultimo = time.time()

    def paso(self, hechos: int) -> None:
        ahora = time.time()
        if ahora - self.ultimo < self.cada and hechos < self.total:
            return
        self.ultimo = ahora
        dt = ahora - self.t0
        resto = dt / max(hechos, 1) * (self.total - hechos)
        print(f"    {self.etiqueta}: {hechos}/{self.total} "
              f"({100 * hechos / self.total:.0f} %), "
              f"transcurrido {dt / 60:.1f} min, restante ~{resto / 60:.1f} min",
              flush=True)

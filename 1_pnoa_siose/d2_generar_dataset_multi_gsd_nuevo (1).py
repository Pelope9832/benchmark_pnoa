"""
Generador de dataset multi-GSD (imagen PNOA + etiqueta blanda SIOSE AR)
=========================================================================

Para cada zona (PNOA .tif + SIOSE AR .gpkg/.zip), genera N_PATCHES_PER_COMBINATION
parches de PATCH_PX x PATCH_PX PÍXELES FIJOS (por defecto 600x600) a varios GSD
(0.25 a 2.0 m/px por defecto). El número de píxeles del parche es
constante; lo que cambia con el GSD es el área real cubierta en metros
(p.ej. a 2 m/px, 600 px = 1200x1200 m; a 0.25 m/px, 600 px = 150x150 m).

Muestreo: los parches se ubican por MUESTREO ALEATORIO dentro de la
extensión del vuelo PNOA (no se recorre la zona en rejilla exhaustiva).
Se fija el MISMO número de parches por combinación (zona, GSD), para
que ninguna zona ni ningún GSD queden sobre- o sub-representados en el
dataset por el mero hecho de tener más o menos superficie o parches
posibles. Un parche se descarta y se vuelve a intentar si cae mayormente
en nodata de la imagen o fuera de la extensión de datos SIOSE (ver
min_valid_fraction / min_label_coverage); hay un límite de intentos por
combinación para no colgarse si una zona no tiene suficiente área válida.

Para cada parche produce:
  - la imagen PNOA (RGB) remuestreada al GSD objetivo, guardada en JPEG
    (formato configurable) — deliberadamente sin georreferencia embebida,
    para no arrastrar el peso de un GeoTIFF en un dataset de fine-tuning;
    los bounds de cada parche quedan en el manifest.csv por si los
    necesitas.
  - una etiqueta "blanda": array (H, W, N_CLASES) float32 con la
    fracción [0-1] de cada clase objetivo en cada píxel de salida,
    incluyendo una clase "Fondo / desconocido" (análoga al `background`
    de LoveDA) que absorbe tanto el código SIOSE 999-Desconocido como
    cualquier resto sin mapear.

Solape de polígonos en un mismo píxel de salida:
    A GSD grueso (p.ej. 2 m/px) un píxel de salida puede pisar varios
    polígonos SIOSE con composiciones distintas. Para aproximar la
    media ponderada por área de solape sin pagar el coste de una
    superposición geométrica exacta polígono-a-polígono, cada parche
    se rasteriza primero a una resolución `supersample_factor` veces
    más fina (raster de IDs de polígono), se sustituye cada subpíxel
    por el vector de composición de "su" polígono, y se promedia en
    bloques de supersample_factor x supersample_factor para obtener
    el píxel de salida. Cuanto mayor `supersample_factor`, más se
    aproxima al área de solape real (por defecto 4x; sube a 8x si vas
    a trabajar mucho a 1-2 m/px y te preocupa la precisión en bordes
    de polígono).

Requisitos:
    pip install rasterio geopandas fiona shapely numpy pandas pillow --break-system-packages
"""

from __future__ import annotations

import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

import fiona
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio import Affine
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.windows import from_bounds
from shapely.geometry import box


# ============================================================================
# 1. CLASES OBJETIVO Y MAPEO DESDE CÓDIGOS SIOSE AR
#
# Fuente del listado de códigos: IGN/CNIG, "SIOSE AR — Tablas de Usos,
# Coberturas y Atributos v1.0" (24/03/2022),
# https://www.siose.es/documents/d/guest/tablas_coberturas_usos_atributos
#
# Si al ejecutar el script para alguna zona/año aparecen "códigos SIOSE
# sin mapear" en consola, puede deberse a una edición SIOSE distinta
# (2017 vs 2020) con algún código no presente en esta tabla — revísalo.
# ============================================================================

CLASS_COLORS = {
    "Arbolado denso":                        (27, 94, 32),
    "Arbolado disperso / matorral arbolado":  (102, 187, 106),
    "Herbáceo / pastizal":                    (212, 225, 87),
    "Cultivo agrícola":                       (249, 168, 37),
    "Suelo desnudo / árido":                  (188, 170, 164),
    "Agua":                                   (25, 118, 210),
    "Edificación / infraestructura":          (117, 117, 117),
    "Carretera / camino":                     (33, 33, 33),
    "Fondo / desconocido":                    (255, 255, 255),  # análogo a "background" de LoveDA
}
TARGET_CLASSES = list(CLASS_COLORS.keys())
BACKGROUND_CLASS = "Fondo / desconocido"
BACKGROUND_INDEX = TARGET_CLASSES.index(BACKGROUND_CLASS)

SIOSE_TO_TARGET: dict[int, str] = {
    # --- Arbolado denso ---
    310: "Arbolado denso",  # Arbolado
    312: "Arbolado denso",  # Frondosas caducifolias
    313: "Arbolado denso",  # Frondosas perennifolias
    316: "Arbolado denso",  # Coníferas

    # --- Arbolado disperso / matorral arbolado ---
    320: "Arbolado disperso / matorral arbolado",  # Matorral
    301: "Arbolado disperso / matorral arbolado",  # Pastizal-matorral
    302: "Arbolado disperso / matorral arbolado",  # Pasto arbolado

    # --- Herbáceo / pastizal ---
    290: "Herbáceo / pastizal",  # Prados
    300: "Herbáceo / pastizal",  # Pastizal

    # --- Cultivo agrícola ---
    200: "Cultivo agrícola",  # Cultivos
    210: "Cultivo agrícola",  # Cultivos herbáceos
    222: "Cultivo agrícola",  # Frutales cítricos
    223: "Cultivo agrícola",  # Frutales no cítricos
    224: "Cultivo agrícola",  # Frutos secos
    231: "Cultivo agrícola",  # Viñedo
    232: "Cultivo agrícola",  # Olivar
    241: "Cultivo agrícola",  # Otros cultivos permanentes
    251: "Cultivo agrícola",  # Viñedo-olivar
    252: "Cultivo agrícola",  # Viñedo-frutal
    253: "Cultivo agrícola",  # Frutos secos y viñedo
    254: "Cultivo agrícola",  # Asociación cítricos-viñedo
    255: "Cultivo agrícola",  # Frutos secos y olivar
    256: "Cultivo agrícola",  # Olivar-frutal
    257: "Cultivo agrícola",  # Asociación olivar-cítricos
    258: "Cultivo agrícola",  # Asociación cítricos-frutales
    259: "Cultivo agrícola",  # Asociación cítricos-frutales de cáscara
    260: "Cultivo agrícola",  # Asociación frutales-frutales de cáscara
    280: "Cultivo agrícola",  # Huerta

    # --- Suelo desnudo / árido ---
    121: "Suelo desnudo / árido",  # Suelo no edificado
    122: "Suelo desnudo / árido",  # Zona abierta
    132: "Suelo desnudo / árido",  # Zonas de extracción
    133: "Suelo desnudo / árido",  # Zonas de vertido
    330: "Suelo desnudo / árido",  # Terrenos con escasa o nula vegetación
    331: "Suelo desnudo / árido",  # Playas, dunas y arenales
    335: "Suelo desnudo / árido",  # Glaciares y nieves permanentes (revisar si aplica a tu zona)
    351: "Suelo desnudo / árido",  # Acantilados marinos
    354: "Suelo desnudo / árido",  # Coladas lávicas

    # --- Agua ---
    105: "Agua",  # Piscina (revisar: quizás prefieras excluirla o meterla en edificación)
    106: "Agua",  # Balsas y estanques
    400: "Agua",  # Coberturas húmedas
    412: "Agua",  # Turberas
    421: "Agua",  # Marismas
    423: "Agua",  # Salinas
    500: "Agua",  # Coberturas de agua
    511: "Agua",  # Cursos de agua
    513: "Agua",  # Lagos y lagunas
    514: "Agua",  # Embalses
    515: "Agua",  # Canales
    522: "Agua",  # Estuarios
    523: "Agua",  # Mares y océanos

    # --- Edificación / infraestructura ---
    101: "Edificación / infraestructura",  # Edificación
    102: "Edificación / infraestructura",  # Zona verde artificial y arbolado urbano (revisar: es vegetación, pero artificial/urbana)
    104: "Edificación / infraestructura",  # Zonas pavimentadas o selladas
    111: "Edificación / infraestructura",  # Otras construcciones
    112: "Edificación / infraestructura",  # Construcción deportiva

    # --- Carretera / camino ---
    140: "Carretera / camino",  # Red de transporte terrestre sin catalogar
    141: "Carretera / camino",  # Autopistas y autovías
    142: "Carretera / camino",  # Carreteras
    143: "Carretera / camino",  # Vías urbanas
    144: "Carretera / camino",  # Caminos y sendas
    145: "Carretera / camino",  # Vías de ferrocarril

    # --- Fondo / desconocido ---
    999: BACKGROUND_CLASS,  # Desconocido
}


# ============================================================================
# 2. CARGA DE LA COMPOSICIÓN SIOSE AR POR POLÍGONO
# ============================================================================

def resolve_gpkg(path: Path) -> Path:
    """Acepta ruta a un .gpkg directamente, o a un .zip que lo contiene
    (lo extrae solo si aún no está extraído)."""
    path = Path(path)
    if path.suffix.lower() == ".gpkg":
        return path
    if path.suffix.lower() == ".zip":
        extract_dir = path.with_suffix("")
        gpkg_files = list(extract_dir.rglob("*.gpkg")) if extract_dir.exists() else []
        if not gpkg_files:
            extract_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(path) as zf:
                zf.extractall(extract_dir)
            gpkg_files = list(extract_dir.rglob("*.gpkg"))
        assert gpkg_files, f"No se encontró ningún .gpkg dentro de {path}"
        return gpkg_files[0]
    raise ValueError(f"Ruta no reconocida como .gpkg ni .zip: {path}")


def build_composition_gdf(
    siose_source: Path,
    target_crs=None,
    bbox: Optional[tuple[float, float, float, float]] = None,
    siose_to_target: dict = SIOSE_TO_TARGET,
    target_classes: list = TARGET_CLASSES,
    verbose: bool = True,
) -> gpd.GeoDataFrame:
    """Lee el GeoPackage SIOSE AR y devuelve un GeoDataFrame con una
    columna por clase objetivo (0-100, % de esa clase en el polígono).

    Cualquier código SIOSE no presente en `siose_to_target` se avisa por
    consola (no debería pasar con la tabla v1.0 completa, salvo cambios
    de edición) y NO se descarta: en `rasterize_label_patch` el resto
    hasta 100% de cada polígono se asigna automáticamente a la clase
    "Fondo / desconocido" para que la composición siempre sume 1.

    bbox, si se da, se usa para leer solo los polígonos relevantes
    (importante: algunos .gpkg de este dataset pesan varios GB).
    """
    gpkg_path = resolve_gpkg(siose_source)
    layers = fiona.listlayers(gpkg_path)
    layer_poligonos = next(l for l in layers if "POLIGONO" in l.upper())
    layer_valores = next(l for l in layers if "VALOR" in l.upper())

    filtro = bbox
    if bbox is not None and target_crs is not None:
        filtro = gpd.GeoSeries([box(*bbox)], crs=target_crs)  # geopandas lo pasa al CRS del GPKG
    gdf_poligonos = gpd.read_file(gpkg_path, layer=layer_poligonos, bbox=filtro)
    df_valores = gpd.read_file(gpkg_path, layer=layer_valores)

    col_id, col_cod, col_pct = "ID_POLYGON", "ID_COBERTURA", "SUPERF_POR"

    df = df_valores[[col_id, col_cod, col_pct]].copy()
    df["clase_objetivo"] = df[col_cod].map(siose_to_target)

    no_mapeados = df[df["clase_objetivo"].isna()]
    if verbose and len(no_mapeados):
        print(f"[{gpkg_path.name}] ⚠️ códigos SIOSE sin mapear (irán a '{BACKGROUND_CLASS}'):")
        print(no_mapeados[col_cod].value_counts().to_string())

    composicion = (
        df.dropna(subset=["clase_objetivo"])
        .groupby([col_id, "clase_objetivo"])[col_pct]
        .sum()
        .unstack(fill_value=0)
        .reindex(columns=target_classes, fill_value=0)
    )

    gdf = gdf_poligonos.merge(composicion.reset_index(), on=col_id, how="left")
    gdf[target_classes] = gdf[target_classes].fillna(0.0)

    if target_crs is not None and gdf.crs != target_crs:
        gdf = gdf.to_crs(target_crs)

    # índice espacial precalculado (acelera mucho las consultas por parche)
    _ = gdf.sindex
    return gdf


# ============================================================================
# 3. EXTRACCIÓN DE UN PARCHE: IMAGEN + ETIQUETA BLANDA
# ============================================================================

def sample_patch_bounds(
    bounds: tuple[float, float, float, float], patch_size_m: float, rng: np.random.Generator
) -> tuple[float, float, float, float]:
    """Elige un origen (minx, miny) al azar dentro de `bounds` de forma que
    el parche de patch_size_m x patch_size_m quepa entero dentro de la
    extensión del raster."""
    minx, miny, maxx, maxy = bounds
    x0 = rng.uniform(minx, max(minx, maxx - patch_size_m))
    y0 = rng.uniform(miny, max(miny, maxy - patch_size_m))
    return (float(x0), float(y0), float(x0 + patch_size_m), float(y0 + patch_size_m))


def read_image_patch(src: rasterio.DatasetReader, patch_bounds, patch_px: int) -> np.ndarray:
    """Lee (y remuestrea) la ventana correspondiente al parche, devuelve HWC uint8.
    patch_px es fijo; el área real leída depende del GSD objetivo (ver cabecera)."""
    minx, miny, maxx, maxy = patch_bounds
    window = from_bounds(minx, miny, maxx, maxy, transform=src.transform)
    bands = [1, 2, 3] if src.count >= 3 else [1]
    img = src.read(
        bands,
        window=window,
        out_shape=(len(bands), patch_px, patch_px),
        resampling=Resampling.average,  # correcto para downsampling (evita aliasing)
        boundless=True,
        fill_value=0,
    )
    return np.moveaxis(img, 0, -1)


def nodata_fraction(img: np.ndarray, nodata_value: int = 0) -> float:
    if img.ndim == 3:
        mask = np.all(img == nodata_value, axis=-1)
    else:
        mask = img == nodata_value
    return float(mask.mean())


def rasterize_label_patch(
    gdf_comp: gpd.GeoDataFrame,
    patch_bounds,
    gsd: float,
    patch_px: int,
    target_classes: list = TARGET_CLASSES,
    supersample_factor: int = 4,
) -> tuple[np.ndarray, float]:
    """Devuelve (label, coverage).

    label: (H, W, N_CLASES) float32, fracción de cada clase por píxel de
    salida. Cuando un píxel solapa varios polígonos SIOSE, se aproxima la
    media ponderada por área de solape mediante super-muestreo (ver
    docstring del módulo) en vez de asignar el polígono "ganador".

    coverage: fracción de píxeles del parche que caen dentro de ALGÚN
    polígono SIOSE (útil para descartar parches fuera de la extensión de
    datos SIOSE, p.ej. bordes de la zona volada).
    """
    minx, miny, maxx, maxy = patch_bounds
    n_classes = len(target_classes)

    aoi_geom = box(minx, miny, maxx, maxy)
    idx = list(gdf_comp.sindex.query(aoi_geom, predicate="intersects"))

    if not idx:
        label = np.zeros((patch_px, patch_px, n_classes), dtype=np.float32)
        label[:, :, BACKGROUND_INDEX] = 1.0
        return label, 0.0

    sub = gdf_comp.iloc[idx].reset_index(drop=True)

    fine_res = gsd / supersample_factor
    fine_w = patch_px * supersample_factor
    fine_h = patch_px * supersample_factor
    transform_fine = Affine(fine_res, 0, minx, 0, -fine_res, maxy)

    # id 0 = ningún polígono (fondo); id i+1 = fila i de `sub`
    shapes = [(geom, i + 1) for i, geom in enumerate(sub.geometry)]
    id_fine = rasterize(
        shapes, out_shape=(fine_h, fine_w), transform=transform_fine,
        fill=0, dtype="int32",
    )

    # Tabla de consulta id -> vector de composición (0-1), normalizada
    # para que el resto no mapeado dentro del polígono vaya a "Fondo/desconocido".
    lookup = np.zeros((len(sub) + 1, n_classes), dtype=np.float32)
    lookup[0, BACKGROUND_INDEX] = 1.0
    comp = sub[target_classes].to_numpy(dtype=np.float32) / 100.0
    residual = np.clip(1.0 - comp.sum(axis=1), 0.0, 1.0)
    comp[:, BACKGROUND_INDEX] += residual
    lookup[1:] = comp

    label_fine = lookup[id_fine]  # (fine_h, fine_w, n_classes)
    label = label_fine.reshape(
        patch_px, supersample_factor, patch_px, supersample_factor, n_classes
    ).mean(axis=(1, 3))

    coverage = float((id_fine > 0).mean())
    return label.astype(np.float32), coverage


def save_image_patch(
    path: Path, img: np.ndarray, crs, minx: float, maxy: float, gsd: float, fmt: str,
    jpeg_quality: int = 90,
):
    """Guarda el parche de imagen. 'jpg'/'png' no llevan georreferencia
    embebida (deliberado, para aligerar el dataset de entrenamiento) —
    los bounds del parche quedan en el manifest.csv. Usa 'tif' solo si
    necesitas abrir los parches en un SIG."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "tif":
        transform = Affine(gsd, 0, minx, 0, -gsd, maxy)
        profile = {
            "driver": "GTiff", "height": img.shape[0], "width": img.shape[1],
            "count": img.shape[2], "dtype": img.dtype, "crs": crs,
            "transform": transform, "compress": "deflate",
        }
        with rasterio.open(path, "w", **profile) as dst:
            for b in range(img.shape[2]):
                dst.write(img[:, :, b], b + 1)
    elif fmt == "jpg":
        from PIL import Image
        arr = img[:, :, :3] if img.shape[2] > 3 else img  # jpg no admite >3 canales
        Image.fromarray(arr.astype(np.uint8)).save(path, format="JPEG", quality=jpeg_quality)
    elif fmt == "png":
        from PIL import Image
        Image.fromarray(img.astype(np.uint8)).save(path)
    else:
        raise ValueError(f"Formato de imagen no soportado: {fmt}")


# ============================================================================
# 4. CONFIGURACIÓN Y BUCLE PRINCIPAL
# ============================================================================

@dataclass
class SampleConfig:
    """Une explícitamente UN vuelo PNOA con LA edición SIOSE AR que le
    corresponde. No confíes en que el script "adivine" el emparejamiento:
    cada entrada de SAMPLES debe fijarlo a mano según tu tabla zona/año."""
    zone: str              # nombre corto de la zona, p.ej. "3_selva_irati"
    pnoa_year: int         # año del vuelo PNOA
    pnoa_tif: Path
    siose_source: Path     # .gpkg o .zip que lo contiene
    siose_edition_year: int  # año de la EDICIÓN SIOSE AR usada (puede != pnoa_year)
    native_gsd: float      # 0.25 o 0.5 (resolución nativa de ESTE .tif)


@dataclass
class GenerationConfig:
    output_dir: Path
    target_gsds: list = field(default_factory=lambda: [0.25, 0.5, 1.0, 2.0])
    patch_px: int = 600             # píxeles fijos por parche (el área real varía con el GSD)
    n_patches_per_combination: int = 200   # nº de parches a guardar por cada (zona, GSD) — igual para todas
    max_attempts_per_combination: int = 5000  # tope de intentos antes de rendirse (evita bucles infinitos)
    min_valid_fraction: float = 0.9   # mín. fracción de píxeles de IMAGEN no-nodata
    min_label_coverage: float = 0.5   # mín. fracción de píxeles dentro de algún polígono SIOSE
    image_format: str = "jpg"       # "jpg" (ligero, sin georref.), "png" o "tif" (georreferenciado)
    jpeg_quality: int = 90
    supersample_factor: int = 4     # finura del super-muestreo para el solape ponderado por área
    random_seed: int = 42


def generate_dataset_for_sample(sample: SampleConfig, cfg: GenerationConfig, seed_offset: int = 0) -> pd.DataFrame:
    manifest_rows = []
    rng = np.random.default_rng(cfg.random_seed + seed_offset)

    with rasterio.open(sample.pnoa_tif) as src:
        raster_bounds = (src.bounds.left, src.bounds.bottom, src.bounds.right, src.bounds.top)
        gdf_comp = build_composition_gdf(sample.siose_source, target_crs=src.crs, bbox=raster_bounds)

        for gsd in cfg.target_gsds:
            if gsd < sample.native_gsd - 1e-9:
                print(f"[{sample.zone} {sample.pnoa_year}] omito gsd={gsd} (< nativo {sample.native_gsd})")
                continue

            patch_size_m = cfg.patch_px * gsd
            out_dir = cfg.output_dir / sample.zone / f"{sample.pnoa_year}_gsd{gsd}"
            n_saved = 0
            n_attempts = 0

            while n_saved < cfg.n_patches_per_combination and n_attempts < cfg.max_attempts_per_combination:
                n_attempts += 1
                minx, miny, maxx, maxy = sample_patch_bounds(raster_bounds, patch_size_m, rng)

                img = read_image_patch(src, (minx, miny, maxx, maxy), cfg.patch_px)
                nd_frac = nodata_fraction(img)
                if nd_frac > (1 - cfg.min_valid_fraction):
                    continue

                label, coverage = rasterize_label_patch(
                    gdf_comp, (minx, miny, maxx, maxy), gsd, cfg.patch_px,
                    supersample_factor=cfg.supersample_factor,
                )
                if coverage < cfg.min_label_coverage:
                    continue

                patch_id = f"{sample.zone}_{sample.pnoa_year}_gsd{gsd}_{int(minx)}_{int(miny)}"
                img_path = out_dir / "images" / f"{patch_id}.{cfg.image_format}"
                lbl_path = out_dir / "labels" / f"{patch_id}.npy"

                save_image_patch(img_path, img, src.crs, minx, maxy, gsd, cfg.image_format, cfg.jpeg_quality)
                lbl_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(lbl_path, label)

                manifest_rows.append({
                    "zone": sample.zone,
                    "pnoa_year": sample.pnoa_year,
                    "siose_edition_year": sample.siose_edition_year,
                    "gsd": gsd,
                    "native_gsd": sample.native_gsd,
                    "is_native_gsd": bool(abs(gsd - sample.native_gsd) < 1e-9),
                    "minx": minx, "miny": miny, "maxx": maxx, "maxy": maxy,
                    "patch_px": cfg.patch_px,
                    "img_path": str(img_path), "lbl_path": str(lbl_path),
                    "nodata_frac": nd_frac, "siose_coverage": coverage,
                })
                n_saved += 1

            if n_saved < cfg.n_patches_per_combination:
                print(f"[{sample.zone} {sample.pnoa_year}] gsd={gsd}: ⚠️ solo {n_saved}/{cfg.n_patches_per_combination} "
                      f"parches válidos tras {n_attempts} intentos (zona con poca área válida a este GSD)")
            else:
                print(f"[{sample.zone} {sample.pnoa_year}] gsd={gsd}: {n_saved} parches guardados en {out_dir} "
                      f"({n_attempts} intentos)")

    return pd.DataFrame(manifest_rows)


def main():
    BASE = Path("/home/jovyan/A10_benchmark_depth/PNOAs") #Path("./zonas")  # <- ajusta a tu ruta local

    # --------------------------------------------------------------------
    # Tabla de emparejamiento PNOA <-> edición SIOSE AR (tal como se
    # discutió): 0.25 m normalmente con la edición SIOSE más reciente
    # disponible para esa zona, 0.5 m con la edición SIOSE anterior;
    # salvo Cazorla / Tabernas / Doñana / Sierra Nevada, donde ambas
    # resoluciones PNOA van contra SIOSE 2017 (no hay edición 2020).
    #
    #   Zona                          PNOA (año, gsd)        SIOSE AR
    #   1. La Marañosa (Madrid)       2020, 0.25             2020
    #   2. Valsaín (Segovia)          2020, 0.25             2020
    #   3. Selva de Irati (Navarra)   2020, 0.25             2020
    #                                 2014, 0.50             2017
    #   4. Monfragüe (Cáceres)        2019, 0.25             2020
    #                                 2012, 0.50             2017
    #   5. Sierra de Cazorla (Jaén)   2019, 0.25             2017
    #                                 2016, 0.50             2017
    #   6. Los Monegros (Zaragoza)    2021, 0.25             2020
    #                                 2015, 0.50             2017
    #   7. Desierto de Tabernas       2019, 0.25             2017
    #                                 2016, 0.50             2017
    #   8. Tablas de Daimiel          2021, 0.25             2020
    #                                 2015, 0.50             2017
    #   9. Doñana (Huelva)            2016, 0.25             2017
    #                                 2013, 0.50             2017
    #   A. Sierra Nevada (Granada)    2019, 0.25             2017
    #                                 2016, 0.50             2017
    #
    # Rellena SAMPLES siguiendo exactamente esta tabla (nombres de
    # fichero reales según tu estructura de carpetas).
    # --------------------------------------------------------------------
    SAMPLES = [
        SampleConfig(
            zone="1_maranosa", pnoa_year=2020,
            pnoa_tif=BASE / "1. La Marañosa (Madrid)" / "PNOA_ANUAL_2020_OF_ETRS89_HU30_h25_0582-2.tif",
            siose_source=BASE / "1. La Marañosa (Madrid)" / "SAR2020_28_MADRID_GPKG.zip",
            siose_edition_year=2020, native_gsd=0.25,
        ),
        SampleConfig(
            zone="3_selva_irati", pnoa_year=2020,
            pnoa_tif=BASE / "3. Selva de Irati (Navarra)" / "PNOA_ANUAL_2020_OF_ETRS89_HU30_h25_0117-1.tif",
            siose_source=BASE / "3. Selva de Irati (Navarra)" / "SAR2020_31_NAVARRA_GPKG.zip",
            siose_edition_year=2020, native_gsd=0.25,
        ),
        SampleConfig(
            zone="3_selva_irati", pnoa_year=2014,
            pnoa_tif=BASE / "3. Selva de Irati (Navarra)" / "PNOA_ANUAL_2014_OF_ETRS89_HU30_h25_0117-1.tif",
            siose_source=BASE / "3. Selva de Irati (Navarra)" / "SAR2017_31_Navarra_GPKG.zip",
            siose_edition_year=2017, native_gsd=0.50,
        ),
        SampleConfig(
            zone="2_valsain", pnoa_year=2020,
            pnoa_tif=BASE / "2. Valsaín (Segovia)" / "PNOA_ANUAL_2020_OF_ETRS89_HU30_h25_0483-4.tif",
            siose_source=BASE / "2. Valsaín (Segovia)" / "SAR2020_40_SEGOVIA_GPKG.zip",
            siose_edition_year=2020, native_gsd=0.25,
        ),
        SampleConfig(
            zone="4_monfrague", pnoa_year=2019,
            pnoa_tif=BASE / "4. Monfragüe (Cáceres)" / "PNOA_ANUAL_2019_OF_ETRS89_HU30_h25_0623-4.tif",
            siose_source=BASE / "4. Monfragüe (Cáceres)" / "SAR2020_10_CACERES_GPKG.zip",
            siose_edition_year=2020, native_gsd=0.25,
        ),
        SampleConfig(
            zone="4_monfrague", pnoa_year=2012,
            pnoa_tif=BASE / "4. Monfragüe (Cáceres)" / "PNOA_ANUAL_2012_OF_ETRS89_HU30_h25_0623-4.tif",
            siose_source=BASE / "4. Monfragüe (Cáceres)" / "SAR2017_10_Caceres_GPKG.zip",
            siose_edition_year=2017, native_gsd=0.50,
        ),
        SampleConfig(
            zone="5_sierra_cazorla", pnoa_year=2019,
            pnoa_tif=BASE / "5. Sierra de Cazorla (Jaén)" / "PNOA_ANUAL_2019_OF_ETRS89_HU30_h25_0928-2.tif",
            siose_source=BASE / "5. Sierra de Cazorla (Jaén)" / "SAR2017_23_Jaen_GPKG.zip",
            siose_edition_year=2017, native_gsd=0.25,
        ),
        SampleConfig(
            zone="5_sierra_cazorla", pnoa_year=2016,
            pnoa_tif=BASE / "5. Sierra de Cazorla (Jaén)" / "PNOA_ANUAL_2016_OF_ETRS89_HU30_h25_0928-2.tif",
            siose_source=BASE / "5. Sierra de Cazorla (Jaén)" / "SAR2017_23_Jaen_GPKG.zip",
            siose_edition_year=2017, native_gsd=0.50,
        ),
        SampleConfig(
            zone="6_monegros", pnoa_year=2021,
            pnoa_tif=BASE / "6. Los Monegros (Zaragoza)" / "PNOA_ANUAL_2021_OF_ETRS89_HU30_h25_0386-3.tif",
            siose_source=BASE / "6. Los Monegros (Zaragoza)" / "SAR2020_22_HUESCA_GPKG.zip",
            siose_edition_year=2020, native_gsd=0.25,
        ),
        SampleConfig(
            zone="6_monegros", pnoa_year=2015,
            pnoa_tif=BASE / "6. Los Monegros (Zaragoza)" / "PNOA_ANUAL_2015_OF_ETRS89_HU30_h25_0386-3.tif",
            siose_source=BASE / "6. Los Monegros (Zaragoza)" / "SAR2017_22_HUESCA_GPKG.zip",
            siose_edition_year=2017, native_gsd=0.50,
        ),
        SampleConfig(
            zone="7_desierto_tabernas", pnoa_year=2019,
            pnoa_tif=BASE / "7. Desierto de Tabernas (Almería)" / "PNOA_ANUAL_2019_OF_ETRS89_HU30_h25_1030-1.tif",
            siose_source=BASE / "7. Desierto de Tabernas (Almería)" / "SAR2017_04_Almeria_GPKG.zip",
            siose_edition_year=2017, native_gsd=0.25,
        ),
        SampleConfig(
            zone="7_desierto_tabernas", pnoa_year=2016,
            pnoa_tif=BASE / "7. Desierto de Tabernas (Almería)" / "PNOA_ANUAL_2016_OF_ETRS89_HU30_h25_1030-1.tif",
            siose_source=BASE / "7. Desierto de Tabernas (Almería)" / "SAR2017_04_Almeria_GPKG.zip",
            siose_edition_year=2017, native_gsd=0.50,
        ),
        SampleConfig(
            zone="8_tablas_daimiel", pnoa_year=2021,
            pnoa_tif=BASE / "8. Tablas de Daimiel (Ciudad Real)" / "PNOA_ANUAL_2021_OF_ETRS89_HU30_h25_0760-2.tif",
            siose_source=BASE / "8. Tablas de Daimiel (Ciudad Real)" / "SAR2020_13_CREAL_GPKG.zip",
            siose_edition_year=2020, native_gsd=0.25,
        ),
        SampleConfig(
            zone="8_tablas_daimiel", pnoa_year=2015,
            pnoa_tif=BASE / "8. Tablas de Daimiel (Ciudad Real)" / "PNOA_ANUAL_2015_OF_ETRS89_HU30_h25_0760-2.tif",
            siose_source=BASE / "8. Tablas de Daimiel (Ciudad Real)" / "SAR2017_13_CREAL_GPKG.zip",
            siose_edition_year=2017, native_gsd=0.50,
        ),
        SampleConfig(
            zone="9_donana", pnoa_year=2016,
            pnoa_tif=BASE / "9. Donana (Huelva)" / "PNOA_ANUAL_2016_OF_ETRS89_HU29_h25_1033-1.tif",
            siose_source=BASE / "9. Donana (Huelva)" / "SAR2017_21_Huelva_GPKG.zip",
            siose_edition_year=2017, native_gsd=0.25,
        ),
        SampleConfig(
            zone="9_donana", pnoa_year=2013,
            pnoa_tif=BASE / "9. Donana (Huelva)" / "PNOA_ANUAL_2013_OF_ETRS89_HU29_h25_1033-1.tif",
            siose_source=BASE / "9. Donana (Huelva)" / "SAR2017_21_Huelva_GPKG.zip",
            siose_edition_year=2017, native_gsd=0.50,
        ),
        SampleConfig(
            zone="A_sierra_nevada", pnoa_year=2019,
            pnoa_tif=BASE / "A. Sierra Nevada (Granada)" / "PNOA_ANUAL_2019_OF_ETRS89_HU30_h25_1027-1.tif",
            siose_source=BASE / "A. Sierra Nevada (Granada)" / "SAR2017_18_Granada_GPKG.zip",
            siose_edition_year=2017, native_gsd=0.25,
        ),
        SampleConfig(
            zone="A_sierra_nevada", pnoa_year=2016,
            pnoa_tif=BASE / "A. Sierra Nevada (Granada)" / "PNOA_ANUAL_2016_OF_ETRS89_HU30_h25_1027-1.tif",
            siose_source=BASE / "A. Sierra Nevada (Granada)" / "SAR2017_18_Granada_GPKG.zip",
            siose_edition_year=2017, native_gsd=0.50,
        ),
        # ... añade el resto de zonas siguiendo la tabla de arriba.
    ]

    # --------------------------------------------------------------------
    # Validación previa: detectar erratas ANTES de lanzar nada (así no se
    # descubre un typo tras horas de proceso, como pasó con HUESCA/Huesca).
    # --------------------------------------------------------------------
    errores = []

    # 1) ficheros que no existen
    for s in SAMPLES:
        if not Path(s.pnoa_tif).exists():
            errores.append(f"  - PNOA no encontrado para {s.zone} ({s.pnoa_year}): {s.pnoa_tif}")
        if not Path(s.siose_source).exists():
            errores.append(f"  - SIOSE no encontrado para {s.zone} ({s.pnoa_year}): {s.siose_source}")

    # 2) combinaciones (zone, pnoa_year) duplicadas -> escribirían en la misma carpeta de salida
    vistos = {}
    for s in SAMPLES:
        key = (s.zone, s.pnoa_year)
        vistos.setdefault(key, []).append(s.pnoa_tif.name)
    for key, tifs in vistos.items():
        if len(tifs) > 1:
            errores.append(f"  - zone+pnoa_year duplicado {key}: mezclaría {tifs} en la misma carpeta de salida")

    if errores:
        print("⚠️  Se han encontrado problemas en SAMPLES, corrígelos antes de continuar:")
        print("\n".join(errores))
        sys.exit(1)

    print(f"Validación OK: {len(SAMPLES)} muestras, todos los ficheros existen, sin zone+pnoa_year duplicados.\n")

    cfg = GenerationConfig(
        output_dir=Path("./dataset_multi_gsd"),
        target_gsds=[0.25, 0.5, 1.0, 2.0],
        patch_px=512,  # generación directa a 512x512 (ya no hace falta recortar después)
        n_patches_per_combination=200,   # mismo nº de parches por (zona, GSD)
        max_attempts_per_combination=5000,
        min_valid_fraction=0.9,
        min_label_coverage=0.5,
        image_format="jpg",
        jpeg_quality=90,
        supersample_factor=4,
        random_seed=42,
    )

    manifests = []
    fallos = []
    for i, sample in enumerate(SAMPLES):
        print(f"\n=== Procesando {sample.zone} ({sample.pnoa_year}) ===")
        try:
            manifests.append(generate_dataset_for_sample(sample, cfg, seed_offset=i))
        except Exception as e:
            # una muestra que falle no debe tirar abajo las que quedan por procesar
            print(f"  ❌ ERROR en {sample.zone} ({sample.pnoa_year}): {type(e).__name__}: {e}")
            fallos.append((sample.zone, sample.pnoa_year, str(e)))

    manifest = pd.concat(manifests, ignore_index=True) if manifests else pd.DataFrame()
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(cfg.output_dir / "manifest.csv", index=False)
    print(f"\nDataset generado en: {cfg.output_dir}  ({len(manifest)} parches, manifest.csv)")

    if fallos:
        print(f"\n⚠️  {len(fallos)} muestra(s) fallaron y se omitieron del dataset final:")
        for zone, year, err in fallos:
            print(f"  - {zone} ({year}): {err}")


if __name__ == "__main__":
    main()
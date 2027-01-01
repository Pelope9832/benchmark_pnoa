"""
m0: recorta cada GeoPackage provincial de SIOSE AR a la zona con LiDAR, para no tener que subir los ficheros provinciales (cientos de MB
o varios GB cada uno) a la máquina donde se entrena. El recorte conserva la MISMA estructura (una tabla de polígonos y una de valores, con
sus nombres y columnas), así que siose_modulo.py y m2 lo leen sin cambiar nada.

Se ejecuta UNA vez, en la máquina que tiene los SIOSE provinciales y los LAZ (o al menos sus nombres):

    python3 m0_recortar_siose.py              # todas las zonas
    python3 m0_recortar_siose.py 9_donana     # solo esas

Deja SALIDA_DIR/<zona>_<siose_anio>.gpkg. Sube esa carpeta (siose_recortado/) junto a m2: m2 la usa con preferencia sobre las rutas de ZONAS.

De dónde saca cada cosa (no hay que repetir la configuración):
  - Qué SIOSE corresponde a cada zona y ortofoto: de ZONAS, en m2_parches_terreno.py (se lee el texto del script, no se importa: así este
    script no necesita rasterio ni las ortofotos).
  - La extensión de la zona: de los NOMBRES de los LAZ de cada carpeta de `casos` (m1_mds_y_mdt.py), que siguen el patrón XXX-YYYY =
    x mínima e y máxima de la tesela en km. No se abren los LAZ. Se añade MARGEN_M alrededor (m2 necesita unos 520 m; por defecto 1500).
    Si los nombres no siguen ese patrón, pon la extensión a mano en EXTENSION_MANUAL.
  - El sistema de coordenadas de la zona: del nombre de la ortofoto (HU30 -> EPSG:25830, HU29 -> EPSG:25829). Si no, EPSG_MANUAL.

SOLO_ORTOFOTOS_025 = True recorta solo el SIOSE emparejado con las ortofotos de 0,25 m (las únicas que hacen falta si no se suben las
antiguas de 0,5 m).

Al terminar, si siose_modulo.py está al lado y se puede importar, pasa su comprobación de estructura sobre cada recorte: es la misma que
hará m2. Si falla ahí, fallaría en m2.

Requisitos: geopandas (con pyogrio o fiona), shapely, pandas. sqlite3 viene con Python.
"""

import ast
import json
import os
import re
import sqlite3
import sys
import zipfile
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import box

# =====================================================
# CONFIGURACIÓN
# =====================================================

SCRIPT_M1 = "m1_mds_y_mdt.py"              # de aquí se lee `casos` (carpetas de LAZ)
SCRIPT_M2 = "m2_parches_terreno.py"        # de aquí se lee `ZONAS` (SIOSE de cada ortofoto)
SALIDA_DIR = Path("siose_recortado")       # tiene que coincidir con SIOSE_RECORTADO_DIR de m2
MARGEN_M = 1500.0                          # margen alrededor del bloque de teselas
SOLO_ORTOFOTOS_025 = True                  # False: recorta también el SIOSE de las ortofotos antiguas de 0,5 m
SOBRESCRIBIR = False                       # False: un recorte que ya existe no se rehace
LADO_TESELA_M = 1000.0

EXTENSION_MANUAL = {}                      # p. ej. {"1_maranosa": (446000, 4454000, 450000, 4458000)}  (minx, miny, maxx, maxy, sin margen)
EPSG_MANUAL = {}                           # p. ej. {"9_donana": 25829}

# Tienen que ser los mismos que en siose_modulo.py
CAPA_POLIGONOS_PATRON = "POLIGONO"
CAPA_VALORES_PATRON = "VALOR"
COL_ID_POLIGONO = "ID_POLYGON"
SUFIJOS_LIDAR = (".laz", ".las")


# =====================================================
# LECTURA DE LA CONFIGURACIÓN DE m1 Y m2 (sin importarlos)
# =====================================================

def literal_de_script(ruta, nombre):
    """Valor de la variable `nombre` (un diccionario escrito tal cual) en el script `ruta`, sin ejecutarlo."""
    arbol = ast.parse(Path(ruta).read_text(encoding="utf-8"))
    for nodo in arbol.body:
        if isinstance(nodo, ast.Assign) and any(isinstance(t, ast.Name) and t.id == nombre for t in nodo.targets):
            return ast.literal_eval(nodo.value)
    raise SystemExit(f"ERROR: no encuentro la variable {nombre} en {ruta}")


def extension_por_nombres(entradas):
    """(minx, miny, maxx, maxy) del bloque a partir de los nombres XXX-YYYY de los LAZ. None si no hay ninguno que cuadre."""
    ficheros = []
    for e in entradas:
        p = Path(e)
        if p.is_dir():
            ficheros += [f for f in p.rglob("*") if f.suffix.lower() in SUFIJOS_LIDAR]
        elif p.suffix.lower() in SUFIJOS_LIDAR:
            ficheros.append(p)
    rects = []
    for f in ficheros:
        m = re.search(r"(?<!\d)(\d{3})-(\d{4})(?!\d)", f.name)
        if m:
            x0, y1 = int(m.group(1)) * LADO_TESELA_M, int(m.group(2)) * LADO_TESELA_M
            rects.append((x0, y1 - LADO_TESELA_M, x0 + LADO_TESELA_M, y1))
    if not rects:
        return None, len(ficheros)
    return (min(r[0] for r in rects), min(r[1] for r in rects), max(r[2] for r in rects), max(r[3] for r in rects)), len(rects)


def epsg_de_zona(zona, z):
    if zona in EPSG_MANUAL:
        return int(EPSG_MANUAL[zona])
    for e in z["ortofotos"]:
        m = re.search(r"HU(\d{2})", Path(e["tif"]).name)
        if m:
            return 25800 + int(m.group(1))
    raise SystemExit(f"ERROR: no sé el huso de {zona} (el nombre de la ortofoto no lleva 'HU30'/'HU29'): ponlo en EPSG_MANUAL.")


# =====================================================
# RECORTE
# =====================================================

def resolver_gpkg(path):
    """Ruta a un .gpkg, o a un .zip que lo contiene (se extrae una sola vez junto al zip). Igual que en siose_modulo.py."""
    path = Path(path)
    if path.suffix.lower() == ".gpkg":
        return path
    destino = path.with_suffix("")
    gpkgs = sorted(destino.rglob("*.gpkg")) if destino.exists() else []
    if not gpkgs:
        destino.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path) as zf:
            zf.extractall(destino)
        gpkgs = sorted(destino.rglob("*.gpkg"))
    if not gpkgs:
        raise RuntimeError(f"no hay ningún .gpkg dentro de {path}")
    return gpkgs[0]


def _q(nombre):
    return '"' + nombre.replace('"', '""') + '"'


def recortar(gpkg, bounds, epsg, destino):
    """Escribe en `destino` los polígonos que tocan `bounds` (en EPSG `epsg`) y TODAS las filas de valores de esos polígonos."""
    con = sqlite3.connect(f"file:{gpkg}?mode=ro", uri=True)
    try:
        nombres = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type IN ('table','view')")]
        utiles = [n for n in nombres if not n.lower().startswith(("rtree_", "gpkg_", "sqlite_"))]
        pol = [n for n in utiles if CAPA_POLIGONOS_PATRON in n.upper()]
        val = [n for n in utiles if CAPA_VALORES_PATRON in n.upper()]
        if len(pol) != 1 or len(val) != 1:
            raise RuntimeError(f"busco una tabla con '{CAPA_POLIGONOS_PATRON}' y otra con '{CAPA_VALORES_PATRON}' y hay {pol} y {val}. "
                               f"Tablas del fichero: {utiles}. Es el caso A de siose_modulo.py: ajusta los patrones aquí y allí.")
        t_pol, t_val = pol[0], val[0]
        crs_capa = gpd.read_file(gpkg, layer=t_pol, rows=1).crs
        if crs_capa is None:
            raise RuntimeError(f"la capa {t_pol} no tiene CRS definido")
        caja = tuple(gpd.GeoSeries([box(*bounds)], crs=f"EPSG:{epsg}").to_crs(crs_capa).total_bounds)
        poligonos = gpd.read_file(gpkg, layer=t_pol, bbox=caja)
        if len(poligonos) == 0:
            raise RuntimeError(f"no hay ningún polígono en la extensión {tuple(round(b) for b in bounds)} (EPSG:{epsg}): "
                               f"¿provincia o edición equivocada, o huso distinto?")
        if COL_ID_POLIGONO not in poligonos.columns:
            raise RuntimeError(f"la tabla {t_pol} no tiene la columna {COL_ID_POLIGONO}. Columnas: {list(poligonos.columns)}")
        ids = poligonos[COL_ID_POLIGONO].astype(str).unique()
        con.execute("CREATE TEMP TABLE _ids (id TEXT PRIMARY KEY)")
        con.executemany("INSERT OR IGNORE INTO _ids VALUES (?)", ((i,) for i in ids))
        valores = pd.read_sql_query(f"SELECT v.* FROM {_q(t_val)} v JOIN _ids ON v.{_q(COL_ID_POLIGONO)} = _ids.id", con)
    finally:
        con.close()
    if len(valores) == 0:
        raise RuntimeError(f"ninguno de los {len(ids)} polígonos tiene filas en {t_val}: la clave {COL_ID_POLIGONO} no coincide entre tablas")

    destino.parent.mkdir(parents=True, exist_ok=True)
    temporal = destino.with_suffix(".tmp.gpkg")
    if temporal.exists():
        temporal.unlink()
    poligonos.to_file(temporal, layer=t_pol, driver="GPKG")
    con = sqlite3.connect(temporal)
    try:
        valores.to_sql(t_val, con, index=False, if_exists="replace")
        con.execute(f"CREATE INDEX IF NOT EXISTS idx_valores_poligono ON {_q(t_val)} ({_q(COL_ID_POLIGONO)})")
        con.commit()
    finally:
        con.close()
    temporal.replace(destino)
    return len(poligonos), len(valores), t_pol, t_val


def comprobar_recorte(destino, bounds, epsg):
    """La misma comprobación de estructura que hará m2, si siose_modulo.py se puede importar aquí."""
    try:
        import siose_modulo as siose
    except Exception as ex:
        return f"no comprobado ({type(ex).__name__}: siose_modulo.py no se puede importar aquí; m2 lo comprobará)"
    try:
        _, info = siose.comprobar_y_componer(destino, bounds, f"EPSG:{epsg}")
        return f"estructura OK (modo '{info['modo']}', suma ~100 % en {info['suma_ok_%']:.1f} %, códigos mapeados {info['mapeado_%']:.1f} %)"
    except Exception as ex:
        return f"⚠️  NO PASA la comprobación de m2: {ex}"


def main():
    casos = literal_de_script(SCRIPT_M1, "casos")
    zonas = literal_de_script(SCRIPT_M2, "ZONAS")
    if os.environ.get("PERFIL", "").strip():            # si m1 y m2 se lanzan con un perfil que cambia las zonas, aquí también
        p = json.loads(Path(os.environ["PERFIL"]).read_text(encoding="utf-8"))
        casos = p.get("m1_mds_y_mdt", {}).get("casos", casos)
        zonas = p.get("m2_parches_terreno", {}).get("ZONAS", zonas)
    pedidas = [a for a in sys.argv[1:] if not a.startswith("--")]
    if set(pedidas) - set(zonas):
        raise SystemExit(f"Zona(s) desconocidas: {sorted(set(pedidas) - set(zonas))}. Disponibles: {sorted(zonas)}")
    resumen, total = [], 0
    for zona, z in zonas.items():
        if pedidas and zona not in pedidas:
            continue
        print("\n" + "=" * 60 + f"\n{zona}\n" + "=" * 60, flush=True)
        try:
            epsg = epsg_de_zona(zona, z)
            if zona in EXTENSION_MANUAL:
                ext, origen = tuple(float(v) for v in EXTENSION_MANUAL[zona]), "EXTENSION_MANUAL"
            else:
                if z["caso"] not in casos:
                    raise RuntimeError(f"el caso {z['caso']!r} de ZONAS (m2) no está en `casos` (m1)")
                ext, n = extension_por_nombres(casos[z["caso"]]["lidar"])
                if ext is None:
                    raise RuntimeError(f"no saco la extensión de los nombres de los LAZ de {casos[z['caso']]['lidar']} ({n} ficheros, ninguno "
                                       f"con el patrón XXX-YYYY). Ponla en EXTENSION_MANUAL[{zona!r}] = (minx, miny, maxx, maxy).")
                origen = f"{n} LAZ"
            bounds = (ext[0] - MARGEN_M, ext[1] - MARGEN_M, ext[2] + MARGEN_M, ext[3] + MARGEN_M)
            print(f"Extensión ({origen}): x {ext[0]:.0f}-{ext[2]:.0f} | y {ext[1]:.0f}-{ext[3]:.0f} | {(ext[2] - ext[0]) / 1000:g} x {(ext[3] - ext[1]) / 1000:g} km "
                  f"| EPSG:{epsg} | margen {MARGEN_M:g} m")
            hechos = set()
            for e in z["ortofotos"]:
                if SOLO_ORTOFOTOS_025 and e["gsd_nativo"] > 0.25 + 1e-9:
                    continue
                clave = (e["siose_anio"], str(e["siose"]))
                if clave in hechos:
                    continue
                hechos.add(clave)
                destino = SALIDA_DIR / f"{zona}_{e['siose_anio']}.gpkg"
                if destino.exists() and not SOBRESCRIBIR:
                    print(f"Ya existe {destino} (SOBRESCRIBIR = False): no se rehace.")
                else:
                    if not Path(e["siose"]).exists():
                        raise RuntimeError(f"no existe {e['siose']}")
                    n_pol, n_val, t_pol, t_val = recortar(resolver_gpkg(e["siose"]), bounds, epsg, destino)
                    print(f"Guardado {destino}: {n_pol} polígonos ({t_pol}), {n_val} filas de valores ({t_val})")
                mb = destino.stat().st_size / 1e6
                total += mb
                estado = comprobar_recorte(destino, bounds, epsg)
                print(f"  {mb:.1f} MB | {estado}")
                resumen.append((zona, e["siose_anio"], f"{mb:.1f} MB", estado))
        except Exception as ex:
            print(f"  ❌ ERROR en {zona}: {type(ex).__name__}: {ex}")
            resumen.append((zona, "-", "-", f"ERROR: {ex}"))

    print("\n" + "=" * 60 + "\nRESUMEN\n" + "=" * 60)
    for zona, anio, mb, estado in resumen:
        print(f"{zona:<22} SIOSE {anio}  {mb:>9}  {estado[:110]}")
    print(f"\nTotal: {total:.1f} MB en {SALIDA_DIR}/. Sube esa carpeta junto a m2_parches_terreno.py.")


if __name__ == "__main__":
    main()

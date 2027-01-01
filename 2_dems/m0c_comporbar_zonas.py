"""
Comprueba las salidas de m1. No modifica nada y lee por bloques (poca RAM).
Uso:  python3 comprobar_salidas.py [carpeta_mds_y_mdt]
"""
import json
import sys
from pathlib import Path

import numpy as np
import rasterio

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "mds_y_mdt")
ZONAS = "123456789A"


def leer(ruta):
    """Lee el tif entero por bloques (falla si está truncado). Devuelve tamaño, % con dato, min, max y % inconsistente."""
    with rasterio.Env(GDAL_CACHEMAX=128), rasterio.open(ruta) as s:
        n = ok = inc = 0
        mn, mx = np.inf, -np.inf
        for _, w in s.block_windows(1):
            datos = s.read(window=w)
            a = datos[0]
            v = a[np.isfinite(a) & (a != s.nodata)] if s.nodata is not None else a.ravel()
            n += a.size
            ok += v.size
            if v.size:
                mn, mx = min(mn, v.min()), max(mx, v.max())
            if s.count == 3 and "ndsm" in ruta.name:
                inc += int((datos[2] == 1).sum())
        return (s.height, s.width), 100 * ok / n, mn, mx, 100 * inc / max(ok, 1)


for z in ZONAS:
    bloques = list(OUT.glob(f"bloque_{z}. *.json"))
    if not bloques:
        hay = list(OUT.glob(f"*_{z}. *")) + list(OUT.glob(f"{z}. *"))
        print(f"\nZona {z}: " + ("INCOMPLETA (sin bloque.json: escribiéndose o interrumpida)" if hay else "sin salidas"))
        continue
    errores = []
    fin = bloques[0].stat().st_mtime
    nombre = bloques[0].stem[len("bloque_"):]
    print(f"\nZona {z}")
    try:
        info = json.loads(bloques[0].read_text(encoding="utf-8"))
        rgb_json = OUT / f"rgb_test_{nombre}.json"
        inicio = rgb_json.stat().st_mtime
        rgb = json.loads(rgb_json.read_text(encoding="utf-8"))["resultado"]
    except Exception as e:
        print(f"  ERROR en los json: {e}")
        continue

    rects = [tuple(t["rect"]) for t in info["teselas"]]
    print(f"  teselas: {len(rects)} | RGB: {rgb}")
    if len(rects) != len(set(rects)):
        errores.append(f"generada con {len(rects) - len(set(rects))} teselas repetidas")

    patrones = ["ndsm_*m_", "mds_*m_", "mdt_0.5m_", "mdt_1m_"] + (["rgb_laz_*m_"] if rgb == "DISTINTA" else [])
    rutas = []
    for p in patrones:
        r = list(OUT.glob(f"{p}{nombre}.tif"))
        if r:
            rutas.append(r[0])
        else:
            errores.append(f"falta {p}*.tif")
    png = OUT / f"{nombre}_comprobacion.png"
    if not png.exists() or png.stat().st_size == 0:
        errores.append("falta la figura de comprobación")

    for r in rutas:
        t = r.stat().st_mtime
        if not inicio - 1 <= t <= fin + 1:
            errores.append(f"{r.name}: es de otra ejecución distinta a la de los json")
        try:
            forma, pct, mn, mx, inc = leer(r)
        except Exception as e:
            errores.append(f"{r.name}: no se puede leer ({type(e).__name__})")
            continue
        extra = f" | inconsistente {inc:.2f} %" if r.name.startswith("ndsm") else ""
        print(f"  {r.name.split('_' + nombre)[0]:<12} con dato {pct:5.1f} % | min {mn:.1f} | max {mx:.1f}{extra}")
        if pct == 0:
            errores.append(f"{r.name}: vacío")
        if r.name.startswith(("ndsm", "mds")) and forma != (info["alto_px"], info["ancho_px"]):
            errores.append(f"{r.name}: tamaño distinto al del bloque.json")

    print("  " + ("\n  ".join("ERROR: " + e for e in errores) if errores else "ARCHIVOS OK"))
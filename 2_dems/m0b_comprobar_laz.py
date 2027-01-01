"""
Comprueba cómo están repartidos los .laz. Solo lee CABECERAS (rápido, casi sin RAM) y no mueve ni modifica nada.

Uso:  python3 comprobar_laz.py [carpeta_PNOAs] > informe_laz.txt
"""
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import laspy
import rasterio
from rasterio.crs import CRS
from rasterio.warp import transform_bounds

RAIZ = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/jovyan/A10_benchmark_depth/PNOAs")


def huso_cabecera(h):
    try:
        crs = h.parse_crs()
        if crs is None:
            return None
        if crs.is_compound:                      # horizontal + altitudes
            crs = crs.sub_crs_list[0]
        epsg = crs.to_epsg()
        if epsg in (25829, 25830, 25831):
            return epsg % 100
        m = re.search(r"UTM[ _]zone[ _](29|30|31)", crs.name, re.I)
        return int(m.group(1)) if m else None
    except Exception:
        return None


def solape(a, b):
    """Fracción del rectángulo a que cae dentro de b."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max((a[2] - a[0]) * (a[3] - a[1]), 1)


def bloques(rects):
    """Número de grupos de teselas no conectadas entre sí."""
    padre = list(range(len(rects)))

    def raiz(i):
        while padre[i] != i:
            padre[i] = padre[padre[i]]
            i = padre[i]
        return i

    for i, a in enumerate(rects):
        for j, b in enumerate(rects[:i]):
            ox = min(a[2], b[2]) - max(a[0], b[0])
            oy = min(a[3], b[3]) - max(a[1], b[1])
            if (ox > 1 and oy >= -1) or (oy > 1 and ox >= -1):
                padre[raiz(i)] = raiz(j)
    return len({raiz(i) for i in range(len(rects))})


# ---------- ortofotos: dicen dónde está cada región ----------
ortos = {}
for f in sorted(RAIZ.rglob("*")):
    if f.suffix.lower() in (".tif", ".tiff") and re.match(r"[0-9A-Z]\.", f.parent.name):
        try:
            with rasterio.open(f) as s:
                ortos[f.parent.name] = (s.crs, tuple(s.bounds))
        except Exception as e:
            print(f"AVISO: no puedo leer la ortofoto {f}: {e}")

print(f"Carpeta: {RAIZ}\n\nORTOFOTOS ENCONTRADAS")
for nombre, (crs, b) in ortos.items():
    print(f"  {nombre}: EPSG {crs.to_epsg()} | x {b[0]:.0f}-{b[2]:.0f} | y {b[1]:.0f}-{b[3]:.0f}")

# ---------- LAZ agrupados por carpeta ----------
carpetas = defaultdict(list)
for f in sorted(RAIZ.rglob("*")):
    if f.is_file() and f.suffix.lower() in (".laz", ".las"):
        carpetas[f.parent].append(f)
if not carpetas:
    sys.exit("No he encontrado ningún .laz/.las")

for carpeta, ficheros in carpetas.items():
    rel = carpeta.relative_to(RAIZ)
    m = re.search(r"dem_([0-9A-Z])_", str(rel), re.I)
    letra = m.group(1).upper() if m else None
    esperada = next((n for n in ortos if letra and n.upper().startswith(letra + ".")), None)

    filas, rects, puntos = [], defaultdict(list), 0
    for f in ficheros:
        try:
            with laspy.open(f) as lz:
                h = lz.header
                caja = (float(h.mins[0]), float(h.mins[1]), float(h.maxs[0]), float(h.maxs[1]))
                n, huso, origen = int(h.point_count), huso_cabecera(h), "cabecera"
        except Exception as e:
            filas.append(f"  [ROTO] {f.name}: {type(e).__name__}: {e}")
            continue
        if huso is None:
            mh = re.search(r"HU?[-_]?(29|30|31)(?!\d)", f.name, re.I)
            if mh:
                huso, origen = int(mh.group(1)), "nombre"
            elif esperada:
                huso, origen = ortos[esperada][0].to_epsg() % 100, "SUPUESTO"
        puntos += n
        rects[huso].append(caja)

        dentro = {}
        if huso:
            crs_laz = CRS.from_epsg(25800 + huso)
            for nombre, (crs, b) in ortos.items():
                s = solape(caja, transform_bounds(crs, crs_laz, *b))
                if s > 0:
                    dentro[nombre] = s
        if esperada in dentro:
            estado = f"OK {100 * dentro[esperada]:3.0f}% en su ortofoto"
        elif dentro:
            estado = "OTRA REGIÓN -> " + max(dentro, key=dentro.get)
        else:
            estado = "FUERA de todas las ortofotos"
        filas.append(f"  {f.name} | huso {huso or '?'} ({origen}) | x {caja[0]:.0f}-{caja[2]:.0f} | "
                     f"y {caja[1]:.0f}-{caja[3]:.0f} | {n / 1e6:.1f} M pts | {estado}")

    print(f"\n{'=' * 70}\n{rel}  ->  región esperada: {esperada or '?'}\n{'=' * 70}")
    print(f"  {len(ficheros)} ficheros | {puntos / 1e6:.0f} M puntos | husos: {dict(Counter({k: len(v) for k, v in rects.items()}))}")
    for huso, r in rects.items():
        ancho = max(c[2] for c in r) - min(c[0] for c in r)
        alto = max(c[3] for c in r) - min(c[1] for c in r)
        gb = ancho * alto / 0.25 ** 2 * 19.2 / 1e9      # misma fórmula que m1, con píxel de 0,25 m
        print(f"  Huso {huso or '?'}: {bloques(r)} bloque(s) contiguo(s) | rectángulo {ancho / 1000:.1f} x {alto / 1000:.1f} km "
              f"| RAM máx. orientativa para m1: {gb:.1f} GB (sin contar la clase 12)")
    print("\n".join(filas))
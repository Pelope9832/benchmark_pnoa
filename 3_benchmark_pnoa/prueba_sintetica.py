# -*- coding: utf-8 -*-
"""
prueba_sintetica.py
===================

Prueba de humo de toda la cadena SIN datos reales, SIN pesos y SIN GPU.
Tarda un par de minutos. Sirve para comprobar que el entorno está bien
instalado y para ver qué tablas, figuras e informe produce el benchmark antes
de lanzarlo sobre los datos de verdad.

    python prueba_sintetica.py

Qué hace
--------
1. Genera en `prueba/dataset_terrenov4/` un conjunto inventado con el MISMO
   formato que escribe m2_parches_terreno.py: manifest.csv con sus columnas,
   bloques.csv, JPEG de 518x518, etiquetas .npz (`altura`, `fiabilidad`,
   `densidad`) y meta .npz (`bloque`, `cobertura`). Cuatro "zonas" (llanura,
   dehesa, bosque, sierra), con terreno, árboles, matorral y algún edificio;
   huecos en el MDSn como los del LiDAR real y un desplazamiento de copas como
   el de una ortofoto que no es true-ortho. Uno de cada tres parches lleva
   una franja de píxeles de entrenamiento, como los parches reales a caballo
   entre fases: esa franja no se evalúa. A tres parches se les borra media
   etiqueta a propósito, para que veas el aviso de "LiDAR incompleto".
2. Escribe en la caché cinco modelos simulados (etiqueta más ruido):
       finetuning_mdsn, finetuning_mdt, finetuning_mds   hacen de tu fine-tuning
       dav2_large, sintetico_profundidad   hacen de redes de profundidad genéricas
3. Ejecuta 01_inferencia.py solo con `base_luminancia` (no necesita pesos),
   después 02_evaluacion.py y 03_figuras_e_informe.py.

Todo queda en `prueba/`; bórrala cuando quieras. No toca tu dataset ni
`resultados/`.

IMPORTANTE: los números que salen aquí no significan nada. Los modelos
simulados son la propia etiqueta con ruido, así que ganan por construcción.
"""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

import benchmark_comun as bc

RAIZ_PRUEBA = bc.RAIZ / "prueba"
SEMILLA = 7
TAM = bc.TAM_PARCHE

# zona: (amplitud del relieve en m, árboles por hectárea, matorrales por ha)
ZONAS = {
    "llanura": (0.4, 3, 40),
    "dehesa": (3.0, 25, 30),
    "bosque": (12.0, 220, 60),
    "sierra": (35.0, 90, 80),
}
# parches por zona y GSD: (validación, test)
PARCHES = {0.25: (5, 10), 0.5: (3, 6), 1.0: (2, 3)}
FRACCION_CON_PUNTO = {0.25: 0.35, 0.5: 0.87, 1.0: 0.97}
FRACCION_SUELO = {0.25: 0.28, 0.5: 0.78, 1.0: 0.91}


def _cargar_script(nombre: str):
    clave = "script_" + nombre.replace(".py", "")
    spec = importlib.util.spec_from_file_location(clave, bc.RAIZ / nombre)
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[clave] = modulo     # necesario para repartir en procesos
    spec.loader.exec_module(modulo)
    return modulo


def _escena(rng, gsd: float, amplitud: float, arboles_ha: float, matorral_ha: float):
    """Devuelve (mdt, mdsn) en metros sobre una rejilla de TAM x TAM."""
    lado_m = TAM * gsd
    # Relieve suave: ruido a baja resolución ampliado (rápido de generar).
    n = max(6, int(round(TAM * gsd / 40.0)) + 4)
    ruido = ndimage.zoom(rng.standard_normal((n, n)), TAM / n, order=3,
                         mode="reflect")[:TAM, :TAM]
    ruido = np.pad(ruido, ((0, TAM - ruido.shape[0]), (0, TAM - ruido.shape[1])),
                   mode="edge")
    ruido /= max(ruido.std(), 1e-9)
    yy, xx = np.mgrid[0:TAM, 0:TAM] * gsd
    inclinacion = rng.normal(0, 0.03 + amplitud / 400.0, size=2)
    mdt = amplitud * ruido + inclinacion[0] * xx + inclinacion[1] * yy + 600.0
    mdsn = np.zeros((TAM, TAM), dtype=np.float32)
    ha = lado_m * lado_m / 1e4

    def plantar(n, radio, altura):
        for _ in range(int(n)):
            cx, cy = rng.uniform(0, lado_m, 2)
            r = rng.uniform(*radio)
            h = rng.uniform(*altura)
            x0, x1 = int((cx - r) / gsd), int((cx + r) / gsd) + 1
            y0, y1 = int((cy - r) / gsd), int((cy + r) / gsd) + 1
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, TAM), min(y1, TAM)
            if x1 <= x0 or y1 <= y0:
                continue
            d2 = ((xx[y0:y1, x0:x1] - cx) ** 2 + (yy[y0:y1, x0:x1] - cy) ** 2) / r ** 2
            copa = np.where(d2 < 1, h * np.sqrt(np.clip(1 - d2, 0, 1)), 0)
            mdsn[y0:y1, x0:x1] = np.maximum(mdsn[y0:y1, x0:x1], copa)

    plantar(rng.poisson(arboles_ha * ha), (1.5, 5.0), (3.0, 18.0))
    plantar(rng.poisson(matorral_ha * ha), (0.5, 1.3), (0.4, 1.6))
    edificios = np.zeros((TAM, TAM), dtype=bool)
    for _ in range(rng.poisson(0.6)):
        cx, cy = rng.uniform(0.1 * lado_m, 0.9 * lado_m, 2)
        a, b = rng.uniform(6, 14, 2)
        sel = (np.abs(xx - cx) < a / 2) & (np.abs(yy - cy) < b / 2)
        mdsn[sel] = rng.uniform(3.5, 7.0)
        edificios |= sel
    return mdt.astype(np.float32), mdsn, edificios


def _imagen(rng, mdt, mdsn, edificios, gsd: float) -> np.ndarray:
    """Ortofoto inventada: sombreado del terreno, copas desplazadas y sombras."""
    gy, gx = np.gradient(mdt, gsd)
    sombreado = np.clip(1.0 - 0.9 * gx - 0.9 * gy, 0.55, 1.35)
    suelo = np.array([168, 148, 112], dtype=np.float32)
    img = suelo[None, None, :] * sombreado[..., None]
    d = max(1, int(round(1.0 / gsd)))            # copas desplazadas ~1 m
    visto = np.roll(mdsn, d, axis=1)
    es_edificio = np.roll(edificios, d, axis=1)
    sombra = np.roll(mdsn, (2 * d, 2 * d), axis=(0, 1)) > 1.0
    img[sombra] *= 0.6
    veg = (visto > 0.3) & ~es_edificio
    verde = np.array([70, 112, 58], dtype=np.float32)
    img[veg] = verde[None, :] * (1.0 - 0.02 * visto[veg])[:, None]
    img[es_edificio] = np.array([178, 172, 166], dtype=np.float32)
    img += rng.normal(0, 6, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def generar_datos():
    """Escribe un dataset como el de m2 y devuelve (tabla de parches, verdad)."""
    rng = np.random.default_rng(SEMILLA)
    dataset = RAIZ_PRUEBA / "dataset_terrenov4"
    verdad, filas, bloques = {}, [], []
    for iz, (zona, (amp, arb, mat)) in enumerate(ZONAS.items()):
        carpeta = dataset / zona / "2020"
        for sub in ("images", "meta", "labels_ndsm", "labels_mdt05"):
            (carpeta / sub).mkdir(parents=True, exist_ok=True)
        rel = f"dataset_terrenov4/{zona}/2020"      # como m2: relativo a la carpeta de trabajo
        bloques.append(dict(zona=zona, bloque=0, split="train"))
        n_bloque = 0
        for gsd, (n_val, n_test) in PARCHES.items():
            for k in range(n_val + n_test):
                particion = "val" if k < n_val else "test"
                n_bloque += 1
                bloques.append(dict(zona=zona, bloque=n_bloque, split=particion))
                lado = TAM * gsd
                minx = 400000 + iz * 50000 + n_bloque * 1100.0
                maxy = 4500000.0
                idp = f"{zona}_2020_gsd{gsd:.3f}_{minx:.2f}_{maxy - lado:.2f}"
                mdt, mdsn, edif = _escena(rng, gsd, amp, arb, mat)
                img = _imagen(rng, mdt, mdsn, edif, gsd)
                Image.fromarray(img).save(carpeta / "images" / f"{idp}.jpg", quality=92)
                # Mapa de bloques: uno de cada tres parches tiene una franja de
                # entrenamiento (bloque 0), que el benchmark no debe evaluar.
                ids = np.full((TAM, TAM), n_bloque, dtype=np.uint16)
                toca = k % 3 == 0
                if toca:
                    ids[:, :TAM // 4] = 0
                frac_train = float((ids == 0).mean())
                np.savez_compressed(carpeta / "meta" / f"{idp}.npz", bloque=ids,
                                    cobertura=np.zeros((TAM, TAM), dtype=np.uint8))
                # MDSn: solo donde "cayó" un punto LiDAR.
                con_punto = rng.random((TAM, TAM)) < FRACCION_CON_PUNTO[gsd]
                etq = np.where(con_punto, mdsn, np.nan).astype(np.float32)
                if zona == "sierra" and particion == "test" and gsd == 0.25 and k < n_val + 3:
                    etq[:, TAM // 2:] = np.nan      # falta un LAZ: aviso esperado
                # Suelo medido (fiabilidad 255) o interpolado (0), como en m2.
                p_suelo = FRACCION_SUELO[gsd] * np.where(mdsn > 1.0, 0.25, 1.0)
                medido = ((rng.random((TAM, TAM)) < p_suelo) * 255).astype(np.uint8)
                lleno = np.full((TAM, TAM), 255, dtype=np.uint8)
                np.savez(carpeta / "labels_ndsm" / f"{idp}.npz", altura=etq,
                         fiabilidad=medido, densidad=lleno)
                np.savez(carpeta / "labels_mdt05" / f"{idp}.npz",
                         altura=(mdt - mdt.mean()).astype(np.float32),
                         fiabilidad=medido, densidad=lleno)
                verdad[idp] = (mdt, mdsn)
                filas.append(dict(
                    zone=zona, pnoa_year=2015 + iz * 2, fuente_img="ortofoto",
                    gsd=gsd, native_gsd=0.25, minx=minx, miny=maxy - lado,
                    maxx=minx + lado, maxy=maxy, patch_px=TAM,
                    img_path=f"{rel}/images/{idp}.jpg",
                    meta_path=f"{rel}/meta/{idp}.npz",
                    cobertura_dominante=("Arbolado denso" if arb > 80
                                         else "Herbáceo / pastizal"),
                    frac_train=frac_train,
                    frac_val=(1 - frac_train) if particion == "val" else 0.0,
                    frac_test=(1 - frac_train) if particion == "test" else 0.0,
                    frac_buffer=0.0,
                    lbl_path_mdt05=f"{rel}/labels_mdt05/{idp}.npz",
                    lbl_path_ndsm=f"{rel}/labels_ndsm/{idp}.npz"))
    df = pd.DataFrame(filas)
    # Un parche por zona con el color del LAZ como imagen: el benchmark debe
    # dejarlos fuera (FUENTES_ADMITIDAS).
    extra = df.groupby("zone").head(1).assign(fuente_img="laz_rgb")
    pd.concat([df, extra], ignore_index=True).to_csv(dataset / "manifest.csv", index=False)
    pd.DataFrame(bloques).to_csv(dataset / "bloques.csv", index=False)
    df["id"] = [Path(p).stem for p in df["img_path"]]
    return df, verdad


def simular_modelos(df: pd.DataFrame, verdad: dict) -> None:
    """Escribe en la caché modelos que son la etiqueta con ruido."""
    rng = np.random.default_rng(SEMILLA + 1)
    for _, f in df.iterrows():
        mdt, mdsn = verdad[f["id"]]
        gsd = f["gsd"]
        suave = ndimage.gaussian_filter(mdsn, sigma=0.6 / gsd)
        ft_mdsn = np.clip(0.9 * suave + rng.normal(0, 0.35, mdsn.shape), 0, None)
        ruido_lento = ndimage.zoom(rng.standard_normal((8, 8)), TAM / 8, order=3,
                                   mode="reflect")[:TAM, :TAM]
        ft_mdt = 0.85 * (mdt - mdt.mean()) + ruido_lento * (0.3 + 0.05 * mdt.std())
        sup = mdt - mdt.mean() + suave
        ft_mds = 0.9 * (sup - sup.mean()) + rng.normal(0, 0.5, mdt.shape)
        # Redes genéricas: escala arbitraria distinta en cada parche.
        k = rng.uniform(0.4, 2.5)
        prof = 300.0 - k * sup + rng.normal(0, 0.4 * k, mdt.shape)
        disp = 5.0 + 0.02 * k * (0.3 * (mdt - mdt.mean()) + suave) \
            + rng.normal(0, 0.03 * k, mdt.shape)
        for nombre, pred in (("finetuning_mdsn", ft_mdsn), ("finetuning_mdt", ft_mdt),
                             ("finetuning_mds", ft_mds), ("dav2_large", disp),
                             ("sintetico_profundidad", prof)):
            bc.guardar_prediccion(bc.ruta_prediccion(nombre, f["id"]), pred)
    for nombre, salida in (("finetuning_mdsn", "altura_m"), ("finetuning_mdt", "mdt_m"),
                           ("finetuning_mds", "mds_m"), ("dav2_large", "disparidad"),
                           ("sintetico_profundidad", "profundidad")):
        bc.guardar_meta(nombre, dict(modelo=nombre, salida=salida,
                                     signo=bc.SIGNO[salida], adaptador="simulado",
                                     resolucion_interna="518x518", precision="fp32",
                                     n_predicciones=len(df)))


def main() -> int:
    if RAIZ_PRUEBA.exists():
        shutil.rmtree(RAIZ_PRUEBA)
    # El benchmark lee el dataset inventado como leería el de m2.
    bc.DATASET = RAIZ_PRUEBA / "dataset_terrenov4"
    bc.MANIFEST = {"mdsn": bc.DATASET / "manifest.csv",
                   "mdt": bc.DATASET / "manifest.csv"}
    bc.BLOQUES_CSV = bc.DATASET / "bloques.csv"
    bc.BASE_RUTAS = None
    bc.MODO_PARTICION = "bloques"
    bc.MAX_PARCHES_POR_ZONA = None
    bc.ENTRENAMIENTOS = RAIZ_PRUEBA / "entrenamientos_dem"
    bc.ANIO_LIDAR_POR_ZONA = {z: 2024 for z in ZONAS}
    bc.CARPETA_RESULTADOS = RAIZ_PRUEBA / "resultados"
    bc._LUTS = None

    bc.titulo("PRUEBA SINTÉTICA · generando datos inventados")
    df, verdad = generar_datos()
    print(f"{len(df)} parches en {bc.DATASET}")
    simular_modelos(df, verdad)

    inferencia = _cargar_script("01_inferencia.py")
    inferencia.MODELOS_A_EJECUTAR = ["base_luminancia"]
    inferencia.PERMITIR_CPU = True
    inferencia.SOLO_COMPROBAR = False
    if inferencia.main() != 0:
        return 1

    evaluacion = _cargar_script("02_evaluacion.py")
    evaluacion.N_PROCESOS = 2
    if evaluacion.main() != 0:
        return 1

    informe = _cargar_script("03_figuras_e_informe.py")
    if informe.main() != 0:
        return 1

    bc.titulo("PRUEBA SINTÉTICA TERMINADA")
    print(f"Abre {bc.dir_informe() / 'INFORME.md'} para ver el resultado.\n"
          "Recuerda: estos números no significan nada, solo prueban la cadena.\n"
          "Deberías haber visto un aviso de 'LiDAR INCOMPLETO' en la zona "
          "'sierra': está provocado a propósito.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

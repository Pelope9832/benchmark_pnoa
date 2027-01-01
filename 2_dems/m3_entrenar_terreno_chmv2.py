"""
Fine-tuning de Depth Anything V2 o de CHMv2 (formato Hugging Face; se deduce de MODEL_PATH) para predecir GEOMETRÍA desde la ortofoto, con el GSD como entrada auxiliar.
Lee el dataset de m2_parches_terreno.py. UNA red por ejecución (se entrenan por separado, con los mismos parches, para compararlas):

    GEOMETRICO = "ndsm"    altura sobre el suelo (MDSn = MDS - MDT), ABSOLUTA en metros (0 = suelo; no se resta ninguna media)
    GEOMETRICO = "mds"     superficie (terreno + objetos), cota RELATIVA a la media del parche. Es el objetivo más parecido al preentrenamiento
                           (profundidad relativa): equivale a un "MDS con origen en la cámara" salvo una constante que la foto no da, y el signo
    GEOMETRICO = "mdt05"   terreno desnudo, cota RELATIVA a la media del parche, con el MDT de 0,5 m
    GEOMETRICO = "mdt1"    lo mismo con el MDT de 1 m

Uso (desde la carpeta que CONTIENE el dataset; las rutas del manifest son relativas):
    nohup python3 -u m3_entrenar_terreno_chmv2.py > entrenamiento_terreno.log 2>&1 &
Con un perfil de parámetros (ver perfil.py; la geometría se sigue eligiendo aquí, en GEOMETRICO):
    PERFIL=perfil_90gb.json nohup python3 -u m3_entrenar_terreno_chmv2.py > entrenamiento_terreno.log 2>&1 &

Cada ejecución crea RAIZ_ENTRENAMIENTOS/entrenamiento_{n}_geometrico_{ndsm|mds|mdt05|mdt1}, con n = nº de carpetas y archivos que había ya
en RAIZ_ENTRENAMIENTOS. Si ese nombre ya existe, da error y no hace nada. Dentro:
    configuracion_modelo.txt   TODAS las variables (batch, LR, rutas, nº de parches, versiones...) y cómo quedó la partición
    constante.txt              (solo relativos) la constante que se resta en cada parche y su resumen por zona
    metricas.csv, curvas.png   seguimiento por época (global y por tramo de GSD)
    checkpoints/mejor.pt       mejor época; AUTOSUFICIENTE (lleva la configuración de la red, `absoluto` y `escala_salida`): m4 no
                               necesita la carpeta del modelo original
    checkpoints/ultimo.pt      última época (para RESUME_DIR)
    metricas_test.csv          evaluación final: global, por tramo de GSD, por zona y por cobertura SIOSE

PARTICIÓN (MODO_PARTICION): cada modo responde a una pregunta distinta; haz una ejecución por modo y compara.
  "bloques"  Generalización dentro de las MISMAS zonas pero en sitios no vistos. La partición es por píxel con el mapa `bloque` de cada parche y
             bloques.csv (m2): test = esquina de 2 x 2 km por zona (+ 500 m de banda de exclusión), val = bloques de 250 m, train = el resto.
  "zonas"    Generalización a ZONAS ENTERAS no vistas: ZONAS_VAL se usa para elegir época y ZONAS_TEST solo al final. Es la medida más honesta
             de "¿funciona en un bioma que no ha visto?", con tan pocas zonas (10) el resultado depende mucho de cuáles reserves.
  "gsd"      Generalización a una ESCALA no vista en terreno que sí se ha visto. Por zona, BANDA_GSD da un GSD central g0: los parches con
             |gsd/g0 - 1| <= BANDA_EVAL_REL (15 %) son TEST (todos sus píxeles); entre 15 y 30 % se EXCLUYEN (para que no haya casi-copias de la
             escala reservada en train); el resto es train. La validación para elegir época sale de bloques val (como en "bloques"), sobre las
             escalas de train, así que el test de escala NO se usa para elegir nada. Ojo: el test comparte terreno con train (a otra escala), eso
             es lo que se quiere medir; no mide generalización geográfica.
  Con zonas sin GSD reservado en BANDA_GSD (None) todos sus parches son train (control).

Qué hace:
  - GSD: log2(gsd) -> MLP pequeño -> vector que se SUMA a la característica que entra en la cabeza (head_in_index). Última capa a cero.
  - QUITAR_RELU_FINAL: la cabeza de Depth Anything termina en un ReLU. Aquí la salida puede ser negativa (relativos: el ReLU clavaba en 0 el
    relieve bajo y salieron zonas EXACTAMENTE planas). Se sustituye por la identidad también para nDSM.
  - REINICIAR_SALIDA (solo nDSM por defecto): última convolución de la cabeza a cero y con LR_NUEVO; la red arranca prediciendo 0 m.
  - MDS: se entrena como los MDT (relativo, cabeza preentrenada, escala 1) pero con los pesos del nDSM: todos los píxeles con dato pesan lo
    mismo (PESO_INTERPOLADO 1,0: la superficie se mide directamente, no depende de que el suelo de debajo sea medido) y la pendiente pesa
    poco (LAMBDA_PENDIENTE 0,5: los bordes de copas y edificios dan gradientes enormes y ruidosos). Son valores de partida, sin ajustar.
  - ESCALA_SALIDA: la salida de la cabeza se multiplica por una constante por geometría (nDSM 10, MDT 1) para que arranque en un rango razonable.
  - Pérdida = L1 de la altura (relativos: tras quitar la media de la máscara en predicción y etiqueta; nDSM: absoluta)
              + LAMBDA_PENDIENTE * L1 de la pendiente (dz/dx, dz/dy en m/m, con el GSD de cada parche). Pesos por píxel con `fiabilidad`:
    PESO_INTERPOLADO..1 (MDT: lo interpolado pesa 0,3; nDSM: 1,0, porque bajo el arbolado el suelo es interpolado y ahí está la altura que importa).
  - SAMPLER_IGUALA_GSD: cada tramo de GSD (media octava: 0,25-0,35, 0,35-0,5, ...) se muestrea con la misma probabilidad.
  - Sin giros ni volteos (la dirección de la luz es una pista del relieve); solo jitter de brillo/contraste.

Métricas (val y test): RMSE, MAE y sesgo medio (pred - etiqueta) en m, y MAE de pendiente en grados, siempre junto a la línea base trivial
(relativos: terreno plano; nDSM: altura 0 en todas partes). Relativos: solo sobre píxeles medidos (EVAL_SOLO_MEDIDO). nDSM: todos los píxeles
válidos + una fila "global_solo_suelo_medido". Por tramo de GSD, por zona y por cobertura SIOSE (los relativos se centran con la máscara completa
del parche y se acumulan sobre el subconjunto, por eso el sesgo por cobertura tiene sentido).
"""

import json
import math
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import transformers
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import AutoConfig, DepthAnythingForDepthEstimation

# ============================== CONFIGURACIÓN ==============================
GEOMETRICO = "ndsm"                                   # "ndsm" | "mds" | "mdt05" | "mdt1"
MODO_PARTICION = "bloques"                            # "bloques" | "zonas" | "gsd"  (ver docstring)
DATA_DIR = "dataset_terrenov4"                        # manifest.csv, bloques.csv e imágenes/etiquetas de m2
MODEL_PATH = "/home/jovyan/A10_benchmark_depth/modelos/dav2_large"      # carpeta local con config.json + model.safetensors (no se descarga nada). Es la
                                                      # que descargó 00_descargar_modelos.py: el benchmark evalúa ESTE mismo fichero sin ajustar
                                                      # La arquitectura se deduce de su config.json: Depth Anything (V1/V2) o CHMv2 (.../modelos/chmv2)
RAIZ_ENTRENAMIENTOS = "entrenamientos_dem"            # aquí se crea entrenamiento_{n}_geometrico_{...}
RESUME_DIR = None                                     # p. ej. "entrenamientos_dem/entrenamiento_0_geometrico_ndsm" para continuar

# modo "zonas": nombres de zona como en m2 (ZONAS). Ejemplos; elige según qué bioma quieres no ver.
ZONAS_VAL = ["A_sierra_nevada"]
ZONAS_TEST = ["6_monegros"]
# modo "gsd": GSD central reservado por zona (None = zona de control, sin reserva)
BANDA_GSD = {"1_maranosa": 0.35, "3_selva_irati": 0.35, "7_desierto_tabernas": 0.35,
             "2_valsain": 0.7, "6_monegros": 0.7, "9_donana": 0.7,
             "4_monfrague": 1.9, "5_sierra_cazorla": 1.9, "8_tablas_daimiel": 1.9,
             "A_sierra_nevada": None}
BANDA_EVAL_REL = 0.15
BANDA_EXCLUIDA_REL = 0.30

EPOCHS = 50
PATIENCE = 10                 # épocas sin mejorar val_loss antes de parar (la validación es ruidosa)
BATCH_SIZE = 4
EVAL_BATCH_SIZE = 4
NUM_WORKERS = 1

LR_BACKBONE = 5e-6            # valores típicos de Depth Anything: encoder bajo, decoder 10x
LR_DECODER = 5e-5
LR_NUEVO = 5e-4               # embedding de GSD (parte de cero)
WEIGHT_DECAY = 0.01
WARMUP_STEPS = 200
GRAD_CLIP = 1.0
CONGELAR_BACKBONE_EPOCAS = 0  # >0: el encoder no se entrena en esas primeras épocas
GSD_EMBED_DIM = 32
USAR_GSD = True               # False (ABLACIÓN): el embedding de GSD se queda a cero y congelado, así que la red no recibe el GSD.
                              # La red y el checkpoint tienen la misma forma, por lo que m4 y el benchmark lo cargan sin cambios
QUITAR_RELU_FINAL = True

# por geometría
ESCALA_SALIDA = {"ndsm": 10.0, "mds": 1.0, "mdt05": 1.0, "mdt1": 1.0}
LAMBDA_PENDIENTE = {"ndsm": 0.5, "mds": 0.5, "mdt05": 10.0, "mdt1": 10.0}     # MDT: 10 => un 10 % de error de pendiente pesa como 1 m
PESO_INTERPOLADO = {"ndsm": 1.0, "mds": 1.0, "mdt05": 0.3, "mdt1": 0.3}       # peso de un píxel 100 % interpolado frente a uno 100 % medido (1.0)
EVAL_SOLO_MEDIDO = {"ndsm": False, "mds": False, "mdt05": True, "mdt1": True}
# True: la última convolución de la cabeza (32 -> 1) se pone a cero y entra con LR_NUEVO, así la red ARRANCA prediciendo "todo suelo" (0 m).
# Para nDSM es lo sensato: la cabeza preentrenada saca valores tipo disparidad sin relación con metros de altura. Para MDT (relativo y centrado)
# se conserva la cabeza preentrenada.
REINICIAR_SALIDA = {"ndsm": True, "mds": False, "mdt05": False, "mdt1": False}
# Lo mismo para CHMv2. Su cabeza original ya da metros de altura, pero solo entre 0 y 96 m:
#   nDSM       se conserva tal cual (escala 1): es la misma magnitud que hay que predecir. No puede dar valores negativos.
#   MDS y MDT  un parche puede tener más de 96 m de desnivel, así que la última convolución (128 -> 256 intervalos) se sustituye por una
#              lineal (128 -> 1) que nace a cero y entra con LR_NUEVO. La escala 10 es un valor de partida, sin ajustar.
ESCALA_SALIDA_CHMV2 = {"ndsm": 1.0, "mds": 10.0, "mdt05": 10.0, "mdt1": 10.0}
REINICIAR_SALIDA_CHMV2 = {"ndsm": False, "mds": True, "mdt05": True, "mdt1": True}

MIN_PIXELES_MASCARA = 200     # un parche con menos píxeles de etiqueta en la máscara no cuenta
MIN_COBERTURA_ETIQUETA_ENTRENAR = 0.10   # se descartan parches con menos fracción de píxeles etiquetados (de la geometría elegida)
MIN_FRAC_FASE = 0.15          # (modos bloques y gsd) un parche entra en train/val si al menos esta fracción de sus píxeles es de esa fase
RECALCULAR_FRACCIONES = True  # True: recalcula con el bloques.csv actual (si lo has editado); False: usa las del manifest
UMBRAL_MEDIDO = 0.5           # fiabilidad mínima (0-1) para considerarlo "medido"
SAMPLER_IGUALA_GSD = True
MAX_PARCHES_TRAIN = None      # p. ej. 500 para una prueba rápida

JITTER_FOTOMETRICO = 0.10     # +-10 % de brillo y contraste (0 = desactivado)
USE_BF16 = True
EVALUAR_TEST_AL_FINAL = True
BORRAR_ULTIMO_AL_TERMINAR = False   # True: al acabar (y tras el test final) borra checkpoints/ultimo.pt, que lleva el optimizador y pesa
                              # unas tres veces más que mejor.pt. Solo sirve para RESUME_DIR; mejor.pt se conserva siempre
PRINT_EVERY = 50
SEED = 42
# ===========================================================================

import perfil
perfil.aplicar(globals(), "m3_entrenar_terreno")

GEOMETRIAS = ("ndsm", "mds", "mdt05", "mdt1")
MODOS = ("bloques", "zonas", "gsd")
SPLIT_COD = {"train": 0, "val": 1, "test": 2, "ignorar": 3, "buffer": 4}
FASE_COL = {"train": "frac_train", "val": "frac_val", "test": "frac_test"}
COLS_NO_CLASE = {"frac_train", "frac_val", "frac_test", "frac_buffer"}
SIN_POLIGONO = 255
GSD_REF = 0.25
N_TRAMOS = 6                  # media octava entre 0,25 y 2 m
NOMBRES_TRAMO = [f"{GSD_REF * 2 ** (k / 2):.2f}-{GSD_REF * 2 ** ((k + 1) / 2):.2f}" for k in range(N_TRAMOS)]
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def tramo_de(gsd):
    return int(np.clip(math.floor(math.log2(gsd / GSD_REF) * 2 + 1e-6), 0, N_TRAMOS - 1))


# ------------------------------- carpeta y documentación -------------------------------

def crear_carpeta_entrenamiento():
    """RAIZ/entrenamiento_{n}_geometrico_{geom}, n = nº de carpetas y archivos que hay ya en RAIZ."""
    if RESUME_DIR:
        out = Path(RESUME_DIR)
        if not (out / "checkpoints" / "ultimo.pt").exists():
            raise SystemExit(f"ERROR: RESUME_DIR={RESUME_DIR} no tiene checkpoints/ultimo.pt")
        return out
    raiz = Path(RAIZ_ENTRENAMIENTOS)
    n = len(list(raiz.iterdir())) if raiz.exists() else 0
    out = raiz / f"entrenamiento_{n}_geometrico_{GEOMETRICO}"
    if out.exists():
        raise SystemExit(
            f"ERROR: ya existe {out}. La carpeta de cada entrenamiento se llama entrenamiento_n_geometrico_{GEOMETRICO}, donde n es "
            f"el nº de carpetas y archivos que hay dentro de '{raiz}' ({n} ahora mismo), y ese nombre ya está ocupado (suele pasar si "
            f"se borró algún entrenamiento anterior o hay otros archivos en esa carpeta). No se ha hecho nada: renombra o borra "
            f"'{out.name}', o cambia RAIZ_ENTRENAMIENTOS.")
    out.mkdir(parents=True)
    return out


def _fmt(v):
    if isinstance(v, np.ndarray):
        v = v.tolist()
    return json.dumps(v, ensure_ascii=False, default=str) if isinstance(v, (list, dict, tuple, bool, type(None))) else str(v)


def escribir_configuracion(out, extra):
    lineas = ["# Configuración de este entrenamiento (todas las variables empleadas)", ""]
    lineas += ["## Ejecución"] + [f"{k} = {_fmt(v)}" for k, v in extra["ejecucion"].items()] + [""]
    lineas += ["## Variables de configuración (las del script)"]
    lineas += [f"{k} = {_fmt(v)}" for k, v in sorted(globals().items()) if k.isupper()] + [""]
    lineas += ["## Datos y partición"] + [f"{k} = {_fmt(v)}" for k, v in extra["datos"].items()] + [""]
    (out / "configuracion_modelo.txt").write_text("\n".join(lineas), encoding="utf-8")


def escribir_constante(out, manifest, col_z, absoluto):
    if absoluto:
        t = ["# Constante por parche", "",
             "nDSM es ABSOLUTO: la red predice la altura sobre el suelo en metros (0 = suelo), sin restar ninguna media. No hay constante",
             "que aportar en la inferencia (m4 no pide --cota_media para esta geometría)."]
    else:
        t = ["# La constante que se resta en cada parche", "",
             "La red predice la cota RELATIVA a la media de cada parche: en el entrenamiento se resta a la etiqueta (y a la",
             "predicción) la cota media de los píxeles con etiqueta. Esa media es la constante, y NO es un valor único: es la",
             "altitud media de cada parche (z_media en manifest.csv). La cota absoluta no se puede deducir de una foto, así",
             "que en un parche nuevo la constante hay que aportarla de fuera (m4 acepta --cota_media, o --cota_min y --cota_max,",
             "y deja lo que ha usado en constante.txt de la carpeta de inferencia).", "",
             f"Geometría: {GEOMETRICO}", f"Resumen de {col_z} (m) en los parches usados:", ""]
        if col_z in manifest.columns:
            g = manifest.groupby("zone")[col_z].agg(["count", "mean", "std", "min", "max"])
            g.loc["TODAS"] = [manifest[col_z].count(), manifest[col_z].mean(), manifest[col_z].std(), manifest[col_z].min(), manifest[col_z].max()]
            t.append(g.round(1).to_string())
    (out / "constante.txt").write_text("\n".join(t) + "\n", encoding="utf-8")


# ------------------------------- datos y partición -------------------------------

def preparar_manifest(manifest, geom):
    col_lbl, col_cob, col_z = f"lbl_path_{geom}", f"cob_{geom}", f"z_media_{geom}"
    if col_lbl not in manifest.columns:
        raise RuntimeError(f"El manifest no tiene la columna {col_lbl}: genera el dataset con la versión nueva de m2")
    manifest = manifest[manifest[col_lbl].notna() & (manifest[col_lbl].astype(str) != "")]
    manifest = manifest[manifest[col_cob] >= MIN_COBERTURA_ETIQUETA_ENTRENAR]
    return manifest.reset_index(drop=True), col_lbl, col_z


def tablas_lut(bloques):
    """zona -> array de 65536 con el código de split de cada nº de bloque (lo no listado y 65535 = ignorar)."""
    luts = {}
    for zona, g in bloques.groupby("zona"):
        lut = np.full(65536, SPLIT_COD["ignorar"], dtype=np.uint8)
        for b, s in zip(g["bloque"], g["split"]):
            lut[int(b)] = SPLIT_COD[s]
        luts[zona] = lut
    return luts


def calcular_fracciones(df, luts):
    out = np.zeros((len(df), 3), dtype=np.float32)
    for k, (ruta, zona) in enumerate(zip(df["meta_path"], df["zone"])):
        cod = luts[zona][np.load(Path(ruta))["bloque"]]
        for f in range(3):
            out[k, f] = (cod == f).mean()
        if (k + 1) % 2000 == 0:
            print(f"  fracciones: {k + 1}/{len(df)}", flush=True)
    return out


def particionar(manifest, luts):
    """Devuelve {fase: (df, usar_lut)} y un texto que describe la partición."""
    if MODO_PARTICION == "zonas":
        zonas = set(manifest["zone"])
        for nombre, lista in (("ZONAS_VAL", ZONAS_VAL), ("ZONAS_TEST", ZONAS_TEST)):
            malas = set(lista) - zonas
            if malas:
                raise RuntimeError(f"{nombre} contiene zonas que no están en el manifest (o sin etiqueta {GEOMETRICO}): {sorted(malas)}. "
                                   f"Hay: {sorted(zonas)}")
        if set(ZONAS_VAL) & set(ZONAS_TEST):
            raise RuntimeError("ZONAS_VAL y ZONAS_TEST comparten zonas")
        sel = {"train": manifest[~manifest["zone"].isin(set(ZONAS_VAL) | set(ZONAS_TEST))],
               "val": manifest[manifest["zone"].isin(ZONAS_VAL)], "test": manifest[manifest["zone"].isin(ZONAS_TEST)]}
        uso = {f: False for f in sel}
        txt = f"zonas: val={ZONAS_VAL} test={ZONAS_TEST} train={sorted(set(sel['train']['zone']))}"
    elif MODO_PARTICION == "bloques":
        sel = {f: manifest[manifest[c] >= MIN_FRAC_FASE] for f, c in FASE_COL.items()}
        uso = {f: True for f in sel}
        txt = "bloques: test = esquina 2x2 km por zona (+buffer), val = bloques de 250 m, train = resto (partición por píxel con bloques.csv)"
    else:
        desvio = manifest.apply(lambda r: abs(r["gsd"] / BANDA_GSD[r["zone"]] - 1) if BANDA_GSD.get(r["zone"]) else np.inf, axis=1)
        rol = np.where(desvio <= BANDA_EVAL_REL, "eval", np.where(desvio <= BANDA_EXCLUIDA_REL, "excl", "train"))
        sin_def = sorted(set(manifest["zone"]) - set(BANDA_GSD))
        if sin_def:
            raise RuntimeError(f"Zonas del manifest sin entrada en BANDA_GSD (pon un GSD o None): {sin_def}")
        entrenable = manifest[rol == "train"]
        sel = {"train": entrenable[entrenable["frac_train"] >= MIN_FRAC_FASE], "val": entrenable[entrenable["frac_val"] >= MIN_FRAC_FASE],
               "test": manifest[rol == "eval"]}
        uso = {"train": True, "val": True, "test": False}
        txt = (f"gsd: test = parches con |gsd/g0-1| <= {BANDA_EVAL_REL:g} (excluidos hasta {BANDA_EXCLUIDA_REL:g}) con g0 de BANDA_GSD; "
               f"train/val = el resto (val por bloques, sobre escalas de train)")
    return {f: (d, uso[f]) for f, d in sel.items()}, txt


class ParchesTerreno(Dataset):
    def __init__(self, df, luts, fase, augment, col_lbl, usar_lut, solo_medido):
        self.img, self.lbl, self.meta = df["img_path"].tolist(), df[col_lbl].tolist(), df["meta_path"].tolist()
        self.gsd = df["gsd"].astype(float).tolist()
        self.zona = df["zone"].tolist()
        self.tramo = [tramo_de(g) for g in self.gsd]
        self.luts, self.fase, self.augment = luts, SPLIT_COD[fase], augment
        self.usar_lut, self.solo_medido = usar_lut, solo_medido
        self.peso_int = PESO_INTERPOLADO[GEOMETRICO]

    def __len__(self):
        return len(self.img)

    def __getitem__(self, i):
        img = np.asarray(Image.open(self.img[i]).convert("RGB"), dtype=np.float32) / 255.0
        if self.augment and JITTER_FOTOMETRICO > 0:
            b, c = (1 + random.uniform(-JITTER_FOTOMETRICO, JITTER_FOTOMETRICO) for _ in range(2))
            m = img.mean()
            img = np.clip((img - m) * c + m * b, 0.0, 1.0)
        img = (img - IMAGENET_MEAN) / IMAGENET_STD

        L, M = np.load(self.lbl[i]), np.load(self.meta[i])
        alt, fiab = L["altura"], L["fiabilidad"].astype(np.float32) / 255.0
        mask = np.isfinite(alt)
        if self.usar_lut:
            mask &= self.luts[self.zona[i]][M["bloque"]] == self.fase
        medido = mask & (fiab >= UMBRAL_MEDIDO)
        peso = self.peso_int + (1.0 - self.peso_int) * fiab
        return {"image": torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))),
                "alt": torch.from_numpy(np.nan_to_num(alt, nan=0.0).astype(np.float32)),
                "w": torch.from_numpy(peso.astype(np.float32)),
                "mask": torch.from_numpy(mask), "mask_eval": torch.from_numpy(medido if self.solo_medido else mask),
                "mask_medido": torch.from_numpy(medido), "cob": torch.from_numpy(M["cobertura"].astype(np.int64)),
                "gsd": torch.tensor(self.gsd[i], dtype=torch.float32), "tramo": self.tramo[i], "zone": self.zona[i]}


def guardar(objeto, ruta):
    """torch.save sin riesgo de dejar el archivo roto si se apaga la máquina a mitad: escribe aparte y renombra."""
    temporal = ruta.with_name(ruta.name + ".tmp")
    torch.save(objeto, temporal)
    os.replace(temporal, ruta)


# ------------------------------- modelo -------------------------------

class TerrenoDA(nn.Module):
    """Depth Anything V2 + GSD sumado a la característica de entrada de la cabeza (+ sin ReLU final) x escala de salida."""

    def __init__(self, base, gsd_dim=32, quitar_relu=True, escala=1.0, reiniciar_salida=False):
        super().__init__()
        self.backbone, self.neck, self.head = base.backbone, base.neck, base.head
        self.patch = base.config.patch_size
        self.escala = float(escala)
        if quitar_relu and hasattr(self.head, "activation2"):
            self.head.activation2 = nn.Identity()
        self.gsd_embed = nn.Sequential(nn.Linear(1, gsd_dim), nn.ReLU(), nn.Linear(gsd_dim, base.config.fusion_hidden_size))
        nn.init.zeros_(self.gsd_embed[-1].weight)   # el embedding de GSD arranca a cero
        nn.init.zeros_(self.gsd_embed[-1].bias)
        self.salida_nueva = []
        if reiniciar_salida:
            ultima = self.head.conv3
            nn.init.zeros_(ultima.weight)
            nn.init.zeros_(ultima.bias)
            self.salida_nueva = list(ultima.parameters())

    def forward(self, pixel_values, gsd):
        out = self.backbone.forward_with_filtered_kwargs(pixel_values, output_hidden_states=False, output_attentions=False)
        h, w = pixel_values.shape[-2:]
        ph, pw = h // self.patch, w // self.patch
        feats = list(self.neck(out.feature_maps, ph, pw))
        i = self.head.head_in_index
        feats[i] = feats[i] + self.gsd_embed(torch.log2(gsd).unsqueeze(-1))[:, :, None, None]
        return self.head(feats, ph, pw) * self.escala             # (B, H, W)


class TerrenoCHMv2(nn.Module):
    """CHMv2 (DINOv3 + cabeza DPT) + GSD sumado a la entrada de la última parte de la cabeza x escala de salida.

    Recibe lo mismo que TerrenoDA (imagen con la normalización de ImageNet y GSD) y por dentro pasa a la normalización de CHMv2, rellena por
    reflexión hasta un múltiplo de 16 (518 -> 528) y recorta la salida. Con el embedding a cero y sin reiniciar la salida, da lo mismo que
    el CHMv2 original. salida_lineal: ver REINICIAR_SALIDA_CHMV2.
    """

    def __init__(self, base, gsd_dim=32, escala=1.0, salida_lineal=False, media=(0.420, 0.411, 0.296), desv=(0.213, 0.156, 0.143)):
        super().__init__()
        self.backbone, self.neck, self.head = base.backbone, nn.Identity(), base.head
        self.a_metros = None if salida_lineal else base.features_to_depth
        self.multiplo, self.patch = base.config.patch_size, 1     # patch = 1: admite cualquier tamaño, porque rellena ella misma
        self.escala = float(escala)
        # DINOv3 cambia al azar la escala de las posiciones al entrenar (rescale = 2). Aquí la escala es información (el GSD): se desactiva
        for m in self.backbone.modules():
            c = getattr(m, "config", None)
            for k in ("pos_embed_shift", "pos_embed_jitter", "pos_embed_rescale"):
                if hasattr(c, k):
                    setattr(c, k, None)
        self.gsd_embed = nn.Sequential(nn.Linear(1, gsd_dim), nn.ReLU(), nn.Linear(gsd_dim, base.config.fusion_hidden_size))
        nn.init.zeros_(self.gsd_embed[-1].weight)
        nn.init.zeros_(self.gsd_embed[-1].bias)
        # (x_imagenet * STD + MEAN - media) / desv, en una sola operación
        media, desv = np.asarray(media, dtype=np.float32), np.asarray(desv, dtype=np.float32)
        self.register_buffer("norm_a", torch.from_numpy(IMAGENET_STD / desv)[None, :, None, None])
        self.register_buffer("norm_b", torch.from_numpy((IMAGENET_MEAN - media) / desv)[None, :, None, None])
        self.salida_nueva = []
        if salida_lineal:
            capas = self.head.conv_depth.head
            capas[-1] = nn.Conv2d(capas[-1].in_channels, 1, kernel_size=1)
            nn.init.zeros_(capas[-1].weight)
            nn.init.zeros_(capas[-1].bias)
            self.salida_nueva = list(capas[-1].parameters())

    def forward(self, pixel_values, gsd):
        h, w = pixel_values.shape[-2:]
        ph, pw = -h % self.multiplo, -w % self.multiplo
        x = pixel_values * self.norm_a + self.norm_b
        x = nn.functional.pad(x, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2), mode="reflect")
        H, W = x.shape[-2:]
        out = self.backbone(x)
        f = self.head.forward_features(list(zip(out.feature_maps, out.cls_tokens)), H // self.multiplo, W // self.multiplo)
        f = f + self.gsd_embed(torch.log2(gsd).unsqueeze(-1))[:, :, None, None]
        z = self.head.conv_depth(f)
        with torch.autocast(device_type=z.device.type, enabled=False):     # la suma de 256 intervalos necesita precisión completa
            z = z.float() if self.a_metros is None else self.a_metros(z.float())
            z = nn.functional.interpolate(z, size=(H, W), mode="bilinear", align_corners=False)[:, 0]
        return z[:, ph // 2:ph // 2 + h, pw // 2:pw // 2 + w] * self.escala             # (B, H, W)


def media_y_desviacion_chmv2(ruta):
    """Normalización de entrada de CHMv2, la de su preprocessor_config.json."""
    p = Path(ruta) / "preprocessor_config.json"
    if not p.exists():
        raise SystemExit(f"ERROR: falta {p}: hace falta para saber cómo normalizar la imagen de CHMv2.")
    c = json.loads(p.read_text(encoding="utf-8"))
    return c.get("image_mean", (0.420, 0.411, 0.296)), c.get("image_std", (0.213, 0.156, 0.143))


def crear_modelo(ruta, geometrico):
    """(modelo, claves del checkpoint propias de la arquitectura) a partir de la carpeta de pesos, según su config.json."""
    tipo = AutoConfig.from_pretrained(ruta, local_files_only=True).model_type
    if tipo == "depth_anything":
        escala = ESCALA_SALIDA[geometrico]
        base = DepthAnythingForDepthEstimation.from_pretrained(ruta)
        return TerrenoDA(base, GSD_EMBED_DIM, QUITAR_RELU_FINAL, escala, REINICIAR_SALIDA[geometrico]), {
            "arquitectura": tipo, "hf_config": base.config.to_dict(), "quitar_relu": QUITAR_RELU_FINAL, "escala_salida": escala}
    if tipo == "chmv2":
        from transformers import CHMv2ForDepthEstimation
        escala, lineal = ESCALA_SALIDA_CHMV2[geometrico], REINICIAR_SALIDA_CHMV2[geometrico]
        base = CHMv2ForDepthEstimation.from_pretrained(ruta)
        media, desv = media_y_desviacion_chmv2(ruta)
        return TerrenoCHMv2(base, GSD_EMBED_DIM, escala, lineal, media, desv), {
            "arquitectura": tipo, "hf_config": base.config.to_dict(), "quitar_relu": lineal, "escala_salida": escala, "salida_lineal": lineal}
    raise SystemExit(f"ERROR: {ruta} es de tipo '{tipo}'; m3 solo entrena Depth Anything (depth_anything) y CHMv2 (chmv2).")


def cargar_chmv2_entrenado(ck):
    """TerrenoCHMv2 reconstruido a partir de un checkpoint de m3 (lo usa experimentos_chmv2.py para el benchmark)."""
    from transformers import CHMv2Config, CHMv2ForDepthEstimation
    base = CHMv2ForDepthEstimation(CHMv2Config.from_dict(ck["hf_config"]))
    model = TerrenoCHMv2(base, ck["gsd_dim"], ck["escala_salida"], ck["salida_lineal"])
    model.load_state_dict(ck["model"])            # estricto; la normalización de entrada va dentro
    return model


# ------------------------------- pérdida y métricas -------------------------------

def gradientes(z, gsd):
    """Diferencias hacia la derecha y hacia abajo, en m/m. z: (B,H,W); gsd: (B,). Salida (B,H-1,W-1)."""
    g = gsd[:, None, None]
    return (z[:, :-1, 1:] - z[:, :-1, :-1]) / g, (z[:, 1:, :-1] - z[:, :-1, :-1]) / g


def mascara3(m):
    """Píxel válido y sus vecinos derecho e inferior también."""
    return m[:, :-1, :-1] & m[:, :-1, 1:] & m[:, 1:, :-1]


def centrar(x, ww):
    return x - ((x * ww).sum((1, 2)) / ww.sum((1, 2)).clamp_min(1e-6))[:, None, None]


def perdida(pred, alt, w, mask, gsd, absoluto, lam):
    pred = pred.float()
    ww = w * mask.float()
    ok = mask.sum((1, 2)) >= MIN_PIXELES_MASCARA
    if not ok.any():
        z = pred.sum() * 0.0
        return z, z.detach(), z.detach()
    p, t = (pred, alt) if absoluto else (centrar(pred, ww), centrar(alt, ww))
    l_el = ((p - t).abs() * ww).sum((1, 2)) / ww.sum((1, 2)).clamp_min(1e-6)
    dxp, dyp = gradientes(pred, gsd)
    dxt, dyt = gradientes(alt, gsd)
    w3 = w[:, :-1, :-1] * mascara3(mask).float()
    l_sl = (((dxp - dxt).abs() + (dyp - dyt).abs()) * 0.5 * w3).sum((1, 2)) / w3.sum((1, 2)).clamp_min(1e-6)
    return (l_el + lam * l_sl)[ok].mean(), l_el[ok].mean().detach(), l_sl[ok].mean().detach()


class Acc:
    """Acumula métricas de altura y pendiente (modelo y línea base trivial: plano / altura 0)."""

    def __init__(self, absoluto):
        self.absoluto = absoluto
        self.n_pix = self.sse = self.sae = self.sesgo = self.sse0 = 0.0
        self.n_sl = self.sl = self.sl0 = 0.0
        self.n = 0

    def update(self, pred, alt, m, gsd, sub=None):
        """m: máscara con la que se centra (relativos); sub: subconjunto sobre el que se acumula (por defecto, m)."""
        pred, wm = pred.float(), m.float()
        pc, tc = (pred, alt) if self.absoluto else (centrar(pred, wm), centrar(alt, wm))
        ms = m if sub is None else (m & sub)
        ws = ms.float()
        if ws.sum().item() == 0:
            return
        e = (pc - tc) * ws
        self.n_pix += ws.sum().item(); self.sse += (e ** 2).sum().item(); self.sae += e.abs().sum().item(); self.sesgo += e.sum().item()
        self.sse0 += ((tc * ws) ** 2).sum().item()
        dxp, dyp = gradientes(pred, gsd)
        dxt, dyt = gradientes(alt, gsd)
        m3 = mascara3(ms).float()
        tp = torch.rad2deg(torch.atan(torch.hypot(dxp, dyp)))
        tt = torch.rad2deg(torch.atan(torch.hypot(dxt, dyt)))
        self.n_sl += m3.sum().item(); self.sl += ((tp - tt).abs() * m3).sum().item(); self.sl0 += (tt * m3).sum().item()
        self.n += int((ws.sum((1, 2)) > 0).sum().item())

    def resumen(self):
        npx, nsl = max(self.n_pix, 1.0), max(self.n_sl, 1.0)
        r, r0 = math.sqrt(self.sse / npx), math.sqrt(self.sse0 / npx)
        return {"n_parches": self.n, "n_pixeles": int(self.n_pix), "rmse_m": r, "rmse_base_m": r0, "mae_m": self.sae / npx, "sesgo_m": self.sesgo / npx,
                "pend_mae_deg": self.sl / nsl, "pend_mae_base_deg": self.sl0 / nsl,
                "ganancia_rmse_pct": 100 * (1 - r / r0) if r0 > 0 else float("nan"),
                "ganancia_pend_pct": 100 * (1 - self.sl / self.sl0) if self.sl0 > 0 else float("nan")}


@torch.no_grad()
def evaluar(model, loader, device, use_amp, absoluto, lam, n_clases, por_detalle=True):
    """Devuelve (val_loss, dict de grupos -> Acc). Grupos: 'global', 'global_solo_suelo_medido' (si distinto), 'tramo=..', 'zona=..', 'cobertura=..'."""
    model.eval()
    acc, loss_sum, n_loss = {}, 0.0, 0

    def A(k):
        return acc.setdefault(k, Acc(absoluto))

    for b in loader:
        x, alt, w = (b[k].to(device, non_blocking=True) for k in ("image", "alt", "w"))
        mask, me, mm, g = (b[k].to(device) for k in ("mask", "mask_eval", "mask_medido", "gsd"))
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            pred = model(x, g)
        l, _, _ = perdida(pred, alt, w, mask, g, absoluto, lam)
        loss_sum += l.item() * x.shape[0]; n_loss += x.shape[0]
        A("global").update(pred, alt, me, g)
        if not torch.equal(me, mm):
            A("global_solo_suelo_medido").update(pred, alt, mm, g)
        if not por_detalle:
            continue
        tr = b["tramo"].to(device)
        for t in torch.unique(tr).tolist():
            s = tr == t
            A(f"tramo={NOMBRES_TRAMO[t]}").update(pred[s], alt[s], me[s], g[s])
        zonas = np.array(b["zone"])
        for z in set(b["zone"]):
            s = torch.from_numpy(zonas == z).to(device)
            A(f"zona={z}").update(pred[s], alt[s], me[s], g[s])
        cob = b["cob"].to(device)
        for c in torch.unique(cob[me]).tolist():
            A(f"cobertura={c}").update(pred, alt, me, g, sub=cob == c)
    return loss_sum / max(n_loss, 1), acc


def guardar_curvas(hist, ruta, unidad):
    h = pd.DataFrame(hist)
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    ax[0].plot(h["epoch"], h["train_loss"], label="train"); ax[0].plot(h["epoch"], h["val_loss"], label="val")
    ax[0].set_title("Pérdida"); ax[0].legend()
    ax[1].plot(h["epoch"], h["val_rmse_m"], label="modelo"); ax[1].plot(h["epoch"], h["val_rmse_base_m"], "--", label="línea base")
    ax[1].set_title(f"Val: RMSE ({unidad}) (m)"); ax[1].legend()
    ax[2].plot(h["epoch"], h["val_pend_mae_deg"], label="modelo"); ax[2].plot(h["epoch"], h["val_pend_mae_base_deg"], "--", label="línea base")
    ax[2].set_title("Val: error de pendiente (°)"); ax[2].legend()
    for a in ax:
        a.set_xlabel("época"); a.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(ruta, dpi=110); plt.close(fig)


def tabla_metricas(acc, clases):
    filas = []
    orden = ["global", "global_solo_suelo_medido"]
    orden += sorted(k for k in acc if k.startswith("tramo="))
    orden += sorted(k for k in acc if k.startswith("zona="))
    orden += sorted((k for k in acc if k.startswith("cobertura=")), key=lambda k: int(k.split("=")[1]))
    for k in orden:
        if k not in acc:
            continue
        nombre = k
        if k.startswith("cobertura="):
            c = int(k.split("=")[1])
            nombre = "cobertura=" + (clases[c] if c < len(clases) else "sin polígono SIOSE")
        filas.append({"grupo": nombre, **acc[k].resumen()})
    return pd.DataFrame(filas)


def main():
    if GEOMETRICO not in GEOMETRIAS:
        raise SystemExit(f"GEOMETRICO debe ser uno de {GEOMETRIAS}, no {GEOMETRICO!r}")
    if MODO_PARTICION not in MODOS:
        raise SystemExit(f"MODO_PARTICION debe ser uno de {MODOS}, no {MODO_PARTICION!r}")
    absoluto = GEOMETRICO == "ndsm"
    lam, solo_medido = LAMBDA_PENDIENTE[GEOMETRICO], EVAL_SOLO_MEDIDO[GEOMETRICO]
    unidad = "altura sobre el suelo" if absoluto else "cota relativa"
    out = crear_carpeta_entrenamiento()                       # antes de cargar nada: si el nombre existe, no se hace nada
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = USE_BF16 and device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    print(f"Carpeta: {out} | geometría: {GEOMETRICO} ({'absoluta' if absoluto else 'relativa'}) | partición: {MODO_PARTICION} | "
          f"dispositivo: {device} | bf16: {use_amp}", flush=True)

    # ---- datos ----
    data = Path(DATA_DIR)
    manifest, col_lbl, col_z = preparar_manifest(pd.read_csv(data / "manifest.csv"), GEOMETRICO)
    clases = [c[5:] for c in manifest.columns if c.startswith("frac_") and c not in COLS_NO_CLASE]
    luts = tablas_lut(pd.read_csv(data / "bloques.csv"))
    faltan = set(manifest["zone"]) - set(luts)
    if faltan:
        raise RuntimeError(f"Zonas del manifest sin bloques en bloques.csv: {sorted(faltan)}")
    if MODO_PARTICION != "zonas" and RECALCULAR_FRACCIONES:
        print("Recalculando la fracción de píxeles de cada fase con bloques.csv...", flush=True)
        fr = calcular_fracciones(manifest, luts)
        for f, col in enumerate(FASE_COL.values()):
            manifest[col] = fr[:, f]
    sel, txt_part = particionar(manifest, luts)
    if MAX_PARCHES_TRAIN:
        d, u = sel["train"]
        sel["train"] = (d.sample(min(MAX_PARCHES_TRAIN, len(d)), random_state=SEED), u)
    resumen_part = {}
    for fase, (d, _) in sel.items():
        tr = d["gsd"].map(tramo_de).value_counts().sort_index()
        resumen_part[fase] = {"parches": len(d), "por_tramo_gsd": {NOMBRES_TRAMO[k]: int(v) for k, v in tr.items()},
                              "zonas": sorted(d["zone"].unique().tolist())}
        print(f"{fase:>5}: {len(d)} parches | por tramo de GSD: {resumen_part[fase]['por_tramo_gsd']} | zonas: {resumen_part[fase]['zonas']}", flush=True)
    if len(sel["train"][0]) == 0 or len(sel["val"][0]) == 0:
        raise RuntimeError("train o val vacíos: revisa la partición (bloques.csv, MIN_FRAC_FASE, ZONAS_VAL, BANDA_GSD) y las etiquetas")
    if len(sel["test"][0]) == 0:
        print("⚠️  test vacío: no habrá evaluación final.", flush=True)

    pin = device.type == "cuda"
    kw = dict(num_workers=NUM_WORKERS, pin_memory=pin, persistent_workers=NUM_WORKERS > 0)
    dtrain = ParchesTerreno(sel["train"][0], luts, "train", True, col_lbl, sel["train"][1], solo_medido)
    if SAMPLER_IGUALA_GSD:
        cuenta = np.bincount(dtrain.tramo, minlength=N_TRAMOS).astype(float)
        pesos = [1.0 / cuenta[t] for t in dtrain.tramo]
        train_loader = DataLoader(dtrain, batch_size=BATCH_SIZE, sampler=WeightedRandomSampler(pesos, num_samples=len(dtrain), replacement=True),
                                  drop_last=True, **kw)
    else:
        train_loader = DataLoader(dtrain, batch_size=BATCH_SIZE, shuffle=True, drop_last=True, **kw)
    val_loader = DataLoader(ParchesTerreno(sel["val"][0], luts, "val", False, col_lbl, sel["val"][1], solo_medido), batch_size=EVAL_BATCH_SIZE, shuffle=False, **kw)

    # ---- modelo y optimizador (tres grupos de LR) ----
    model, meta_red = crear_modelo(MODEL_PATH, GEOMETRICO)
    model = model.to(device)
    print(f"Arquitectura: {meta_red['arquitectura']} ({MODEL_PATH})", flush=True)
    if not USAR_GSD:              # ablación: la última capa del embedding nace a cero; congelado, su salida es siempre 0
        for p in model.gsd_embed.parameters():
            p.requires_grad_(False)
        print("USAR_GSD = False: embedding de GSD a cero y congelado (la red no recibe el GSD).", flush=True)
    muestra = next(iter(val_loader))
    with torch.no_grad():
        salida = model(muestra["image"][:1].to(device), muestra["gsd"][:1].to(device))
    if salida.shape[-2:] != muestra["image"].shape[-2:]:
        raise RuntimeError(f"La salida {tuple(salida.shape[-2:])} no coincide con la imagen {tuple(muestra['image'].shape[-2:])}: "
                           f"el tamaño del parche debe ser múltiplo de {model.patch}")
    patch_px = int(muestra["image"].shape[-1])
    meta = {**meta_red, "gsd_dim": GSD_EMBED_DIM, "geometrico": GEOMETRICO,
            "absoluto": absoluto, "patch_px": patch_px, "modo_particion": MODO_PARTICION,
            "usar_gsd": USAR_GSD, "seed": SEED, "model_path": str(MODEL_PATH), "lambda_pendiente": lam,
            "gsd_rango": [float(manifest["gsd"].min()), float(manifest["gsd"].max())]}

    ids_nuevos = {id(p) for p in model.salida_nueva}
    resto_decoder = [p for p in list(model.neck.parameters()) + list(model.head.parameters()) if id(p) not in ids_nuevos]
    optimizer = torch.optim.AdamW(
        [{"params": list(model.backbone.parameters()), "lr": LR_BACKBONE},
         {"params": resto_decoder, "lr": LR_DECODER},
         {"params": list(model.gsd_embed.parameters()) + model.salida_nueva, "lr": LR_NUEVO}], weight_decay=WEIGHT_DECAY)
    total_steps = EPOCHS * len(train_loader)

    def lr_lambda(step):  # warmup lineal + decaimiento lineal
        if step < WARMUP_STEPS:
            return (step + 1) / WARMUP_STEPS
        return max(0.0, 1.0 - (step - WARMUP_STEPS) / max(1, total_steps - WARMUP_STEPS))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ---- documentación de la ejecución ----
    reanudando = bool(RESUME_DIR)
    extra = {"ejecucion": {"fecha": f"{datetime.now():%Y-%m-%d %H:%M:%S}", "comando": " ".join(sys.argv), "carpeta": str(out),
                           "dispositivo": str(device), "torch": torch.__version__, "transformers": transformers.__version__,
                           "python": sys.version.split()[0], "parametros_del_modelo": sum(p.numel() for p in model.parameters())},
             "datos": {"geometrico": GEOMETRICO, "absoluto": absoluto, "columna_etiqueta": col_lbl, "patch_px": patch_px, "gsd_rango": meta["gsd_rango"],
                       "particion": txt_part, "resumen_particion": resumen_part, "clases_siose": clases,
                       "zonas": sorted(manifest["zone"].unique().tolist())}}
    if reanudando:
        with open(out / "configuracion_modelo.txt", "a", encoding="utf-8") as f:
            f.write(f"\n# Reanudado el {datetime.now():%Y-%m-%d %H:%M:%S} con las variables actuales del script\n")
    else:
        escribir_configuracion(out, extra)
        escribir_constante(out, manifest, col_z, absoluto)

    # ---- reanudar ----
    hist, start, best, sin_mejora = [], 0, float("inf"), 0
    ultimo, mejor_p, hist_p = out / "checkpoints/ultimo.pt", out / "checkpoints/mejor.pt", out / "metricas.csv"
    if reanudando:
        ck = torch.load(ultimo, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["optimizer"]); scheduler.load_state_dict(ck["scheduler"])
        start, best, sin_mejora = ck["epoch"] + 1, ck["best"], ck["sin_mejora"]
        if hist_p.exists():
            hist = [f for f in pd.read_csv(hist_p).to_dict("records") if f["epoch"] <= start]   # sin la época que quedó a medias
        set_seed(SEED + 1000 * start)     # si no, las épocas que quedan repetirían el muestreo de las primeras
        print(f"Reanudando desde la época {start + 1} (mejor val_loss hasta ahora: {best:.4f})", flush=True)

    # ---- entrenamiento ----
    for epoch in range(start, EPOCHS if sin_mejora < PATIENCE else start):      # (al retomar, puede que ya hubiera parado por paciencia)
        for p in model.backbone.parameters():
            p.requires_grad = epoch >= CONGELAR_BACKBONE_EPOCAS
        model.train()
        t0, n_it, s_tot, s_el, s_sl = time.time(), 0, 0.0, 0.0, 0.0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        for it, b in enumerate(train_loader):
            x, alt, w = (b[k].to(device, non_blocking=True) for k in ("image", "alt", "w"))
            mask, g = b["mask"].to(device, non_blocking=True), b["gsd"].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                pred = model(x, g)
            loss, l_el, l_sl = perdida(pred, alt, w, mask, g, absoluto, lam)
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"Pérdida no finita en época {epoch + 1}, iteración {it}: baja los LR o revisa los datos")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step(); scheduler.step()
            s_tot += loss.item(); s_el += l_el.item(); s_sl += l_sl.item(); n_it += 1
            if (it + 1) % PRINT_EVERY == 0:
                print(f"  ep {epoch + 1} it {it + 1}/{len(train_loader)} loss {s_tot / n_it:.4f} "
                      f"(altura {s_el / n_it:.3f} m, pendiente {s_sl / n_it:.4f}) ({n_it / (time.time() - t0):.2f} it/s)", flush=True)

        val_loss, acc = evaluar(model, val_loader, device, use_amp, absoluto, lam, len(clases))
        r = acc["global"].resumen() if "global" in acc else {k: float("nan") for k in ("rmse_m", "rmse_base_m", "mae_m", "sesgo_m", "pend_mae_deg", "pend_mae_base_deg")}
        row = {"epoch": epoch + 1, "train_loss": s_tot / max(n_it, 1), "train_altura_m": s_el / max(n_it, 1),
               "train_pendiente": s_sl / max(n_it, 1), "val_loss": val_loss,
               "val_rmse_m": r["rmse_m"], "val_rmse_base_m": r["rmse_base_m"], "val_mae_m": r["mae_m"], "val_sesgo_m": r["sesgo_m"],
               "val_pend_mae_deg": r["pend_mae_deg"], "val_pend_mae_base_deg": r["pend_mae_base_deg"],
               "lr_backbone": optimizer.param_groups[0]["lr"], "lr_decoder": optimizer.param_groups[1]["lr"],
               "lr_nuevo": optimizer.param_groups[2]["lr"], "segundos": time.time() - t0}
        for t, nombre in enumerate(NOMBRES_TRAMO):
            a = acc.get(f"tramo={nombre}")
            row[f"val_rmse_m_gsd{nombre}"] = a.resumen()["rmse_m"] if a else float("nan")
            row[f"val_rmse_base_m_gsd{nombre}"] = a.resumen()["rmse_base_m"] if a else float("nan")
        hist.append(row)
        pd.DataFrame(hist).to_csv(hist_p, index=False)
        guardar_curvas(hist, out / "curvas.png", unidad)

        mejora = val_loss < best - 1e-4
        if mejora:
            best, sin_mejora = val_loss, 0
            guardar({"model": model.state_dict(), "epoch": epoch, "val_loss": best, **meta}, mejor_p)
        else:
            sin_mejora += 1
        guardar({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                 "epoch": epoch, "best": best, "sin_mejora": sin_mejora, **meta}, ultimo)

        mem = f" | pico mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB" if device.type == "cuda" else ""
        print(f"Época {epoch + 1}/{EPOCHS} | train {row['train_loss']:.4f} | val {val_loss:.4f} | RMSE {r['rmse_m']:.3f} m "
              f"(base {r['rmse_base_m']:.3f}) | sesgo {r['sesgo_m']:+.3f} | pendiente {r['pend_mae_deg']:.2f}° (base {r['pend_mae_base_deg']:.2f}°) | "
              f"{row['segundos']:.0f}s{mem}{'  *mejor*' if mejora else ''}", flush=True)
        if sin_mejora >= PATIENCE:
            print(f"Early stopping: {PATIENCE} épocas sin mejorar val_loss.", flush=True)
            break

    # ---- test final con el mejor checkpoint ----
    if EVALUAR_TEST_AL_FINAL and len(sel["test"][0]) > 0:
        model.load_state_dict(torch.load(mejor_p, map_location=device, weights_only=False)["model"])
        test_loader = DataLoader(ParchesTerreno(sel["test"][0], luts, "test", False, col_lbl, sel["test"][1], solo_medido),
                                 batch_size=EVAL_BATCH_SIZE, shuffle=False, **kw)
        _, acc = evaluar(model, test_loader, device, use_amp, absoluto, lam, len(clases))
        res = tabla_metricas(acc, clases)
        res.to_csv(out / "metricas_test.csv", index=False)
        print(f"\n=== TEST ({MODO_PARTICION}; mejor checkpoint; píxeles " + ("medidos" if solo_medido else "con etiqueta") + ") ===")
        print(res.round(3).to_string(index=False), flush=True)
    if BORRAR_ULTIMO_AL_TERMINAR and ultimo.exists():
        ultimo.unlink()
        print(f"Borrado {ultimo} (BORRAR_ULTIMO_AL_TERMINAR): este entrenamiento ya no se puede reanudar; mejor.pt se conserva.", flush=True)


if __name__ == "__main__":
    main()

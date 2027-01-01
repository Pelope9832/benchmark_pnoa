# -*- coding: utf-8 -*-
"""
01_inferencia.py
================

Corre cada modelo del catálogo sobre los parches de validación y test y guarda
su salida CRUDA en disco (la "caché de predicciones"). No alinea ni evalúa
nada: eso lo hace 02_evaluacion.py, que no necesita GPU ni los modelos.

CÓMO EJECUTARLO (en este orden)
-------------------------------
0. Revisa la configuración compartida en benchmark_comun.py (DATASET,
   MODO_PARTICION, CARPETA_MODELOS) y descarga los pesos con
   `python 00_descargar_modelos.py`. Los datos son el dataset de
   m2_parches_terreno.py, tal cual.

1. Comprobación rápida, sin escribir caché (un par de minutos):
       pon SOLO_COMPROBAR = True   y ejecuta   python 01_inferencia.py
   Carga cada modelo, pasa N_PARCHES_COMPROBAR parches, valida la salida y
   mide la VRAM. Corrige lo que falle (pesos que faltan, paquetes sin
   instalar) antes de la tirada larga.

2. Tirada completa:
       pon SOLO_COMPROBAR = False  y ejecuta   python 01_inferencia.py
   Es reanudable: si se interrumpe, vuelve a lanzarlo y sigue donde iba.

3. Si algún modelo necesita otro entorno de Python (DA3, UniDepth, MoGe y
   Metric3D traen dependencias propias), activa ese entorno y lanza solo ese
   modelo:   MODELOS_A_EJECUTAR = ["moge2_vitl"]
   La caché es común, así que da igual desde qué entorno se rellene.

4. Cuando tengas tu fine-tuning entrenado (m3_entrenar_terreno.py), lanza
   solo esos modelos:
       MODELOS_A_EJECUTAR = ["finetuning_mdsn", "finetuning_mdt", "finetuning_mds"]
   Cada uno busca solo su carpeta entrenamiento_N_geometrico_X en
   ENTRENAMIENTOS (benchmark_comun.py). Si hay varias de la misma geometría,
   indica cuál en la entrada `ruta` de CATALOGO. No hace falta tu código de
   entrenamiento ni repetir el resto de modelos.

5. Después: python 02_evaluacion.py

QUÉ ESCRIBE
-----------
resultados/01_inferencia/
    predicciones/<modelo>/<id_parche>.npz   salida cruda, float16
    predicciones/<modelo>/meta.json         tipo de salida, signo, resolución
    inferencia.csv    una fila por modelo: tiempo, VRAM pico, precisión, estado
    omitidos.csv      modelos que no se pudieron ejecutar y por qué

GESTIÓN DE MEMORIA
------------------
Con parches de 518 px ningún modelo debería acercarse a 16 GB, pero el script
no lo da por hecho:
  - antes de cargar compara la VRAM libre con la estimación del catálogo y
    avisa (o salta el modelo, según SI_FALTA_VRAM);
  - si se queda sin memoria reduce el lote a la mitad; con lote 1 pasa a fp16;
    si aun así no cabe, omite el modelo, lo anota y sigue con el siguiente;
  - nunca cae a CPU en silencio (salvo PERMITIR_CPU = True, para pruebas).
Todo lo degradado queda registrado en inferencia.csv y en el resumen final.

EQUIDAD DE ENTRADA
------------------
Todos los modelos reciben exactamente el mismo parche RGB de 518x518 y
devuelven un mapa de 518x518. Cada uno usa su preprocesador oficial; si
reescala por dentro, la salida se devuelve a 518x518 con interpolación
bilineal. La resolución interna efectiva queda anotada en meta.json.
"""

from __future__ import annotations

import gc
import importlib.util
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

import benchmark_comun as bc

# =============================================================================
# CONFIGURACIÓN
# =============================================================================

# "todos", "prioridad1" (solo imprescindibles), "prioridad2" (imprescindibles y
# recomendados) o una lista de nombres del catálogo, p. ej. ["dav2_large"].
MODELOS_A_EJECUTAR = ["finetuning_mdsn", "finetuning_mdt", "finetuning_mds"] #"todos" #["da3_mono_large", "da3_metric_large"]

# Particiones sobre las que se infiere. "val" hace falta para calibrar P1.
PARTICIONES = ("val", "test")

SOLO_COMPROBAR = False          # True = prueba rápida sin escribir caché
N_PARCHES_COMPROBAR = 2

DISPOSITIVO = "cuda"
PERMITIR_CPU = False            # True solo para pruebas: en CPU es lentísimo
LOTE_INICIAL = 8
PRECISION_INICIAL = "fp32"      # "fp32" o "fp16"
SI_FALTA_VRAM = "intentar"      # "intentar" (avisa y prueba) o "saltar"
MARGEN_VRAM = 1.15              # VRAM libre exigida = estimación x margen

SOBRESCRIBIR = False            # True = rehacer predicciones ya guardadas
LIMITE_POR_ZONA = None          # entero: máximo de parches por zona y partición
                                # (para pruebas cortas; None = todos)
SEMILLA = 0                     # modelos estocásticos (Marigold)

# --- Tu fine-tuning ----------------------------------------------------------
# El checkpoint de m3 es autosuficiente: no hace falta indicar código ni clase.
FINETUNING_CHECKPOINT = "checkpoints/mejor.pt"
FINETUNING_MEDIA = (0.485, 0.456, 0.406)   # normalización de la entrada (m3)
FINETUNING_STD = (0.229, 0.224, 0.225)
# Un entrenamiento hecho con otra partición que la del benchmark (p. ej. m3 en
# modo "zonas" y el benchmark en "bloques") ha visto como entrenamiento píxeles
# que aquí son de test: el resultado saldría inflado. Por defecto no se evalúa.
PERMITIR_PARTICION_DISTINTA = False

# =============================================================================
# ADAPTADORES: una clase por familia de modelos
# =============================================================================
# Contrato:
#   cargar(dispositivo, precision)          carga pesos en la GPU
#   predecir(imagenes, gsd) -> float32      imagenes uint8 [B, H, W, 3] RGB,
#                                           gsd float [B]; devuelve [B, H, W]
#   liberar()                               suelta la memoria
# `autocast` indica si el script debe envolver predecir() en precisión mixta
# cuando se pide fp16 (False si el adaptador ya gestiona la precisión).


class AdaptadorBase:
    autocast = True
    admite_fp16 = True
    admite_lote = True

    def __init__(self, nombre: str, cfg: dict, ruta: Path | None) -> None:
        self.nombre, self.cfg, self.ruta = nombre, cfg, ruta
        self.opciones = cfg.get("opciones", {})
        self.modelo = None
        self.dispositivo = None
        self.resolucion_interna: tuple[int, int] | None = None

    def cargar(self, dispositivo, precision: str) -> None:
        raise NotImplementedError

    def predecir(self, imagenes: np.ndarray, gsd: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def liberar(self) -> None:
        self.modelo = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    # -- utilidades compartidas --
    @staticmethod
    def _a_tamano(t, alto: int, ancho: int):
        """Tensor [B, h, w] o [B, 1, h, w] -> float32 [B, alto, ancho]."""
        import torch.nn.functional as F
        if t.ndim == 3:
            t = t[:, None]
        t = t.float()
        if t.shape[-2:] != (alto, ancho):
            t = F.interpolate(t, size=(alto, ancho), mode="bilinear",
                              align_corners=False)
        return t[:, 0]


class AdaptadorHF(AdaptadorBase):
    """Modelos con AutoModelForDepthEstimation de transformers.

    Cubre Depth Anything V1/V2 (relativo y métrico), DPT/MiDaS, ZoeDepth,
    Depth Pro, Depth Any Canopy y CHMv2.
    """

    autocast = False   # el modelo se carga ya en la precisión pedida

    def cargar(self, dispositivo, precision):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self.dispositivo = dispositivo
        self.dtype = torch.float16 if precision == "fp16" else torch.float32
        self.proc = AutoImageProcessor.from_pretrained(str(self.ruta),
                                                       local_files_only=True)
        try:      # transformers 5 llama `dtype` a lo que antes era `torch_dtype`
            self.modelo = AutoModelForDepthEstimation.from_pretrained(
                str(self.ruta), local_files_only=True, dtype=self.dtype)
        except TypeError:
            self.modelo = AutoModelForDepthEstimation.from_pretrained(
                str(self.ruta), local_files_only=True, torch_dtype=self.dtype)
        self.modelo.to(dispositivo).eval()
        self.tipo = getattr(self.modelo.config, "model_type", "")

    def predecir(self, imagenes, gsd):
        import torch
        from PIL import Image
        alto, ancho = imagenes.shape[1:3]
        multiplo = self.opciones.get("relleno_multiplo")
        relleno = (0, 0)
        if multiplo:
            # Relleno propio por reflexión hasta el múltiplo exigido, para no
            # depender de cómo rellena y recorta el preprocesador.
            pa = (-alto) % multiplo
            pw = (-ancho) % multiplo
            relleno = (pa // 2, pw // 2)
            imagenes = np.pad(imagenes, ((0, 0), (pa // 2, pa - pa // 2),
                                         (pw // 2, pw - pw // 2), (0, 0)),
                              mode="reflect")
        pil = [Image.fromarray(im) for im in imagenes]
        entradas = self.proc(images=pil, return_tensors="pt")
        entradas = {k: (v.to(self.dispositivo, dtype=self.dtype)
                        if v.is_floating_point() else v.to(self.dispositivo))
                    for k, v in entradas.items()}
        self.resolucion_interna = tuple(int(x) for x in
                                        entradas["pixel_values"].shape[-2:])
        salidas = self.modelo(**entradas)
        if multiplo:
            ap, wp = imagenes.shape[1:3]
            pred = self._a_tamano(salidas.predicted_depth, ap, wp)
            pred = pred[:, relleno[0]:relleno[0] + alto,
                        relleno[1]:relleno[1] + ancho]
            return pred.float().cpu().numpy()
        tam = [(alto, ancho)] * len(pil)
        try:
            if self.tipo == "zoedepth":
                res = self.proc.post_process_depth_estimation(
                    salidas, source_sizes=tam, target_sizes=tam)
            else:
                res = self.proc.post_process_depth_estimation(
                    salidas, target_sizes=tam)
            pred = torch.stack([r["predicted_depth"].float() for r in res])
            if pred.ndim == 4:
                pred = pred[:, 0]
        except (AttributeError, TypeError):
            # Versiones antiguas de transformers sin posproceso propio.
            pred = self._a_tamano(salidas.predicted_depth, alto, ancho)
        return pred.float().cpu().numpy()


class AdaptadorMarigold(AdaptadorBase):
    """Marigold (difusión) con diffusers. Siempre en fp16, una imagen por vez
    y con semilla fija, para que el resultado no dependa del lote."""

    autocast = False
    admite_lote = False

    def cargar(self, dispositivo, precision):
        import diffusers
        import torch
        self.dispositivo = dispositivo
        kw = dict(variant="fp16", local_files_only=True)
        try:
            self.modelo = diffusers.MarigoldDepthPipeline.from_pretrained(
                str(self.ruta), torch_dtype=torch.float16, **kw)
        except TypeError:
            self.modelo = diffusers.MarigoldDepthPipeline.from_pretrained(
                str(self.ruta), dtype=torch.float16, **kw)
        # Se fuerza fp16 al mover el modelo, por si la versión de diffusers
        # instalada ignora el argumento de precisión de from_pretrained.
        self.modelo.to(dispositivo, torch.float16)
        self.modelo.set_progress_bar_config(disable=True)
        r = getattr(self.modelo, "default_processing_resolution", None)
        self.resolucion_interna = (int(r), int(r)) if r else None

    def predecir(self, imagenes, gsd):
        import torch
        from PIL import Image
        salida = []
        for im in imagenes:
            gen = torch.Generator(device=self.dispositivo).manual_seed(SEMILLA)
            r = self.modelo(Image.fromarray(im), ensemble_size=1, generator=gen,
                            match_input_resolution=True, output_type="np")
            salida.append(np.asarray(r.prediction, dtype=np.float32)
                          .reshape(im.shape[0], im.shape[1]))
        return np.stack(salida)


class AdaptadorDA3(AdaptadorBase):
    """Depth Anything 3 (paquete depth_anything_3). Una imagen por llamada:
    el paquete interpreta una lista como vistas de una misma escena."""

    admite_lote = False

    def cargar(self, dispositivo, precision):
        from depth_anything_3.api import DepthAnything3
        self.dispositivo = dispositivo
        self.modelo = DepthAnything3.from_pretrained(str(self.ruta))
        self.modelo.to(device=dispositivo).eval()

    def predecir(self, imagenes, gsd):
        import torch
        res = int(self.opciones.get("process_res", 504))
        salida = []
        for im in imagenes:
            p = self.modelo.inference([im], process_res=res,
                                      process_res_method="upper_bound_resize")
            d = torch.from_numpy(np.asarray(p.depth[:1], dtype=np.float32))
            self.resolucion_interna = tuple(int(x) for x in d.shape[-2:])
            salida.append(self._a_tamano(d, im.shape[0], im.shape[1])[0].numpy())
        return np.stack(salida)


class AdaptadorUniDepth(AdaptadorBase):
    """UniDepth V2 (paquete unidepth). Normaliza y reescala por dentro."""

    def cargar(self, dispositivo, precision):
        from unidepth.models import UniDepthV2
        self.dispositivo = dispositivo
        self.modelo = UniDepthV2.from_pretrained(str(self.ruta))
        if "resolution_level" in self.opciones:
            self.modelo.resolution_level = int(self.opciones["resolution_level"])
        self.modelo.to(dispositivo).eval()

    def predecir(self, imagenes, gsd):
        import torch
        rgb = torch.from_numpy(np.ascontiguousarray(imagenes)).permute(0, 3, 1, 2)
        pred = self.modelo.infer(rgb.to(self.dispositivo))["depth"]
        return self._a_tamano(pred, imagenes.shape[1], imagenes.shape[2]).cpu().numpy()


class AdaptadorMoGe(AdaptadorBase):
    """MoGe-2 / MoGe-3 (paquete moge). Se pide la profundidad sin enmascarar:
    el modelo marca como inválido lo que cree cielo, y aquí no hay cielo."""

    autocast = False   # MoGe gestiona fp16 con su propio argumento

    def cargar(self, dispositivo, precision):
        if int(self.opciones.get("version", 2)) == 3:
            from moge.model.v3 import MoGeModel
        else:
            from moge.model.v2 import MoGeModel
        self.dispositivo = dispositivo
        self.fp16 = precision == "fp16"
        ckpt = Path(self.ruta)
        if ckpt.is_dir():
            ckpt = ckpt / "model.pt"
        self.modelo = MoGeModel.from_pretrained(str(ckpt)).to(dispositivo).eval()

    def predecir(self, imagenes, gsd):
        import torch
        x = torch.from_numpy(np.ascontiguousarray(imagenes)).permute(0, 3, 1, 2)
        x = (x.float() / 255.0).to(self.dispositivo)
        salida = self.modelo.infer(x, apply_mask=False, use_fp16=self.fp16)
        return self._a_tamano(salida["depth"], imagenes.shape[1],
                              imagenes.shape[2]).cpu().numpy()


class AdaptadorMetric3D(AdaptadorBase):
    """Metric3D v2 mediante torch.hub en local (repositorio clonado).

    Preprocesado copiado del ejemplo de su hubconf.py: reescalado conservando
    proporción a 616x1064, relleno con la media y normalización propia. La
    conversión de cámara canónica a real es una constante de escala, que la
    calibración posterior absorbe, así que no se aplica.
    """

    TAM = (616, 1064)
    MEDIA = (123.675, 116.28, 103.53)
    STD = (58.395, 57.12, 57.375)

    def cargar(self, dispositivo, precision):
        import torch
        self.dispositivo = dispositivo
        repo = Path(bc.CARPETA_CODIGO) / self.opciones.get("repo_codigo", "Metric3D")
        if not (repo / "hubconf.py").exists():
            raise FileNotFoundError(
                f"Falta el código de Metric3D en {repo}. Clónalo con: "
                f"git clone https://github.com/YvanYin/Metric3D {repo}")
        self.modelo = torch.hub.load(str(repo), self.opciones["entrada_hub"],
                                     source="local", pretrain=False)
        pesos = Path(self.ruta) / self.opciones["archivo"]
        estado = torch.load(str(pesos), map_location="cpu")
        self.modelo.load_state_dict(estado.get("model_state_dict", estado),
                                    strict=False)
        self.modelo.to(dispositivo).eval()
        self.resolucion_interna = self.TAM

    def predecir(self, imagenes, gsd):
        import torch
        import torch.nn.functional as F
        b, alto, ancho, _ = imagenes.shape
        escala = min(self.TAM[0] / alto, self.TAM[1] / ancho)
        na, nw = int(alto * escala), int(ancho * escala)
        x = torch.from_numpy(np.ascontiguousarray(imagenes)).permute(0, 3, 1, 2)
        x = F.interpolate(x.float().to(self.dispositivo), size=(na, nw),
                          mode="bilinear", align_corners=False)
        media = torch.tensor(self.MEDIA, device=self.dispositivo)[None, :, None, None]
        std = torch.tensor(self.STD, device=self.dispositivo)[None, :, None, None]
        pa, pw = self.TAM[0] - na, self.TAM[1] - nw
        lienzo = media.expand(b, 3, self.TAM[0], self.TAM[1]).clone()
        lienzo[:, :, pa // 2:pa // 2 + na, pw // 2:pw // 2 + nw] = x
        lienzo = (lienzo - media) / std
        pred, _, _ = self.modelo.inference({"input": lienzo})
        pred = pred[:, :, pa // 2:pa // 2 + na, pw // 2:pw // 2 + nw]
        return self._a_tamano(pred, alto, ancho).cpu().numpy()


class AdaptadorFinetuning(AdaptadorBase):
    """Tu fine-tuning: una carpeta de entrenamiento de m3_entrenar_terreno.py.

    Carga el modelo igual que `cargar_modelo` de m4_inferencia_terreno.py.
    `checkpoints/mejor.pt` lleva la configuración de la red (hf_config,
    gsd_dim, quitar_relu, escala_salida...), así que no hace falta tu código
    ni la carpeta del Depth Anything original. La clase de la red (TerrenoDA)
    está copiada aquí debajo: si la cambias en m3 y m4, cámbiala también aquí.

    Entrada: el parche de 518x518 sin reescalar, en [0, 1], normalizado con
    FINETUNING_MEDIA / FINETUNING_STD, junto con el GSD real de cada parche.
    Salida: metros (MDSn absoluto; MDT y MDS relativos a la media del parche).

    Antes de evaluar comprueba dos cosas del checkpoint:
      - que su geometría es la que espera la entrada del catálogo (un
        checkpoint de "mdt05" no se evalúa como MDSn);
      - que se entrenó con la misma partición que usa el benchmark
        (MODO_PARTICION). Si no, hay fuga y por defecto no se evalúa.
    """

    def cargar(self, dispositivo, precision):
        import torch
        import torch.nn as nn
        from transformers import DepthAnythingConfig, DepthAnythingForDepthEstimation

        class TerrenoDA(nn.Module):
            """Copia de la red de m3/m4: Depth Anything V2 + GSD sumado a la
            entrada de la cabeza, sin ReLU final, por una escala de salida."""

            def __init__(self, base, gsd_dim=32, quitar_relu=True, escala=1.0):
                super().__init__()
                self.backbone, self.neck, self.head = base.backbone, base.neck, base.head
                self.patch = base.config.patch_size
                self.escala = float(escala)
                if quitar_relu and hasattr(self.head, "activation2"):
                    self.head.activation2 = nn.Identity()
                self.gsd_embed = nn.Sequential(
                    nn.Linear(1, gsd_dim), nn.ReLU(),
                    nn.Linear(gsd_dim, base.config.fusion_hidden_size))

            def forward(self, pixel_values, gsd):
                out = self.backbone.forward_with_filtered_kwargs(
                    pixel_values, output_hidden_states=False, output_attentions=False)
                h, w = pixel_values.shape[-2:]
                ph, pw = h // self.patch, w // self.patch
                feats = list(self.neck(out.feature_maps, ph, pw))
                i = self.head.head_in_index
                feats[i] = feats[i] + self.gsd_embed(
                    torch.log2(gsd).unsqueeze(-1))[:, :, None, None]
                return self.head(feats, ph, pw) * self.escala

        self.dispositivo = dispositivo
        self.avisos: list[str] = []
        ruta_ckpt = Path(self.ruta) / FINETUNING_CHECKPOINT
        ck = torch.load(str(ruta_ckpt), map_location="cpu", weights_only=False)
        faltan = [k for k in ("hf_config", "gsd_dim", "quitar_relu", "geometrico",
                              "absoluto", "escala_salida", "patch_px", "gsd_rango",
                              "model") if k not in ck]
        if faltan:
            raise KeyError(f"{ruta_ckpt} no es un checkpoint de la versión actual "
                           f"de m3 (faltan {faltan}).")
        esperada = self.opciones.get("geometrico")
        if esperada and ck["geometrico"] != esperada:
            raise ValueError(
                f"{self.nombre} espera un entrenamiento de geometría '{esperada}' "
                f"y {self.ruta} es de '{ck['geometrico']}'. Revisa `ruta` en "
                "CATALOGO (o MDT_BENCHMARK, si es el MDT).")
        modo = ck.get("modo_particion", "?")
        if modo != bc.MODO_PARTICION:
            texto = (f"{self.nombre} se entrenó con la partición '{modo}' y el "
                     f"benchmark usa '{bc.MODO_PARTICION}': parte de lo que aquí "
                     "es test fue entrenamiento.")
            if not PERMITIR_PARTICION_DISTINTA:
                raise ValueError(texto + " No se evalúa. Usa la misma partición "
                                 "(MODO_PARTICION en benchmark_comun.py) o pon "
                                 "PERMITIR_PARTICION_DISTINTA = True.")
            self.avisos.append(texto + " Su resultado está INFLADO.")
        if int(ck["patch_px"]) != bc.TAM_PARCHE:
            self.avisos.append(f"{self.nombre} se entrenó con parches de "
                               f"{ck['patch_px']} px y se evalúa con {bc.TAM_PARCHE}.")
        base = DepthAnythingForDepthEstimation(
            DepthAnythingConfig.from_dict(ck["hf_config"]))
        modelo = TerrenoDA(base, ck["gsd_dim"], ck["quitar_relu"], ck["escala_salida"])
        modelo.load_state_dict(ck["model"])      # estricto: o encaja todo o falla
        self.modelo = modelo.to(dispositivo).eval()
        self.gsd_rango = (float(ck["gsd_rango"][0]), float(ck["gsd_rango"][1]))
        self._fuera_de_rango = False
        self.resolucion_interna = (bc.TAM_PARCHE, bc.TAM_PARCHE)
        epoca = ck.get("epoch")
        self.meta_extra = dict(
            entrenamiento=str(self.ruta), geometrico=ck["geometrico"],
            absoluto=bool(ck["absoluto"]), modo_particion=modo,
            escala_salida=float(ck["escala_salida"]),
            gsd_rango=list(self.gsd_rango),
            epoca=(int(epoca) + 1 if isinstance(epoca, int) else None))
        print(f"    Entrenamiento: {self.ruta}  (geometría {ck['geometrico']}, "
              f"partición {modo}, época {self.meta_extra['epoca']}, GSD "
              f"{self.gsd_rango[0]:g}-{self.gsd_rango[1]:g} m)")

    def predecir(self, imagenes, gsd):
        import torch
        h, w = imagenes.shape[1:3]
        if h % self.modelo.patch or w % self.modelo.patch:
            raise ValueError(f"el parche ({w}x{h}) no es múltiplo de "
                             f"{self.modelo.patch} px")
        gsd = np.asarray(gsd, dtype=np.float32)
        lo, hi = self.gsd_rango
        if not self._fuera_de_rango and ((gsd < lo - 1e-6) | (gsd > hi + 1e-6)).any():
            self._fuera_de_rango = True
            self.avisos.append(f"{self.nombre}: hay parches con GSD fuera del rango "
                               f"de entrenamiento [{lo:g}, {hi:g}] m: extrapola.")
        x = torch.from_numpy(np.ascontiguousarray(imagenes)).permute(0, 3, 1, 2)
        x = x.float().to(self.dispositivo) / 255.0
        media = torch.tensor(FINETUNING_MEDIA, device=self.dispositivo)[None, :, None, None]
        std = torch.tensor(FINETUNING_STD, device=self.dispositivo)[None, :, None, None]
        g = torch.as_tensor(gsd, device=self.dispositivo)
        salida = self.modelo((x - media) / std, g)
        return self._a_tamano(salida, h, w).cpu().numpy()


class AdaptadorLuminancia(AdaptadorBase):
    """Línea base sin red: 'lo oscuro es alto' (255 - luminancia).

    Sirve para dos cosas: probar toda la cadena sin descargar nada, y
    comprobar si una red de profundidad aporta algo sobre mirar el brillo.
    """

    autocast = False
    admite_fp16 = False

    def cargar(self, dispositivo, precision):
        self.resolucion_interna = (bc.TAM_PARCHE, bc.TAM_PARCHE)

    def predecir(self, imagenes, gsd):
        lum = imagenes.astype(np.float32) @ np.array([0.299, 0.587, 0.114],
                                                     dtype=np.float32)
        return 255.0 - lum


ADAPTADORES = {
    "hf": AdaptadorHF, "marigold": AdaptadorMarigold, "da3": AdaptadorDA3,
    "unidepth": AdaptadorUniDepth, "moge": AdaptadorMoGe,
    "metric3d": AdaptadorMetric3D, "finetuning": AdaptadorFinetuning,
    "luminancia": AdaptadorLuminancia,
}

# =============================================================================
# EJECUCIÓN
# =============================================================================


def lista_de_modelos() -> list[str]:
    if isinstance(MODELOS_A_EJECUTAR, (list, tuple)):
        desconocidos = [m for m in MODELOS_A_EJECUTAR if m not in bc.CATALOGO]
        if desconocidos:
            raise KeyError(f"Modelos que no están en CATALOGO: {desconocidos}")
        return list(MODELOS_A_EJECUTAR)
    limite = {"todos": 9, "prioridad1": 1, "prioridad2": 2}.get(MODELOS_A_EJECUTAR)
    if limite is None:
        raise ValueError(f"MODELOS_A_EJECUTAR no válido: {MODELOS_A_EJECUTAR!r}")
    return [m for m, c in bc.CATALOGO.items() if c.get("prioridad", 3) <= limite]


def _es_error_de_memoria(exc: BaseException) -> bool:
    try:
        import torch
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
    except Exception:
        pass
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _leer_lote(filas: list[dict]) -> np.ndarray:
    imagenes = [bc.leer_parche(f, con_imagen=True, tareas=())["imagen"]
                for f in filas]
    formas = {im.shape for im in imagenes}
    if len(formas) != 1:
        raise ValueError(f"Parches de tamaños distintos en un lote: {formas}")
    return np.stack(imagenes)


def _validar(pred: np.ndarray, imagenes: np.ndarray, nombre: str) -> str:
    """Devuelve '' si la salida es utilizable, o el motivo si no lo es."""
    if pred.shape != imagenes.shape[:3]:
        return f"forma {pred.shape}, se esperaba {imagenes.shape[:3]}"
    finitos = np.isfinite(pred)
    if finitos.mean() < 0.5:
        return f"solo el {100 * finitos.mean():.0f} % de la salida es finita"
    if float(np.nanstd(np.where(finitos, pred, np.nan))) < 1e-9:
        return "salida constante"
    return ""


def procesar_modelo(nombre: str, filas: list[dict], torch, dispositivo,
                    avisos: bc.Avisos) -> dict:
    cfg = bc.CATALOGO[nombre]
    ruta = bc.ruta_modelo(nombre)
    fila = dict(modelo=nombre, estado="", motivo="", n_parches=0,
                ms_por_parche=np.nan, vram_pico_gb=np.nan, precision="",
                lote_final=0, resolucion_interna="", degradado=False)
    print(f"\n--- {nombre}  ({cfg.get('hf') or cfg['adaptador']}) ---", flush=True)

    sin_pesos = cfg["adaptador"] != "luminancia" and (
        ruta is None or not Path(ruta).exists())
    if sin_pesos:
        motivo = f"no hay pesos en {ruta}" if ruta else "sin ruta configurada en CATALOGO"
        if cfg["adaptador"] == "finetuning" and not cfg.get("ruta"):
            geom = cfg.get("opciones", {}).get("geometrico")
            cand = bc.entrenamientos_candidatos(nombre)
            if not cand:
                motivo = (f"no hay ningún entrenamiento de geometría '{geom}' con "
                          f"checkpoints/mejor.pt en {bc.ENTRENAMIENTOS}")
            else:
                motivo = (f"hay {len(cand)} entrenamientos de geometría '{geom}' "
                          f"({', '.join(c.name for c in cand)}): elige uno en la "
                          f"entrada `ruta` de {nombre} (CATALOGO)")
        fila.update(estado="no_descargado", motivo=motivo)
        print(f"    Omitido: {fila['motivo']}")
        return fila

    if SOLO_COMPROBAR:
        pendientes = filas[:N_PARCHES_COMPROBAR]
    else:
        pendientes = [f for f in filas if SOBRESCRIBIR or
                      not bc.ruta_prediccion(nombre, f["id"]).exists()]
    if not pendientes:
        fila.update(estado="completo", motivo="todo estaba ya en la caché",
                    n_parches=len(filas))
        print("    Ya completo en la caché.")
        return fila
    print(f"    {len(pendientes)} parches pendientes de {len(filas)}.")

    en_gpu = dispositivo.type == "cuda"
    if en_gpu:
        gc.collect()
        torch.cuda.empty_cache()
        libre, total = torch.cuda.mem_get_info()
        necesaria = cfg.get("vram_gb", 0) * MARGEN_VRAM
        print(f"    VRAM libre {libre / 2**30:.1f} GB de {total / 2**30:.1f} GB; "
              f"estimación para este modelo ~{cfg.get('vram_gb', 0):.1f} GB.")
        if libre / 2**30 < necesaria:
            texto = (f"{nombre}: VRAM libre {libre / 2**30:.1f} GB, por debajo "
                     f"de los {necesaria:.1f} GB estimados.")
            if SI_FALTA_VRAM == "saltar":
                avisos.aviso(texto + " Se salta (SI_FALTA_VRAM = 'saltar').")
                fila.update(estado="omitido", motivo="VRAM libre insuficiente")
                return fila
            avisos.aviso(texto + " Se intenta igualmente.")
        torch.cuda.reset_peak_memory_stats()

    adaptador = ADAPTADORES[cfg["adaptador"]](nombre, cfg, ruta)
    precision = PRECISION_INICIAL if adaptador.admite_fp16 else "fp32"
    lote = LOTE_INICIAL if adaptador.admite_lote else 1

    def cargar() -> str:
        try:
            adaptador.cargar(dispositivo, precision)
            return ""
        except Exception as exc:   # paquete sin instalar, pesos corruptos...
            if _es_error_de_memoria(exc):
                return "memoria"
            traceback.print_exc(limit=3)
            return f"{type(exc).__name__}: {exc}"

    error = cargar()
    if error == "memoria" and precision == "fp32" and adaptador.admite_fp16:
        adaptador.liberar()
        precision, fila["degradado"] = "fp16", True
        error = cargar()
    if error:
        adaptador.liberar()
        fila.update(estado="fallo", motivo="sin memoria al cargar el modelo"
                    if error == "memoria" else f"error al cargar: {error}"[:300])
        print(f"    FALLO: {fila['motivo']}")
        avisos.aviso(f"{nombre} no se pudo cargar: {fila['motivo'][:300]}")
        return fila

    hechos, tiempo, i = 0, 0.0, 0
    reloj = bc.Reloj(len(pendientes), nombre)
    while i < len(pendientes):
        grupo = pendientes[i:i + lote]
        try:
            imagenes = _leer_lote(grupo)
            gsd = np.array([f["gsd"] for f in grupo], dtype=np.float32)
            t0 = time.time()
            usar_autocast = en_gpu and precision == "fp16" and adaptador.autocast
            with torch.inference_mode(), torch.autocast(
                    "cuda" if en_gpu else "cpu", dtype=torch.float16,
                    enabled=usar_autocast):
                pred = np.asarray(adaptador.predecir(imagenes, gsd),
                                  dtype=np.float32)
            if en_gpu:
                torch.cuda.synchronize()
            tiempo += time.time() - t0
            problema = _validar(pred, imagenes, nombre)
            if problema:
                raise ValueError(f"salida no válida: {problema}")
            if not SOLO_COMPROBAR:
                for f, p in zip(grupo, pred):
                    bc.guardar_prediccion(bc.ruta_prediccion(nombre, f["id"]), p)
            hechos += len(grupo)
            i += len(grupo)
            reloj.paso(hechos)
        except Exception as exc:
            if _es_error_de_memoria(exc):
                del exc
                gc.collect()
                if en_gpu:
                    torch.cuda.empty_cache()
                fila["degradado"] = True
                if lote > 1:
                    lote = max(1, lote // 2)
                    print(f"    Sin memoria: lote reducido a {lote}.")
                    continue
                if precision == "fp32" and adaptador.admite_fp16:
                    print("    Sin memoria con lote 1: se recarga en fp16.")
                    adaptador.liberar()
                    precision = "fp16"
                    error = cargar()
                    if not error:
                        continue
                fila.update(estado="fallo",
                            motivo="sin memoria incluso con lote 1 y fp16")
                break
            traceback.print_exc(limit=3)
            fila.update(estado="fallo",
                        motivo=f"{type(exc).__name__}: {exc}"[:300])
            break

    if en_gpu:
        fila["vram_pico_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    res = adaptador.resolucion_interna
    fila.update(n_parches=hechos, precision=precision, lote_final=lote,
                ms_por_parche=round(1000 * tiempo / max(hechos, 1), 1),
                resolucion_interna=f"{res[0]}x{res[1]}" if res else "")
    adaptador.liberar()
    for texto in getattr(adaptador, "avisos", []):
        avisos.aviso(texto)

    if fila["estado"] == "fallo":
        print(f"    FALLO tras {hechos} parches: {fila['motivo']}")
        avisos.aviso(f"{nombre} falló: {fila['motivo']}")
    else:
        fila["estado"] = "comprobado" if SOLO_COMPROBAR else "ejecutado"
        print(f"    Hecho: {hechos} parches, {fila['ms_por_parche']} ms/parche, "
              f"precisión {precision}, lote {lote}, resolución interna "
              f"{fila['resolucion_interna'] or '?'}"
              + (f", VRAM pico {fila['vram_pico_gb']} GB" if en_gpu else ""))
        if fila["degradado"]:
            avisos.aviso(f"{nombre} se ejecutó degradado por memoria "
                         f"(precisión {precision}, lote {lote}).")
    if not SOLO_COMPROBAR and hechos:
        n_cache = len(list(bc.dir_predicciones(nombre).glob("*.npz")))
        bc.guardar_meta(nombre, dict(
            modelo=nombre, hf=cfg.get("hf"), adaptador=cfg["adaptador"],
            salida=cfg["salida"], signo=bc.SIGNO[cfg["salida"]],
            resolucion_interna=fila["resolucion_interna"], precision=precision,
            n_predicciones=n_cache,
            vram_pico_gb=(None if np.isnan(fila["vram_pico_gb"])
                          else fila["vram_pico_gb"]),
            ms_por_parche=fila["ms_por_parche"], degradado=fila["degradado"],
            fecha=time.strftime("%Y-%m-%d %H:%M"),
            **getattr(adaptador, "meta_extra", {})))
    return fila


def _guardar_tabla(filas: list[dict]) -> None:
    """Actualiza inferencia.csv conservando las filas de ejecuciones previas."""
    destino = bc.dir_inferencia() / "inferencia.csv"
    destino.parent.mkdir(parents=True, exist_ok=True)
    nueva = pd.DataFrame(filas)
    if destino.exists():
        previa = pd.read_csv(destino)
        # Una fila "completo" (nada que hacer) no pisa los datos de la tirada
        # original; cualquier otra sí.
        conservar = set(nueva.loc[nueva["estado"] == "completo", "modelo"]) & set(previa["modelo"])
        nueva = nueva[~nueva["modelo"].isin(conservar)]
        previa = previa[~previa["modelo"].isin(nueva["modelo"])]
        nueva = pd.concat([previa, nueva], ignore_index=True)
    nueva.to_csv(destino, index=False)
    omit = nueva[nueva["estado"].isin(["fallo", "omitido", "no_descargado"])]
    omit[["modelo", "estado", "motivo"]].to_csv(
        bc.dir_inferencia() / "omitidos.csv", index=False)


def main() -> int:
    # Sin red: todos los pesos se leen de rutas locales.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    avisos = bc.Avisos()
    bc.titulo("01 · INFERENCIA" + ("  (solo comprobación)" if SOLO_COMPROBAR else ""))

    df = bc.leer_manifest(avisos)
    df = df[df["particion"].isin(PARTICIONES)]
    faltan = [r for r in df["imagen"] if not os.path.exists(r)]
    if faltan:
        avisos.aviso(f"{len(faltan)} imágenes del manifest no existen en disco "
                     f"(p. ej. {faltan[0]}): se ignoran.")
        df = df[[os.path.exists(r) for r in df["imagen"]]]
    if LIMITE_POR_ZONA:
        df = df.groupby(["particion", "zona"], group_keys=False).head(
            int(LIMITE_POR_ZONA))
    filas = df.to_dict("records")
    print(f"Parches a inferir: {len(filas)}  "
          f"({dict(df['particion'].value_counts())})")
    if not filas:
        print("No hay parches. Revisa MANIFEST y la columna de partición.")
        return 1
    if "val" not in set(df["particion"]):
        avisos.aviso("No hay parches de validación: la calibración P1 se hará "
                     "dejando fuera la zona evaluada (ver 02_evaluacion.py).")

    try:
        import torch
    except ImportError:
        print("Falta PyTorch. Instálalo antes de ejecutar este script.")
        return 1
    if DISPOSITIVO == "cuda" and not torch.cuda.is_available():
        if not PERMITIR_CPU:
            print("No hay GPU CUDA disponible y PERMITIR_CPU es False. "
                  "No se ejecuta en CPU sin que lo pidas.")
            return 1
        avisos.aviso("Sin GPU: se ejecuta en CPU (PERMITIR_CPU = True).")
        dispositivo = torch.device("cpu")
    else:
        dispositivo = torch.device(DISPOSITIVO)
    if dispositivo.type == "cuda":
        libre, total = torch.cuda.mem_get_info()
        print(f"GPU: {torch.cuda.get_device_name(0)}, "
              f"{libre / 2**30:.1f} GB libres de {total / 2**30:.1f} GB.")
    torch.manual_seed(SEMILLA)

    modelos = lista_de_modelos()
    print(f"Modelos: {len(modelos)} -> {', '.join(modelos)}")
    tabla = []
    for nombre in modelos:
        tabla.append(procesar_modelo(nombre, filas, torch, dispositivo, avisos))
        if not SOLO_COMPROBAR:
            _guardar_tabla(tabla)

    bc.titulo("RESUMEN DE LA INFERENCIA")
    res = pd.DataFrame(tabla)
    for estado, texto in [("ejecutado", "Ejecutados"), ("comprobado", "Comprobados"),
                          ("completo", "Ya en caché"),
                          ("no_descargado", "Sin descargar"),
                          ("omitido", "Omitidos"), ("fallo", "CON FALLO")]:
        sub = res[res["estado"] == estado]
        if len(sub):
            print(f"{texto} ({len(sub)}): {', '.join(sub['modelo'])}")
    degr = res[res["degradado"] == True]  # noqa: E712
    if len(degr):
        print(f"Degradados por memoria ({len(degr)}): {', '.join(degr['modelo'])}")
    for _, r in res[res["estado"].isin(["fallo", "omitido", "no_descargado"])].iterrows():
        print(f"  - {r['modelo']}: {r['motivo']}")
    avisos.resumen()
    if not SOLO_COMPROBAR:
        avisos.guardar(bc.dir_inferencia() / "avisos.txt")
        print(f"\nTabla: {bc.dir_inferencia() / 'inferencia.csv'}")
        print("Siguiente paso: python 02_evaluacion.py")
    else:
        print("\nComprobación terminada. Si todo lo que te interesa aparece "
              "como 'Comprobados', pon SOLO_COMPROBAR = False y relanza.")
    return 1 if (res["estado"] == "fallo").any() else 0


if __name__ == "__main__":
    sys.exit(main())

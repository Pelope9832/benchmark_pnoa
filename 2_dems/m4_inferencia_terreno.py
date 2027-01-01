"""
Inferencia de la geometría (MDSn/nDSM, MDS, MDT 0,5 m o MDT 1 m, según cómo se entrenó) sobre UNA imagen, con un entrenamiento de
m3_entrenar_terreno.py.

Ejemplos:
    python3 m4_inferencia_terreno.py --entrenamiento entrenamientos_dem/entrenamiento_0_geometrico_ndsm --imagen foto.tif --gsd 0.25
    python3 m4_inferencia_terreno.py --entrenamiento entrenamientos_dem/entrenamiento_1_geometrico_mdt05 --imagen foto.tif --gsd 0.3 --cota_media 650
    # sin --gsd se intenta leer del nombre del fichero (patrón 'gsd0.25', como los parches de m2)

Usa checkpoints/mejor.pt de la carpeta del entrenamiento, que lleva la configuración de la red: NO necesita la carpeta del
modelo original de Depth Anything ni descarga nada.

El GSD es la resolución REAL de la imagen en m/píxel. Se entrenó con los GSD que figuran en configuracion_modelo.txt;
fuera de ese rango avisa de que es una extrapolación.

La imagen NO se reescala (falsearía el GSD): si no mide exactamente la ventana (518 px) se procesa con ventanas deslizantes
con solape y se mezclan con más peso en el centro de cada ventana. Las imágenes más pequeñas que una ventana se rellenan por
reflejo y el relleno se recorta.

Dos familias de geometría (lo dice el checkpoint: `absoluto`):
  nDSM (absoluto)   la red predice la ALTURA SOBRE EL SUELO en metros (0 = suelo). No hay constante desconocida: las ventanas se mezclan
                    tal cual, sin alineado de constantes ni resta de media. NO se recorta a >= 0 (los negativos pequeños son ruido de la red; si
                    los necesitas fuera, aplícalo tú). No admite --cota_media/--cota_min/--cota_max ni genera mapa de pendientes (la pendiente de
                    una superficie de alturas sobre el suelo no es la del terreno: para eso está el MDT).
  MDT y MDS (relativos)  todo lo que sigue vale igual para el MDS (superficie = terreno + objetos); su pendiente es la de la superficie.
  MDT (relativo)    la red predice la cota RELATIVA (media 0) y cada ventana sale con su propia constante desconocida: antes de mezclar se
                    ALINEAN por mínimos cuadrados en los solapes (si no, quedarían escalones). La cota absoluta se aporta de fuera:
    --cota_media X        cota absoluta = cota relativa (media 0) + X.  Recomendado: la escala ya está en metros.
    --cota_min A --cota_max B   ajusta además la ESCALA para que los percentiles 0,5 y 99,5 de la predicción coincidan con A y B.
                          Heurística sensible a valores extremos; mejor --cota_media si la conoces.
    Sin ninguna de las dos, el resultado es relativo (media 0). Lo que se haya usado queda en constante.txt.

Salida: cada ejecución crea --salida/inferencia_n, con n = nº de carpetas y archivos que hay en --salida en ese momento
(si ese nombre existe, da error y no hace nada). Dentro: copia de la imagen original, y
    nDSM:  <imagen>_ndsm.npy (.tif)                 altura sobre el suelo en m
    MDT:   <imagen>_altura_relativa.npy (.tif)      cota en m, media 0
           <imagen>_altura_absoluta.npy (.tif)      solo si se dio --cota_media o --cota_min/--cota_max
           <imagen>_pendiente_grados.npy (.tif)     pendiente del mapa final de cotas, en grados, con el GSD
    <imagen>_resultado.png, constante.txt, parametros_inferencia.txt
Los .tif solo se generan si la imagen de entrada es un GeoTIFF georreferenciado (mismo CRS y transformación).
"""

import argparse
import re
import shutil
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import torch
import torch.nn as nn
from PIL import Image
from transformers import DepthAnythingConfig, DepthAnythingForDepthEstimation

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class TerrenoDA(nn.Module):
    """Misma red que en m3_entrenar_terreno.py (Depth Anything V2 + GSD sumado a la entrada de la cabeza, x escala de salida)."""

    def __init__(self, base, gsd_dim=32, quitar_relu=True, escala=1.0):
        super().__init__()
        self.backbone, self.neck, self.head = base.backbone, base.neck, base.head
        self.patch = base.config.patch_size
        self.escala = float(escala)
        if quitar_relu and hasattr(self.head, "activation2"):
            self.head.activation2 = nn.Identity()
        self.gsd_embed = nn.Sequential(nn.Linear(1, gsd_dim), nn.ReLU(), nn.Linear(gsd_dim, base.config.fusion_hidden_size))

    def forward(self, pixel_values, gsd):
        out = self.backbone.forward_with_filtered_kwargs(pixel_values, output_hidden_states=False, output_attentions=False)
        h, w = pixel_values.shape[-2:]
        ph, pw = h // self.patch, w // self.patch
        feats = list(self.neck(out.feature_maps, ph, pw))
        i = self.head.head_in_index
        feats[i] = feats[i] + self.gsd_embed(torch.log2(gsd).unsqueeze(-1))[:, :, None, None]
        return self.head(feats, ph, pw) * self.escala


def cargar_modelo(carpeta, checkpoint, device):
    ruta = Path(carpeta) / checkpoint
    if not ruta.exists():
        raise SystemExit(f"ERROR: no existe {ruta}")
    ck = torch.load(ruta, map_location="cpu", weights_only=False)
    faltan = [k for k in ("hf_config", "gsd_dim", "quitar_relu", "geometrico", "absoluto", "escala_salida", "patch_px", "gsd_rango") if k not in ck]
    if faltan:
        raise SystemExit(f"ERROR: {ruta} no es un checkpoint de la versión actual de m3 (faltan {faltan}); reentrena con ella.")
    base = DepthAnythingForDepthEstimation(DepthAnythingConfig.from_dict(ck["hf_config"]))
    model = TerrenoDA(base, ck["gsd_dim"], ck["quitar_relu"], ck["escala_salida"])
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck


def leer_imagen(ruta):
    """(H, W, 3) uint8 y, si es un GeoTIFF georreferenciado, su perfil (crs, transform)."""
    if Path(ruta).suffix.lower() in (".tif", ".tiff"):
        with rasterio.open(ruta) as s:
            a = s.read()
            geo = {"crs": s.crs, "transform": s.transform} if (s.crs is not None and not s.transform.is_identity) else None
        if a.shape[0] == 1:
            a = np.repeat(a, 3, axis=0)
        a = a[:3]
        if a.dtype != np.uint8:
            a = np.clip(a.astype(np.float32) / (257.0 if a.dtype == np.uint16 else max(float(a.max()), 1.0) / 255.0), 0, 255).astype(np.uint8)
        return np.moveaxis(a, 0, -1), geo
    return np.asarray(Image.open(ruta).convert("RGB")), None


def inicios(tam, ventana, paso):
    """Posiciones de inicio de las ventanas en un eje; la última se pega al borde."""
    if tam <= ventana:
        return [0]
    return list(range(0, tam - ventana, paso)) + [tam - ventana]


@torch.no_grad()
def predecir_ventanas(model, img, gsd, device, ventana, solape, batch):
    h, w, _ = img.shape
    hp, wp = max(h, ventana), max(w, ventana)
    x = (img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    x = torch.from_numpy(np.pad(x, ((0, hp - h), (0, wp - w), (0, 0)), mode="reflect").transpose(2, 0, 1))
    paso = ventana - solape
    pos = [(y, xx) for y in inicios(hp, ventana, paso) for xx in inicios(wp, ventana, paso)]
    use_amp = device.type == "cuda"
    preds = []
    for i in range(0, len(pos), batch):
        grupo = pos[i:i + batch]
        lote = torch.stack([x[:, y:y + ventana, xx:xx + ventana] for y, xx in grupo]).to(device)
        g = torch.full((len(grupo),), gsd, dtype=torch.float32, device=device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            out = model(lote, g)
        preds += [p.float().cpu().numpy() for p in out]
    return pos, preds, (hp, wp)


def alinear_constantes(pos, preds, ventana):
    """Constante de cada ventana (mínimos cuadrados): en el solape de dos ventanas, pred_i + c_i debe igualar pred_j + c_j."""
    n = len(preds)
    if n == 1:
        return np.zeros(1)
    filas = []
    for i in range(n):
        yi, xi = pos[i]
        for j in range(i + 1, n):
            yj, xj = pos[j]
            y0, y1, x0, x1 = max(yi, yj), min(yi, yj) + ventana, max(xi, xj), min(xi, xj) + ventana
            if y1 <= y0 or x1 <= x0:
                continue
            a = preds[i][y0 - yi:y1 - yi, x0 - xi:x1 - xi]
            b = preds[j][y0 - yj:y1 - yj, x0 - xj:x1 - xj]
            filas.append((i, j, float((a - b).mean()), np.sqrt((y1 - y0) * (x1 - x0))))
    A = np.zeros((len(filas) + 1, n))
    b = np.zeros(len(filas) + 1)
    for k, (i, j, d, p) in enumerate(filas):
        A[k, i], A[k, j], b[k] = -p, p, d * p          # c_j - c_i = media(pred_i - pred_j)
    A[-1, :] = 1.0                                      # fija la constante global (suma = 0)
    return np.linalg.lstsq(A, b, rcond=None)[0]


def fusionar(pos, preds, const, ventana, tam_pad, h, w, centrar):
    """Mezcla ponderada de ventanas (más peso al centro). centrar=True (relativos): resta la media final; False (nDSM): valores tal cual."""
    rampa = np.minimum(np.arange(1, ventana + 1), np.arange(ventana, 0, -1)).astype(np.float32)
    peso = np.outer(rampa, rampa)
    acum, cuenta = np.zeros(tam_pad, np.float32), np.zeros(tam_pad, np.float32)
    for (y, x), p, c in zip(pos, preds, const):
        acum[y:y + ventana, x:x + ventana] += (p + c) * peso
        cuenta[y:y + ventana, x:x + ventana] += peso
    z = (acum / cuenta)[:h, :w]
    return z - z.mean() if centrar else z


def pendiente_grados(z, gsd):
    gy, gx = np.gradient(z, gsd)
    return np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)


def guardar_tif(ruta, arr, geo):
    with rasterio.open(ruta, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1, dtype="float32",
                       crs=geo["crs"], transform=geo["transform"], compress="lzw") as d:
        d.write(arr.astype(np.float32), 1)


def guardar_figura(ruta, img, z, pend, titulo, etiqueta_z, cmap_z="viridis", vmin0=False):
    paneles = 3 if pend is not None else 2
    fig, ax = plt.subplots(1, paneles, figsize=(6.3 * paneles, 6.2))
    ax[0].imshow(img); ax[0].set_title("Imagen")
    lo, hi = np.percentile(z, [1, 99])
    im1 = ax[1].imshow(z, cmap=cmap_z, vmin=0 if vmin0 else lo, vmax=max(hi, 1.0) if vmin0 else hi); ax[1].set_title(etiqueta_z)
    fig.colorbar(im1, ax=ax[1], shrink=0.7, label="m")
    if pend is not None:
        im2 = ax[2].imshow(pend, cmap="magma", vmin=0, vmax=max(float(np.percentile(pend, 99)), 1.0)); ax[2].set_title("Pendiente (°)")
        fig.colorbar(im2, ax=ax[2], shrink=0.7, label="grados")
    for a in ax:
        a.axis("off")
    fig.suptitle(titulo)
    fig.savefig(ruta, dpi=100, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entrenamiento", required=True, help="carpeta entrenamiento_n_geometrico_x creada por m3")
    ap.add_argument("--imagen", required=True)
    ap.add_argument("--gsd", type=float, help="m/píxel reales de la imagen")
    ap.add_argument("--salida", default="inferencias_terreno")
    ap.add_argument("--checkpoint", default="checkpoints/mejor.pt")
    ap.add_argument("--ventana", type=int, help="tamaño de ventana en px (por defecto el de entrenamiento)")
    ap.add_argument("--solape", type=int, help="solape entre ventanas en px (por defecto, un cuarto de la ventana)")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--cota_media", type=float, help="solo MDT")
    ap.add_argument("--cota_min", type=float, help="solo MDT")
    ap.add_argument("--cota_max", type=float, help="solo MDT")
    a = ap.parse_args()

    if (a.cota_min is None) != (a.cota_max is None):
        raise SystemExit("ERROR: --cota_min y --cota_max van juntas")
    if a.cota_media is not None and a.cota_min is not None:
        raise SystemExit("ERROR: usa --cota_media O --cota_min/--cota_max, no las dos")
    if a.cota_min is not None and a.cota_min >= a.cota_max:
        raise SystemExit("ERROR: --cota_min debe ser menor que --cota_max")
    ruta_img = Path(a.imagen)
    if not ruta_img.exists():
        raise SystemExit(f"ERROR: no existe la imagen {ruta_img}")
    gsd = a.gsd
    if gsd is None:
        m = re.search(r"gsd([0-9]+(?:\.[0-9]+)?)", ruta_img.name)
        gsd = float(m.group(1)) if m else None
    if gsd is None:
        raise SystemExit(f"ERROR: no sé el GSD de {ruta_img.name}: pásalo con --gsd o incluye 'gsd0.25' en el nombre.")

    # carpeta de esta inferencia: se comprueba ANTES de cargar el modelo; si el nombre existe, no se hace nada
    salida = Path(a.salida)
    n = len(list(salida.iterdir())) if salida.exists() else 0
    out = salida / f"inferencia_{n}"
    if out.exists():
        raise SystemExit(f"ERROR: ya existe {out}. Cada inferencia se guarda en --salida/inferencia_n, donde n es el nº de carpetas y "
                         f"archivos que hay dentro de '{salida}' ({n} ahora mismo), y ese nombre ya está ocupado (suele pasar si se borró "
                         f"alguna inferencia anterior o si hay otros archivos en esa carpeta). No se ha hecho nada: renombra o borra "
                         f"'{out.name}', o usa otra carpeta con --salida.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = cargar_modelo(a.entrenamiento, a.checkpoint, device)
    absoluto = bool(ck["absoluto"])
    if absoluto and (a.cota_media is not None or a.cota_min is not None):
        raise SystemExit(f"ERROR: la geometría {ck['geometrico']} es ABSOLUTA (altura sobre el suelo): no lleva constante, así que "
                         f"--cota_media/--cota_min/--cota_max no tienen sentido. Quítalas.")
    ventana = a.ventana or ck["patch_px"]
    if ventana % model.patch:
        raise SystemExit(f"ERROR: la ventana ({ventana}) debe ser múltiplo de {model.patch}")
    solape = a.solape if a.solape is not None else ventana // 4
    if not 0 <= solape < ventana:
        raise SystemExit("ERROR: el solape debe estar entre 0 y la ventana")
    lo_g, hi_g = ck["gsd_rango"]
    if not lo_g - 1e-9 <= gsd <= hi_g + 1e-9:
        print(f"⚠️  AVISO: gsd={gsd} fuera del rango de entrenamiento [{lo_g}, {hi_g}]: el resultado es una extrapolación.")

    img, geo = leer_imagen(ruta_img)
    h, w = img.shape[:2]
    if (h, w) != (ventana, ventana):
        print(f"⚠️  AVISO: la imagen mide {w}x{h} px y la ventana es {ventana}: "
              + ("se rellena por reflejo (el relleno se recorta)." if min(h, w) < ventana else "se usan varias ventanas."))

    pos, preds, tam_pad = predecir_ventanas(model, img, gsd, device, ventana, solape, a.batch)
    const = np.zeros(len(preds)) if absoluto else alinear_constantes(pos, preds, ventana)
    z = fusionar(pos, preds, const, ventana, tam_pad, h, w, centrar=not absoluto)
    stem = ruta_img.stem

    if absoluto:
        productos, pend, z_fin, modo = {"ndsm": z}, None, z, "absoluto"
        txt = ["nDSM es ABSOLUTO: la salida es la altura sobre el suelo en metros (0 = suelo). No hay constante que aportar ni se resta ninguna media.",
               "No se recorta a >= 0; los negativos pequeños son ruido de la red."]
        resumen = f"nDSM: {z.min():.1f} a {z.max():.1f} m | media {z.mean():.2f} m | p99 {np.percentile(z, 99):.1f} m"
        etiqueta, cmap = "Altura sobre el suelo (m)", "YlGn"
        extra = f"altura: media {z.mean():.4f} m | mínimo {z.min():.2f} m | máximo {z.max():.2f} m"
    else:
        z_rel, z_abs, modo, txt = z, None, "ninguno", []
        if a.cota_media is not None:
            z_abs, modo = z_rel + a.cota_media, "media"
            txt = ["cota_absoluta = cota_relativa + constante", f"constante = {a.cota_media:.4f} m (aportada con --cota_media)"]
        elif a.cota_min is not None:
            lo, hi = np.percentile(z_rel, [0.5, 99.5])
            escala = (a.cota_max - a.cota_min) / (hi - lo)
            z_abs, modo = a.cota_min + (z_rel - lo) * escala, "rango"
            txt = ["cota_absoluta = cota_min + (cota_relativa - p_bajo) * escala", f"cota_min = {a.cota_min:.4f} m, cota_max = {a.cota_max:.4f} m (aportadas)",
                   f"p_bajo = {lo:.4f} m, p_alto = {hi:.4f} m (percentiles 0,5 y 99,5 de la predicción relativa)", f"escala = {escala:.4f}",
                   "AVISO: heurística; cambia también la ESCALA de la predicción (la pendiente se calcula ya con ella)."]
        else:
            txt = ["No se aportó ninguna referencia: el resultado es RELATIVO (media 0 en toda la imagen)."]
        z_fin = z_abs if z_abs is not None else z_rel
        pend = pendiente_grados(z_fin, gsd)
        productos = {"altura_relativa": z_rel, "pendiente_grados": pend}
        if z_abs is not None:
            productos["altura_absoluta"] = z_abs
        resumen = (f"cota relativa: {z_rel.min():.1f} a {z_rel.max():.1f} m | pendiente mediana {np.median(pend):.1f}° "
                   f"(p95 {np.percentile(pend, 95):.1f}°) | modo constante: {modo}")
        que = "Superficie (MDS)" if ck["geometrico"] == "mds" else "Cota"
        etiqueta, cmap = (f"{que} absoluta (m)" if z_abs is not None else f"{que} relativa (m, media 0)"), "viridis"
        extra = f"cota relativa: media {z_rel.mean():.4f} m | mínimo {z_rel.min():.2f} m | máximo {z_rel.max():.2f} m"

    # ---- escritura ----
    out.mkdir(parents=True)
    shutil.copy2(ruta_img, out / ruta_img.name)
    for nombre, arr in productos.items():
        np.save(out / f"{stem}_{nombre}.npy", arr.astype(np.float32))
        if geo is not None:
            guardar_tif(out / f"{stem}_{nombre}.tif", arr, geo)
    guardar_figura(out / f"{stem}_resultado.png", img, z_fin, pend,
                   f"{ruta_img.name} | geometría: {ck['geometrico']} | gsd {gsd} m/px | {len(pos)} ventana(s)", etiqueta, cmap, vmin0=absoluto)
    cabecera = ["# Constante de esta inferencia", "", f"modo = {modo}", f"geometria = {ck['geometrico']}", ""]
    if not absoluto:
        cabecera += ["La red predice la cota RELATIVA: en el entrenamiento se resta a cada parche su cota media (la constante). Esa media NO se",
                     "puede deducir de la foto; por eso la predicción sale con media 0 y la constante hay que aportarla de fuera.", ""]
    (out / "constante.txt").write_text("\n".join(cabecera + txt + ["", extra]) + "\n", encoding="utf-8")
    params = {"fecha": f"{datetime.now():%Y-%m-%d %H:%M:%S}", "entrenamiento": a.entrenamiento, "checkpoint": a.checkpoint,
              "geometrico": ck["geometrico"], "absoluto": absoluto, "escala_salida": ck["escala_salida"], "imagen": str(ruta_img),
              "tamano_px": f"{w}x{h}", "gsd": gsd, "ventana": ventana, "solape": solape, "n_ventanas": len(pos), "batch": a.batch,
              "dispositivo": str(device), "modo_constante": modo, "georreferenciada": geo is not None,
              "epoca_del_checkpoint": ck["epoch"] + 1 if isinstance(ck.get("epoch"), int) else "?"}
    (out / "parametros_inferencia.txt").write_text("\n".join(f"{k} = {v}" for k, v in params.items()) + "\n", encoding="utf-8")
    print(f"Resultados en: {out}")
    print("  " + resumen)


if __name__ == "__main__":
    main()

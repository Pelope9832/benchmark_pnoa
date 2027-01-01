"""
Inferencia con el modelo fine-tuneado: % de cada clase por imagen.

Ejemplos:
    python3 6_inferencia.py --imagen foto.jpg --gsd 0.5
    python3 6_inferencia.py --carpeta ./fotos --gsd 0.25 --mascara
    python3 6_inferencia.py --imagen foto.jpg --gsd 0.5 --mascara 0.3   # overlay con 30 % de opacidad
    # sin --gsd se intenta leer del nombre del fichero (patrón 'gsd0.25', como los parches del dataset)

El GSD es la resolución REAL de la imagen en metros/píxel. El modelo se entrenó con
0.25-2.0; fuera de ese rango se avisa porque sería extrapolar.

Las imágenes NO se reescalan (eso falsearía el GSD): si no miden 512x512 se procesan
con ventanas deslizantes de 512x512, con la última pegada al borde de la imagen, y las
probabilidades se mezclan donde se solapan con una ponderación que da más peso al centro de
cada ventana que a sus bordes (así no quedan escalones en las uniones). Solo las imágenes más
pequeñas que una ventana se rellenan por reflejo, y el relleno no cuenta en los porcentajes.

Salida: cada ejecución crea una carpeta nueva --salida/inferencia_n, donde n es el nº de carpetas y
archivos que hay dentro de --salida en ese momento. Si ese nombre ya existe, da error y no hace nada.
Dentro de inferencia_n:
    <imagen original>      copia de cada imagen procesada
    porcentajes.csv        % de cada clase en toda la imagen (media de sus píxeles)
    --mascara [OVERLAY]    <nombre>_mascara.png: clase dominante de cada píxel, coloreada, y
                           <nombre>_overlay.png: esa máscara sobre la imagen original. OVERLAY es la
                           opacidad de la máscara (0-1, o 0-100 como porcentaje); sin valor, 0.5.
                           Ambas llevan a la derecha una leyenda con TODAS las clases.
    --mosaico              <nombre>_mosaico.png: una sola figura con la imagen y un mapa por
                           clase donde cada píxel muestra el % predicho de esa clase (0-100)
    --probs                <nombre>_probs.npy: % por píxel, forma (9, H, W), float16, en 0-100,
                           mismo orden de clases que las columnas del CSV

Requiere model_gsd_segformer.py (con el nombre que le hayas puesto: edita el import).

> python3 d6_inferencia.py  --imagen 2m_rgb_recorte.tif 
                            --gsd 2 #0.25, 0.5, 1, 2
                            --mascara 0.5 #guarda la imagen sola con leyenda, y la imagen con overlay
                            --mosaico #superpixelacion
                            --probs #npy
                            --checkpoint "entrenamientos/entrenamiento_0/checkpoints/mejor.pt" 
                            --modelo "segformer-b2-finetuned-with-LoveDA"

> python3 d6_inferencia.py  --imagen 2m_rgb_recorte.tif --gsd 2 --mascara 0.5 --mosaico --probs --checkpoint "entrenamientos/entrenamiento_0/checkpoints/mejor.pt" --modelo "segformer-b2-finetuned-with-LoveDA"
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from d5a_model_gsd_segformer import build_model   # <- cambia el nombre del módulo si lo renombraste

CLASS_SHORT_NAMES = ["arb_denso", "arb_disperso", "herbaceo", "cultivo", "suelo_desnudo",
                     "agua", "edificacion", "carretera", "fondo"]   # mismo orden que en el entrenamiento
CLASS_FULL_NAMES = ["Arbolado denso", "Arbolado disperso / matorral arbolado", "Herbáceo / pastizal",
                    "Cultivo agrícola", "Suelo desnudo / árido", "Agua", "Edificación / infraestructura",
                    "Carretera / camino", "Fondo / desconocido"]
CLASS_COLORS = np.array([(27, 94, 32), (102, 187, 106), (212, 225, 87), (249, 168, 37), (188, 170, 164),
                         (25, 118, 210), (117, 117, 117), (33, 33, 33), (255, 255, 255)], dtype=np.uint8)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
GSD_ENTRENADO = (0.25, 2.0)


def _inicios(tam: int, ventana: int, stride: int) -> list[int]:
    """Posiciones de inicio de las ventanas a lo largo de un eje. La última se pega al borde de la
    imagen (en vez de rellenar con reflejo), así todas las ventanas contienen imagen real."""
    if tam <= ventana:
        return [0]
    return list(range(0, tam - ventana, stride)) + [tam - ventana]


@torch.no_grad()
def predecir(model, img: np.ndarray, gsd: float, device, ventana=512, solape=64, batch=4):
    """img: (H, W, 3) uint8. Devuelve probabilidades (C, H, W) float32.

    Ventanas de `ventana` px separadas `ventana - solape` px y con la última pegada al borde. Cada
    ventana se pondera con una pirámide (peso máximo en el centro, mínimo en los bordes, donde la
    predicción es menos fiable), de modo que las uniones se mezclan de forma gradual. Solo si la
    imagen es menor que la ventana en algún lado se rellena por reflejo (y se recorta al final)."""
    h, w, _ = img.shape
    hp, wp = max(h, ventana), max(w, ventana)
    x = (img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    x = np.pad(x, ((0, hp - h), (0, wp - w), (0, 0)), mode="reflect")
    x = torch.from_numpy(x.transpose(2, 0, 1))                       # (3, Hp, Wp)

    stride = ventana - solape
    pos = [(y, xx) for y in _inicios(hp, ventana, stride) for xx in _inicios(wp, ventana, stride)]

    rampa = np.minimum(np.arange(1, ventana + 1), np.arange(ventana, 0, -1)).astype(np.float32)
    peso = torch.from_numpy(np.outer(rampa, rampa))                  # (V, V), siempre > 0

    acum = torch.zeros(len(CLASS_SHORT_NAMES), hp, wp)
    cuenta = torch.zeros(hp, wp)
    use_amp = device.type == "cuda"
    for i in range(0, len(pos), batch):
        grupo = pos[i:i + batch]
        lote = torch.stack([x[:, y:y + ventana, xx:xx + ventana] for y, xx in grupo]).to(device)
        g = torch.full((len(grupo),), gsd, dtype=torch.float32, device=device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(lote, g).logits
        probs = torch.softmax(logits.float(), dim=1).cpu()
        for p, (y, xx) in zip(probs, grupo):
            acum[:, y:y + ventana, xx:xx + ventana] += p * peso
            cuenta[y:y + ventana, xx:xx + ventana] += peso
    return (acum / cuenta)[:, :h, :w].numpy()                       # recorta el relleno


def guardar_con_leyenda(rgb: np.ndarray, path: Path):
    """Guarda `rgb` sin tocar ni un píxel (1 píxel de imagen = 1 píxel del PNG), con un marco fino
    FUERA de la imagen y, a su derecha, una leyenda con TODAS las clases (color y nombre),
    aparezcan o no en la imagen."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    h, w, _ = rgb.shape
    n = len(CLASS_FULL_NAMES)
    esc = max(1.0, h / 600)                       # la leyenda crece con las imágenes grandes
    pad, fila, ancho_ley = 6, int(round(30 * esc)), int(round(400 * esc))
    alto_fig = max(h + 2 * pad, int(round(n * fila + 40 * esc)))
    ancho_fig, dpi = pad + w + pad + ancho_ley, 100

    fig = plt.figure(figsize=(ancho_fig / dpi, alto_fig / dpi), dpi=dpi, facecolor="white")
    ax_img = fig.add_axes([pad / ancho_fig, 1 - (pad + h) / alto_fig, w / ancho_fig, h / alto_fig])
    ax_img.imshow(rgb, interpolation="nearest", aspect="auto")
    ax_img.add_patch(Rectangle((-1.5, -1.5), w + 2, h + 2, fill=False, edgecolor="black",
                               linewidth=0.7, clip_on=False))   # marco por fuera: distingue la clase "fondo" (blanca)
    ax_img.axis("off")

    ax_ley = fig.add_axes([(2 * pad + w) / ancho_fig, 0, ancho_ley / ancho_fig, 1])
    ax_ley.set_xlim(0, ancho_ley); ax_ley.set_ylim(alto_fig, 0); ax_ley.axis("off")
    for i, (nombre, color) in enumerate(zip(CLASS_FULL_NAMES, CLASS_COLORS)):
        y = 20 * esc + i * fila
        ax_ley.add_patch(Rectangle((14 * esc, y), 26 * esc, 20 * esc, facecolor=np.asarray(color) / 255,
                                   edgecolor="black", linewidth=0.8))
        ax_ley.text(52 * esc, y + 10 * esc, nombre, va="center", fontsize=10 * esc)
    fig.savefig(path, dpi=dpi, facecolor="white")
    plt.close(fig)


def guardar_mosaico(img: np.ndarray, probs: np.ndarray, pct: np.ndarray, titulo: str, path: Path):
    """Una sola figura: imagen original + un mapa por clase en el que cada píxel muestra el %
    predicho de esa clase. Escala común 0-100 % en todos los paneles para poder compararlos."""
    import textwrap
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h, w, _ = img.shape
    lado = 3.2
    fig, axes = plt.subplots(2, 5, figsize=(5 * lado + 1.0, 2 * lado * h / w + 1.4), squeeze=False)
    axes = axes.ravel()
    axes[0].imshow(img)
    axes[0].set_title("Imagen", fontsize=10)
    for c, nombre in enumerate(CLASS_FULL_NAMES):
        im = axes[c + 1].imshow(probs[c] * 100, cmap="viridis", vmin=0, vmax=100)
        axes[c + 1].set_title(f"{textwrap.fill(nombre, 24)}\n{pct[c]:.1f} % de la imagen", fontsize=9)
    for a in axes:
        a.axis("off")
    fig.suptitle(titulo, fontsize=11)
    fig.colorbar(im, ax=axes.tolist(), shrink=0.6, label="% de la clase en el píxel")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def gsd_del_nombre(nombre: str):
    m = re.search(r"gsd([0-9]+(?:\.[0-9]+)?)", nombre)
    return float(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--imagen"); g.add_argument("--carpeta")
    ap.add_argument("--gsd", type=float, help="m/píxel reales de la imagen")
    ap.add_argument("--modelo", default="./modelos_local/segformer-b2-loveda", help="carpeta del modelo base descargado")
    ap.add_argument("--checkpoint", default="entrenamiento_01/checkpoints/mejor.pt")
    ap.add_argument("--salida", default="inferencias", help="carpeta donde se crea inferencia_n")
    ap.add_argument("--ventana", type=int, default=512)
    ap.add_argument("--solape", type=int, default=64)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--mascara", nargs="?", const=0.5, type=float, default=None, metavar="OVERLAY",
                    help="guardar máscara y overlay con leyenda; OVERLAY = opacidad (0-1 o 0-100), por defecto 0.5")
    ap.add_argument("--mosaico", action="store_true", help="una figura con un mapa de %% por clase")
    ap.add_argument("--probs", action="store_true", help="guardar el %% por píxel (.npy, float16, 9 x H x W, en 0-100)")
    a = ap.parse_args()
    alpha = None
    if a.mascara is not None:
        alpha = a.mascara / 100 if a.mascara > 1 else a.mascara   # admite 0.3 y 30
        if not 0 <= alpha <= 1:
            raise SystemExit(f"--mascara: la opacidad debe estar entre 0 y 1 (o 0 y 100), no {a.mascara}")

    # Carpeta de esta inferencia: --salida/inferencia_n, con n = nº de carpetas y archivos que hay ya
    # en --salida. Se comprueba ANTES de cargar el modelo: si el nombre existe, no se hace nada.
    salida = Path(a.salida)
    n = len(list(salida.iterdir())) if salida.exists() else 0
    out = salida / f"inferencia_{n}"
    if out.exists():
        raise SystemExit(
            f"ERROR: ya existe {out}. Cada inferencia se guarda en --salida/inferencia_n, donde n es el nº de "
            f"carpetas y archivos que hay dentro de '{salida}' ({n} ahora mismo), y ese nombre ya está ocupado "
            f"(suele pasar si se borró alguna inferencia anterior o si hay otros archivos en esa carpeta). "
            f"No se ha hecho nada: renombra o borra '{out.name}', o usa otra carpeta con --salida.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(a.modelo, num_classes=len(CLASS_SHORT_NAMES)).to(device)
    model.load_state_dict(torch.load(a.checkpoint, map_location=device)["model"])
    model.eval()

    if a.imagen:
        rutas = [Path(a.imagen)]
    else:
        rutas = sorted(p for p in Path(a.carpeta).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not rutas:
        raise SystemExit("No hay imágenes (.jpg/.png) que procesar.")

    out.mkdir(parents=True)
    print(f"Resultados en: {out}", flush=True)
    filas = []
    for r in rutas:
        gsd = a.gsd if a.gsd is not None else gsd_del_nombre(r.name)
        if gsd is None:
            raise SystemExit(f"No sé el GSD de {r.name}: pásalo con --gsd o incluye 'gsd0.25' en el nombre.")
        if not GSD_ENTRENADO[0] <= gsd <= GSD_ENTRENADO[1]:
            print(f"AVISO: gsd={gsd} fuera del rango de entrenamiento {GSD_ENTRENADO}; el resultado es una extrapolación.")

        img = np.asarray(Image.open(r).convert("RGB"))
        h, w = img.shape[:2]
        if (h, w) != (a.ventana, a.ventana):
            if h < a.ventana or w < a.ventana:
                detalle = "es menor que la ventana en algún lado: se rellena por reflejo (el relleno no cuenta en los porcentajes)"
            else:
                detalle = "se procesa con varias ventanas que se mezclan donde se solapan, y pueden notarse pequeñas diferencias en las uniones"
            print(f"⚠️  AVISO: {r.name} mide {w}x{h} px y --ventana es {a.ventana}: {detalle}.", flush=True)
        shutil.copy2(r, out / r.name)
        probs = predecir(model, img, gsd, device, a.ventana, a.solape, a.batch)
        pct = probs.mean(axis=(1, 2)) * 100

        fila = {"imagen": r.name, "gsd": gsd, **{n: round(float(v), 2) for n, v in zip(CLASS_SHORT_NAMES, pct)},
                "clase_dominante": CLASS_SHORT_NAMES[int(pct.argmax())]}
        filas.append(fila)
        print(f"{r.name} (gsd {gsd}): " + " | ".join(f"{n} {v:.1f}%" for n, v in zip(CLASS_SHORT_NAMES, pct) if v >= 0.05), flush=True)

        if alpha is not None:
            mascara = CLASS_COLORS[probs.argmax(0)]
            overlay = ((1 - alpha) * img.astype(np.float32) + alpha * mascara.astype(np.float32)).round().astype(np.uint8)
            guardar_con_leyenda(mascara, out / f"{r.stem}_mascara.png")
            guardar_con_leyenda(overlay, out / f"{r.stem}_overlay.png")
        if a.mosaico:
            guardar_mosaico(img, probs, pct, f"{r.name} | gsd {gsd} m/px", out / f"{r.stem}_mosaico.png")
        if a.probs:
            np.save(out / f"{r.stem}_probs.npy", (probs * 100).astype(np.float16))

    pd.DataFrame(filas).to_csv(out / "porcentajes.csv", index=False)
    print(f"\nGuardado en {out}/porcentajes.csv")


if __name__ == "__main__":
    main()
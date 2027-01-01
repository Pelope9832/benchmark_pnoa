"""
Fine-tuning del SegFormer (pre-entrenado en LoveDA) con etiquetas blandas
(fracción de cada clase por píxel) y el GSD como entrada auxiliar.

Uso (desde la carpeta que CONTIENE dataset_multi_gsd, porque las rutas
del manifest son relativas):
    nohup python3 -u d5b_entrenar.py > salida_5_entrenamiento.log 2>&1 &

Necesita en la misma carpeta: model_gsd_segformer.py y split_config.py.

Salidas en OUTPUT_DIR:
    metricas.csv            una fila por época (pérdidas, métricas, por GSD, por clase)
    curvas.png              gráficas, se regeneran cada época
    checkpoints/mejor.pt    mejor época según val_soft_miou
    checkpoints/ultimo.pt   última época (sirve para RESUME)
    metricas_test.csv       evaluación final en test: global, por GSD y por zona
    config.json             copia de la configuración usada

Métricas (val y test):
    soft_miou    IoU difuso por clase = sum(min(pred,real)) / sum(max(pred,real)),
                 con pred = softmax. Es la métrica "de verdad" con etiquetas blandas.
    hard_miou    mIoU clásico (argmax contra argmax), solo como referencia.
    comp_mae_pp  error medio, en puntos porcentuales, entre el % de cada clase
                 predicho y el real en cada parche (la composición que usas).
"""

from __future__ import annotations

import os
import json
import math
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from d5a_model_gsd_segformer import build_model
from d4_split_config import assign_split, resumen_split

# ============================== CONFIGURACIÓN ==============================
MANIFEST_PATH = "dataset_multi_gsd/manifest_nuevo.csv"   # si trae columna 'split' se ignora y se recalcula con split_config.py
DATA_ROOT = "."                                    # las rutas img_path/lbl_path del manifest son relativas a esta carpeta
MODEL_PATH = "segformer-b2-finetuned-with-LoveDA" # carpeta local del modelo descargado

OUTPUT_DIR_DAD = "entrenamientos"
OUTPUT_DIR = os.path.join(OUTPUT_DIR_DAD, rf"entrenamiento_{len(os.listdir(OUTPUT_DIR_DAD))}"  )                  # cambia el nombre en cada experimento para no pisar resultados

NUM_CLASSES = 9
CLASS_SHORT_NAMES = ["arb_denso", "arb_disperso", "herbaceo", "cultivo", "suelo_desnudo",
                     "agua", "edificacion", "carretera", "fondo"]   # mismo orden que TARGET_CLASSES del generador
GSDS_ESPERADOS = [0.25, 0.5, 1.0, 2.0]             # solo para las columnas por GSD del CSV

EPOCHS = 40
PATIENCE = 8                  # épocas sin mejorar val_soft_miou antes de parar
BATCH_SIZE = 8                # sube a 16 si el pico de memoria impreso lo permite
EVAL_BATCH_SIZE = 8
NUM_WORKERS = 4               # sube si tienes más CPUs (nproc)

LR_PRETRAINED = 6e-5          # encoder + decoder pre-entrenados
LR_NEW_HEAD = 6e-4            # clasificador nuevo + embedding de GSD (parten de cero)
WEIGHT_DECAY = 0.01
WARMUP_STEPS = 300
POLY_POWER = 1.0
GRAD_CLIP = 1.0
CONGELAR_ENCODER_EPOCAS = 0   # >0: el encoder no se entrena durante esas primeras épocas

AUGMENT = True                # giros y volteos (8 simetrías); NO se altera la escala, para no falsear el GSD
USE_BF16 = True
EVALUAR_TEST_AL_FINAL = True
RESUME = False                # True: continúa desde checkpoints/ultimo.pt
PRINT_EVERY = 50              # iteraciones entre líneas de progreso en el log
SEED = 42
# ===========================================================================

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ParchesDataset(Dataset):
    def __init__(self, df: pd.DataFrame, augment: bool):
        self.img_paths = df["img_path"].tolist()
        self.lbl_paths = df["lbl_path"].tolist()
        self.gsds = df["gsd"].astype(float).tolist()
        self.zonas = df["zone"].tolist()
        self.augment = augment
        self.root = Path(DATA_ROOT)

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, i):
        img = np.asarray(Image.open(self.root / self.img_paths[i]).convert("RGB"), dtype=np.float32) / 255.0
        img = (img - IMAGENET_MEAN) / IMAGENET_STD                       # (H, W, 3)
        lbl = np.load(self.root / self.lbl_paths[i]).astype(np.float32, copy=False)  # (H, W, C)

        if self.augment:
            k = random.randint(0, 3)
            img, lbl = np.rot90(img, k, axes=(0, 1)), np.rot90(lbl, k, axes=(0, 1))
            if random.random() < 0.5:
                img, lbl = img[:, ::-1], lbl[:, ::-1]

        return {
            "image": torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))),
            "label": torch.from_numpy(np.ascontiguousarray(lbl.transpose(2, 0, 1))),
            "gsd": torch.tensor(self.gsds[i], dtype=torch.float32),
            "zone": self.zonas[i],
        }


class Acc:
    """Acumula estadísticas de un conjunto de parches (se puede fusionar con otro)."""

    def __init__(self, c: int):
        self.c = c
        self.inter = torch.zeros(c, dtype=torch.float64)
        self.union = torch.zeros(c, dtype=torch.float64)
        self.conf = torch.zeros(c, c, dtype=torch.int64)       # filas = real, columnas = predicho
        self.comp_abs = torch.zeros(c, dtype=torch.float64)
        self.loss_sum = 0.0
        self.n = 0

    def update(self, probs, target, loss_img):
        self.inter += torch.minimum(probs, target).sum((0, 2, 3)).double().cpu()
        self.union += torch.maximum(probs, target).sum((0, 2, 3)).double().cpu()
        idx = target.argmax(1).flatten() * self.c + probs.argmax(1).flatten()
        self.conf += torch.bincount(idx, minlength=self.c * self.c).reshape(self.c, self.c).cpu()
        self.comp_abs += (probs.mean((2, 3)) - target.mean((2, 3))).abs().sum(0).double().cpu()
        self.loss_sum += loss_img.sum().item()
        self.n += probs.shape[0]

    def merge(self, o: "Acc"):
        self.inter += o.inter
        self.union += o.union
        self.conf += o.conf
        self.comp_abs += o.comp_abs
        self.loss_sum += o.loss_sum
        self.n += o.n

    def summary(self) -> dict:
        soft_c = self.inter / self.union.clamp(min=1e-9)
        tp = torch.diag(self.conf).double()
        den = tp + (self.conf.sum(0).double() - tp) + (self.conf.sum(1).double() - tp)
        hard_c = tp / den.clamp(min=1)
        return {
            "n_parches": self.n,
            "loss": self.loss_sum / max(self.n, 1),
            "soft_miou": soft_c[self.union > 0].mean().item(),
            "hard_miou": hard_c[den > 0].mean().item(),
            "comp_mae_pp": (self.comp_abs / max(self.n, 1)).mean().item() * 100,
            "soft_iou_clase": soft_c.tolist(),
        }


@torch.no_grad()
def evaluate(model, loader, device, use_amp):
    model.eval()
    por_gsd, por_zona = {}, {}
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True)
        g = batch["gsd"].to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(x, g).logits
        logp = torch.log_softmax(logits.float(), dim=1)
        loss_img = -(y * logp).sum(1).mean(dim=(1, 2))   # (B,)
        probs = logp.exp()

        for gv in torch.unique(g).tolist():
            m = g == gv
            por_gsd.setdefault(round(gv, 4), Acc(NUM_CLASSES)).update(probs[m], y[m], loss_img[m])
        zonas = np.array(batch["zone"])
        for z in set(batch["zone"]):
            m = torch.from_numpy(zonas == z).to(device)
            por_zona.setdefault(z, Acc(NUM_CLASSES)).update(probs[m], y[m], loss_img[m])

    total = Acc(NUM_CLASSES)
    for a in por_gsd.values():
        total.merge(a)
    return total, por_gsd, por_zona


def fila_resumen(nombre: str, acc: Acc) -> dict:
    s = acc.summary()
    fila = {"grupo": nombre, "n_parches": s["n_parches"], "loss": s["loss"], "soft_miou": s["soft_miou"],
            "hard_miou": s["hard_miou"], "comp_mae_pp": s["comp_mae_pp"]}
    for nombre_clase, v in zip(CLASS_SHORT_NAMES, s["soft_iou_clase"]):
        fila[f"iou_{nombre_clase}"] = v
    return fila


def comprobar_muestra(df: pd.DataFrame, n: int = 5):
    """Falla pronto y con mensaje claro si las rutas, tamaños o etiquetas no cuadran."""
    for i in np.linspace(0, len(df) - 1, n).astype(int):
        r = df.iloc[i]
        img_p, lbl_p = Path(DATA_ROOT) / r["img_path"], Path(DATA_ROOT) / r["lbl_path"]
        for p in (img_p, lbl_p):
            if not p.exists():
                raise FileNotFoundError(f"No existe {p}. ¿Estás lanzando desde la carpeta que contiene dataset_multi_gsd?")
        lbl = np.load(lbl_p)
        w, h = Image.open(img_p).size
        assert lbl.shape == (h, w, NUM_CLASSES), f"Etiqueta {lbl.shape} vs imagen {(h, w)} y {NUM_CLASSES} clases: {lbl_p}"
        assert abs(float(lbl.sum(-1).mean()) - 1.0) < 1e-2, f"La etiqueta no suma 1 por píxel: {lbl_p}"


def guardar_curvas(history: list[dict], path: Path):
    h = pd.DataFrame(history)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ax[0].plot(h["epoch"], h["train_loss"], label="train"); ax[0].plot(h["epoch"], h["val_loss"], label="val")
    ax[0].set_title("Pérdida (soft cross-entropy)"); ax[0].legend()
    ax[1].plot(h["epoch"], h["val_soft_miou"], label="soft mIoU"); ax[1].plot(h["epoch"], h["val_hard_miou"], label="mIoU duro")
    ax[1].set_title("Validación"); ax[1].legend()
    for g in GSDS_ESPERADOS:
        col = f"val_soft_miou_gsd{g}"
        if col in h:
            ax[2].plot(h["epoch"], h[col], label=f"gsd {g}")
    ax[2].set_title("Soft mIoU de validación por GSD"); ax[2].legend()
    for a in ax:
        a.set_xlabel("época"); a.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close(fig)


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = USE_BF16 and device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    print(f"Dispositivo: {device} | bf16: {use_amp}", flush=True)

    out = Path(OUTPUT_DIR)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in globals().items() if k.isupper()}
    (out / "config.json").write_text(json.dumps(
        cfg, indent=2, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))

    # ---- datos ----
    manifest = assign_split(pd.read_csv(MANIFEST_PATH).drop(columns="split", errors="ignore"))
    print(resumen_split(manifest).to_string(), flush=True)
    train_df, val_df, test_df = (manifest[manifest["split"] == s] for s in ("train", "val", "test"))
    if len(train_df) == 0 or len(val_df) == 0:
        raise RuntimeError("train o val vacíos: revisa split_config.py y el manifest")
    comprobar_muestra(train_df)
    print(f"parches -> train: {len(train_df)} | val: {len(val_df)} | test: {len(test_df)}", flush=True)

    pin = device.type == "cuda"
    train_loader = DataLoader(ParchesDataset(train_df, AUGMENT), batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=pin, drop_last=True,
                              persistent_workers=NUM_WORKERS > 0)
    val_loader = DataLoader(ParchesDataset(val_df, False), batch_size=EVAL_BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=pin, persistent_workers=NUM_WORKERS > 0)

    # ---- modelo y optimizador (LR diferencial) ----
    model = build_model(MODEL_PATH, num_classes=NUM_CLASSES).to(device)
    nuevos = list(model.decode_head.classifier.parameters()) + list(model.gsd_embed.parameters())
    ids_nuevos = {id(p) for p in nuevos}
    preentrenados = [p for p in model.parameters() if id(p) not in ids_nuevos]
    optimizer = torch.optim.AdamW(
        [{"params": preentrenados, "lr": LR_PRETRAINED}, {"params": nuevos, "lr": LR_NEW_HEAD}],
        weight_decay=WEIGHT_DECAY)

    total_steps = EPOCHS * len(train_loader)

    def lr_lambda(step):  # warmup lineal + decaimiento polinómico
        if step < WARMUP_STEPS:
            return (step + 1) / WARMUP_STEPS
        prog = (step - WARMUP_STEPS) / max(1, total_steps - WARMUP_STEPS)
        return max(0.0, 1.0 - prog) ** POLY_POWER

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ---- reanudar ----
    history, start_epoch, best, sin_mejora = [], 0, -1.0, 0
    ultimo, mejor_path, hist_path = out / "checkpoints/ultimo.pt", out / "checkpoints/mejor.pt", out / "metricas.csv"
    if RESUME and ultimo.exists():
        ck = torch.load(ultimo, map_location=device)
        model.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["optimizer"]); scheduler.load_state_dict(ck["scheduler"])
        start_epoch, best, sin_mejora = ck["epoch"] + 1, ck["best"], ck["sin_mejora"]
        if hist_path.exists():
            history = pd.read_csv(hist_path).to_dict("records")
        print(f"Reanudando desde la época {start_epoch + 1} (mejor soft_miou hasta ahora: {best:.4f})", flush=True)

    # ---- entrenamiento ----
    for epoch in range(start_epoch, EPOCHS):
        for p in model.segformer.parameters():
            p.requires_grad = epoch >= CONGELAR_ENCODER_EPOCAS
        model.train()
        t0, loss_acum, n_it = time.time(), 0.0, 0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        for it, batch in enumerate(train_loader):
            x = batch["image"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            g = batch["gsd"].to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = model(x, g, labels=y).loss
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"Pérdida no finita en época {epoch + 1}, iteración {it}: baja los LR o revisa los datos")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            scheduler.step()

            loss_acum += loss.item(); n_it += 1
            if (it + 1) % PRINT_EVERY == 0:
                print(f"  ep {epoch + 1} it {it + 1}/{len(train_loader)} loss {loss_acum / n_it:.4f} "
                      f"({n_it / (time.time() - t0):.2f} it/s)", flush=True)

        total, por_gsd, _ = evaluate(model, val_loader, device, use_amp)
        s = total.summary()
        row = {"epoch": epoch + 1, "train_loss": loss_acum / max(n_it, 1), "val_loss": s["loss"],
               "val_soft_miou": s["soft_miou"], "val_hard_miou": s["hard_miou"], "val_comp_mae_pp": s["comp_mae_pp"],
               "lr_pretrained": optimizer.param_groups[0]["lr"], "lr_head": optimizer.param_groups[1]["lr"],
               "segundos": time.time() - t0}
        for g in GSDS_ESPERADOS:
            row[f"val_soft_miou_gsd{g}"] = por_gsd[g].summary()["soft_miou"] if g in por_gsd else float("nan")
        for nombre, v in zip(CLASS_SHORT_NAMES, s["soft_iou_clase"]):
            row[f"val_iou_{nombre}"] = v
        history.append(row)
        pd.DataFrame(history).to_csv(hist_path, index=False)
        guardar_curvas(history, out / "curvas.png")

        mejora = s["soft_miou"] > best + 1e-4
        if mejora:
            best, sin_mejora = s["soft_miou"], 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_soft_miou": best}, mejor_path)
        else:
            sin_mejora += 1
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "epoch": epoch, "best": best, "sin_mejora": sin_mejora}, ultimo)

        mem = f" | pico mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB" if device.type == "cuda" else ""
        print(f"Época {epoch + 1}/{EPOCHS} | train {row['train_loss']:.4f} | val {s['loss']:.4f} | soft_mIoU {s['soft_miou']:.4f} "
              f"| mIoU duro {s['hard_miou']:.4f} | err. composición {s['comp_mae_pp']:.2f} pp | {row['segundos']:.0f}s{mem}"
              f"{'  *mejor*' if mejora else ''}", flush=True)

        if sin_mejora >= PATIENCE:
            print(f"Early stopping: {PATIENCE} épocas sin mejorar.", flush=True)
            break

    # ---- test final con el mejor checkpoint ----
    if EVALUAR_TEST_AL_FINAL and len(test_df) > 0:
        model.load_state_dict(torch.load(mejor_path, map_location=device)["model"])
        test_loader = DataLoader(ParchesDataset(test_df, False), batch_size=EVAL_BATCH_SIZE, shuffle=False,
                                 num_workers=NUM_WORKERS, pin_memory=pin)
        total, por_gsd, por_zona = evaluate(model, test_loader, device, use_amp)
        filas = [fila_resumen("global", total)]
        filas += [fila_resumen(f"gsd={g}", a) for g, a in sorted(por_gsd.items())]
        filas += [fila_resumen(f"zona={z}", a) for z, a in sorted(por_zona.items())]
        res = pd.DataFrame(filas)
        res.to_csv(out / "metricas_test.csv", index=False)
        print("\n=== TEST (mejor checkpoint) ===")
        print(res[["grupo", "n_parches", "loss", "soft_miou", "hard_miou", "comp_mae_pp"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
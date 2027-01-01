# -*- coding: utf-8 -*-
"""
00_descargar_modelos.py
=======================

Descarga de Hugging Face los pesos de los modelos del catálogo
(benchmark_comun.CATALOGO) a `modelos/<nombre>/`. Es el único script que
necesita red; los demás trabajan sin conexión.

CÓMO EJECUTARLO
---------------
1. Elige qué descargar con MODELOS_A_DESCARGAR (abajo).
2. CHMv2 (facebook/dinov3-vitl16-chmv2-dpt-head) tiene acceso restringido:
   entra en su ficha de Hugging Face, acepta las condiciones y pon tu token
   en la variable de entorno HF_TOKEN (o ejecuta antes `huggingface-cli login`).
3. python 00_descargar_modelos.py
   Es reanudable: lo ya descargado no se vuelve a bajar.
4. Si la máquina del benchmark no tiene red, ejecútalo en otra y copia la
   carpeta `modelos/` entera.

Al terminar imprime qué paquetes de Python necesita cada familia. Los modelos
que no usan transformers (DA3, UniDepth, MoGe, Metric3D) traen dependencias
propias y conviene instalarlos en entornos aparte; mira el README.

Tamaños orientativos: los ViT-Large rondan 1,3 GB cada uno, Depth Pro unos
4 GB y Marigold (solo fp16) unos 2,5 GB. Con todo, del orden de 25 GB.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import benchmark_comun as bc

# =============================================================================
# CONFIGURACIÓN
# =============================================================================

# "prioridad1" (imprescindibles), "prioridad2" (más recomendados), "todos",
# o una lista de nombres del catálogo.
MODELOS_A_DESCARGAR = "prioridad2"

CLONAR_CODIGO_METRIC3D = True     # su código se usa por torch.hub en local

# El código que no está en Hugging Face se clona AQUÍ (máquina con red) y se
# copia a la máquina del benchmark, donde se instala desde la carpeta copiada,
# sin git. Los pasos completos están en el README.
PAQUETES = {
    "hf": "pip install -U transformers accelerate",
    "marigold": "pip install -U diffusers accelerate",
    "da3": ("git clone https://github.com/ByteDance-Seed/Depth-Anything-3   "
            "-> copiar y `pip install ./Depth-Anything-3` (entorno aparte: numpy<2)"),
    "unidepth": ("git clone https://github.com/lpiccinelli-eth/UniDepth   "
                 "-> copiar y `pip install ./UniDepth`"),
    "moge": ("git clone https://github.com/microsoft/MoGe   -> copiar y "
             "`pip install --no-deps ./MoGe` (sus tres dependencias de git van "
             "aparte, como wheels: ver README)"),
    "metric3d": "pip install mmengine timm      (el código se clona en modelos/codigo/)",
}

# =============================================================================


def _seleccion() -> list[str]:
    if isinstance(MODELOS_A_DESCARGAR, (list, tuple)):
        return list(MODELOS_A_DESCARGAR)
    limite = {"todos": 9, "prioridad1": 1, "prioridad2": 2}[MODELOS_A_DESCARGAR]
    return [m for m, c in bc.CATALOGO.items() if c.get("prioridad", 3) <= limite]


def main() -> int:
    bc.titulo("00 · DESCARGA DE MODELOS")
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("Falta huggingface_hub:  pip install -U huggingface_hub")
        return 1
    token = os.environ.get("HF_TOKEN") or None
    estado, familias = [], set()
    for nombre in _seleccion():
        cfg = bc.CATALOGO[nombre]
        if not cfg.get("hf"):
            continue
        familias.add(cfg["adaptador"])
        destino = bc.ruta_modelo(nombre)
        print(f"\n--- {nombre}  <-  {cfg['hf']}")
        try:
            snapshot_download(repo_id=cfg["hf"], local_dir=str(destino),
                              allow_patterns=cfg.get("archivos"), token=token)
            estado.append((nombre, "ok", str(destino)))
        except Exception as exc:
            motivo = f"{type(exc).__name__}: {str(exc).splitlines()[0][:160]}"
            if type(exc).__name__ == "GatedRepoError" or "gated" in str(exc).lower() \
                    or "401" in str(exc):
                motivo += ("  -> acceso restringido: acepta las condiciones en "
                           f"https://huggingface.co/{cfg['hf']} y define HF_TOKEN.")
            estado.append((nombre, "FALLO", motivo))
            print(f"    {motivo}")

    if CLONAR_CODIGO_METRIC3D and "metric3d" in familias:
        repo = Path(bc.CARPETA_CODIGO) / "Metric3D"
        if not (repo / "hubconf.py").exists():
            repo.parent.mkdir(parents=True, exist_ok=True)
            print(f"\nClonando el código de Metric3D en {repo}")
            r = subprocess.run(["git", "clone", "--depth", "1",
                                "https://github.com/YvanYin/Metric3D", str(repo)])
            if r.returncode != 0:
                print("    No se ha podido clonar; hazlo a mano.")

    bc.titulo("RESUMEN")
    for nombre, est, detalle in estado:
        print(f"  {est:5s}  {nombre:28s} {detalle}")
    print("\nPaquetes que necesita cada familia descargada:")
    for fam in sorted(familias):
        print(f"  {fam:9s} {PAQUETES.get(fam, '')}")
    print("\nTu fine-tuning no se descarga: 01_inferencia.py busca solo las "
          "carpetas de m3 en ENTRENAMIENTOS (benchmark_comun.py).")
    print("Siguiente paso: python 01_inferencia.py  (primero con SOLO_COMPROBAR = True)")
    return 1 if any(e == "FALLO" for _, e, _ in estado) else 0


if __name__ == "__main__":
    sys.exit(main())

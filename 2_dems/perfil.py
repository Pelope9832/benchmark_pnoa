"""
perfil.py: permite cambiar variables de configuración de m1, m2 y m3 desde un archivo aparte, sin tocar los scripts.

    PERFIL=perfil_90gb.json python3 -u m1_mds_y_mdt.py > salida_m1.log 2>&1

Sin la variable de entorno PERFIL no hace nada: cada script usa sus valores de siempre.

El archivo es un JSON con una sección por script (su nombre sin .py) y, dentro, las variables en MAYÚSCULAS que se quieren cambiar:

    {"m2_parches_terreno": {"COMPRIMIR_ETIQUETAS": true}}

Una variable que no exista en el script es un ERROR (protege de erratas). Las claves que empiezan por "_" se ignoran (sirven de comentario).
Cada script imprime al arrancar lo que el perfil le ha cambiado. El benchmark (benchmark_pnoa/benchmark_comun.py) lee el mismo archivo,
sección "benchmark_comun".
"""

import json
import os
from pathlib import Path


def aplicar(variables, seccion):
    """Sobrescribe en `variables` (el globals() del script) lo que diga la sección `seccion` del archivo de PERFIL."""
    ruta = os.environ.get("PERFIL", "").strip()
    if not ruta:
        return {}
    if not Path(ruta).exists():
        raise SystemExit(f"ERROR: PERFIL={ruta} no existe (ruta relativa a la carpeta desde la que lanzas el script).")
    cambios = {k: v for k, v in json.loads(Path(ruta).read_text(encoding="utf-8")).get(seccion, {}).items() if not k.startswith("_")}
    desconocidas = [k for k in cambios if k not in variables]
    if desconocidas:
        raise SystemExit(f"ERROR: el perfil {ruta} cambia variables que no existen en {seccion}: {desconocidas}")
    for k, v in cambios.items():
        if isinstance(variables[k], Path) and isinstance(v, str):      # JSON no tiene rutas ni tuplas: se convierten al tipo original
            v = Path(v)
        elif isinstance(variables[k], tuple) and isinstance(v, list):
            v = tuple(v)
        antes, ahora = repr(variables[k]), repr(v)
        corto = lambda s: s if len(s) <= 90 else s[:87] + "..."      # noqa: E731
        print(f"[perfil {Path(ruta).name}] {k}: {corto(antes)} -> {corto(ahora)}", flush=True)
        variables[k] = v
    return cambios

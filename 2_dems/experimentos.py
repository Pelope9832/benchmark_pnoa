"""
experimentos.py: lanza EN COLA todos los experimentos del artículo y prepara la carpeta de entrega.

No sustituye a m3 ni al benchmark: solo escribe un perfil por experimento (ver perfil.py) y los llama con él. Cada experimento vive en
RAIZ_EXPERIMENTOS/<nombre>/ con su perfil, sus registros, sus entrenamientos y sus resultados, así que ninguno pisa a otro y lo ya hecho
se salta al relanzar. Si se corta la luz, vuelve a lanzar el mismo comando.

Qué lanza, por este orden (el orden es la prioridad):
    B_todos           benchmark de los modelos SIN ajustar sobre todos los parches (la calibración P1 deja fuera la zona evaluada)
    C0_zona_nueva     las redes ajustadas del 15 de diciembre (ENTRENAMIENTOS_BLOQUES) evaluadas en la zona que no vieron (ZONA_NUEVA)
    C_fold1..3        ajuste fino dejando fuera las zonas de cada reparto (FOLDS) y evaluación en ellas; ZONA_VAL elige la época
    X_sin_gsd         ablación: sin el embedding de GSD                      (reparto fold1)
    S_seed43, 44      mismas condiciones que C_fold1 con otra semilla
    X_sin_pendiente   ablación: sin el término de pendiente en la pérdida    (reparto fold1)
    X_dav2_base/small ablación: Depth Anything V2 Base y Small               (reparto fold1)

Uso (desde 2_dems/, donde está m3_entrenar_terreno.py, con el entorno .venv_a activado; el benchmark está en ../3_benchmark_pnoa):
    python3 experimentos.py --lista              # qué hay y en qué estado está; no ejecuta nada
    nohup python3 -u experimentos.py > cola.log 2>&1 &      # ejecuta todo lo pendiente, en orden
    python3 experimentos.py C_fold1 X_sin_gsd    # solo esos
    python3 experimentos.py --reintentar         # como el primero, pero aparta a fallidos/ los entrenamientos que quedaron a medias
    python3 experimentos.py --empaquetar         # crea ENTREGA/ con todo lo que hay que subir (sin cachés ni checkpoints)
    PERFIL=perfil_90gb.json python3 experimentos.py ...     # con tu perfil base: sus secciones se copian a cada experimento

Un experimento que falla NO detiene la cola: se anota y se sigue con el siguiente. Al final se imprime el resumen.
El perfil base también puede cambiar las variables de ESTE script con una sección "experimentos".
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# ============================== CONFIGURACIÓN ==============================
RAIZ_EXPERIMENTOS = "experimentos"            # aquí se crea una carpeta por experimento
ENTREGA = "entrega_articulo"                  # carpeta que crea --empaquetar
CARPETA_BENCHMARK = "../3_benchmark_pnoa"      # relativa a la carpeta de este script (2_dems)
CARPETA_MODELOS = "/home/jovyan/A10_benchmark_depth/modelos"   # la misma que CARPETA_MODELOS de benchmark_comun.py
PYTHON_DA3 = "/home/jovyan/A10_benchmark_depth/.venv_b/bin/python"   # Depth Anything 3 solo carga en este entorno
MODELOS_DA3 = ["da3_mono_large", "da3_metric_large"]           # se infieren con PYTHON_DA3; el resto, con el Python que lanza este script
SCRIPT_ENTRENAMIENTO = "m3_entrenar_terreno.py"
DATASET = "dataset_terrenov4"                 # solo para copiar manifest.csv y bloques.csv a la entrega
ENTRENAMIENTOS_BLOQUES = "entrenamientos_dem"  # los entrenamientos por bloques ya hechos (los usa C0_zona_nueva)

ZONA_NUEVA = "A_sierra_nevada"                # zona que los entrenamientos por bloques no vieron
ZONA_VAL = ["1_maranosa"]                     # nunca es test ni entrenamiento en los repartos: elige la época y calibra P1
FOLDS = {                                     # zonas de TEST de cada reparto; entre los tres, cada zona es test una vez
    "fold1": ["5_sierra_cazorla", "7_desierto_tabernas", "8_tablas_daimiel"],
    "fold2": ["2_valsain", "6_monegros", "9_donana"],
    "fold3": ["3_selva_irati", "4_monfrague", "A_sierra_nevada"],
}
GEOMETRIAS_FOLD = {"fold1": ["ndsm", "mdt05", "mds"], "fold2": ["ndsm", "mdt05"], "fold3": ["ndsm", "mdt05"]}
FOLD_REFERENCIA = "fold1"                     # reparto de las semillas y las ablaciones
GEOMETRIAS_EXTRA = ["ndsm", "mdt05"]          # geometrías de las semillas y las ablaciones
SEMILLA_BASE = 42
SEMILLAS_EXTRA = [43, 44]
ABLACIONES = {                                # nombre -> variables de m3 que cambian respecto a C_fold1
    "sin_gsd": {"USAR_GSD": False},
    "sin_pendiente": {"LAMBDA_PENDIENTE": {"ndsm": 0.0, "mds": 0.0, "mdt05": 0.0, "mdt1": 0.0}},
    "dav2_base": {"MODEL_PATH": CARPETA_MODELOS + "/dav2_base"},
    "dav2_small": {"MODEL_PATH": CARPETA_MODELOS + "/dav2_small"},
}
ORDEN = ["B_todos", "C0_zona_nueva", "C_fold1", "C_fold2", "C_fold3", "X_sin_gsd", "S_seed43", "S_seed44",
         "X_sin_pendiente", "X_dav2_base", "X_dav2_small"]   # lo que no esté aquí va al final

COMPRIMIR_CACHE = True                        # caché de predicciones comprimida (B_todos ocupa decenas de GB sin comprimir)
MAX_PARCHES_BENCHMARK = None                  # tope de parches por zona en el benchmark; None = todos. Se impone siempre, aunque el
                                              # perfil base (p. ej. perfil_90gb.json) traiga otro MAX_PARCHES_POR_ZONA. Si falta disco: {"test": 500}
PERMITIR_CPU = False                          # True solo para pruebas del propio script
MAX_MB_ZIP = 25                               # --empaquetar avisa de los zip que pasen de este tamaño
# ===========================================================================

RAIZ = Path(__file__).resolve().parent


# ------------------------------- modo interno: una pasada del benchmark -------------------------------

def _benchmark_interno(argumentos):
    """Se ejecuta en un proceso aparte, dentro de CARPETA_BENCHMARK y con PERFIL ya puesto: 01 -> 02 -> 03."""
    import importlib.util
    a = json.loads(argumentos)
    aqui = Path.cwd()
    sys.path.insert(0, str(aqui))
    sys.argv = [sys.argv[0]]
    import benchmark_comun as bc

    def cargar(nombre):
        clave = "script_" + nombre.replace(".py", "")
        spec = importlib.util.spec_from_file_location(clave, aqui / nombre)
        modulo = importlib.util.module_from_spec(spec)
        sys.modules[clave] = modulo
        spec.loader.exec_module(modulo)
        return modulo

    ajustados = [n for n, c in bc.CATALOGO.items() if c.get("adaptador") == "finetuning"]
    if a["modelos"] == "sin_finetuning":
        modelos = [n for n in bc.CATALOGO if n not in ajustados]
    elif a["modelos"] == "finetuning":
        modelos = [n for n in ajustados if bc.ruta_modelo(n) is not None]
        if not modelos:
            print(f"ERROR: no hay ningún entrenamiento evaluable en {bc.ENTRENAMIENTOS} (tiene que haber exactamente una carpeta "
                  "entrenamiento_N_geometrico_X con checkpoints/mejor.pt por geometría).", flush=True)
            return 1
        modelos.append("base_luminancia")
    else:
        modelos = a["modelos"]
    modelos = [m for m in modelos if m not in a.get("excluir", [])]
    print(f"Modelos de esta pasada: {modelos}", flush=True)
    inferencia = cargar("01_inferencia.py")
    inferencia.MODELOS_A_EJECUTAR = modelos
    inferencia.PERMITIR_PARTICION_DISTINTA = bool(a.get("permitir_particion_distinta", False))
    if a.get("permitir_cpu"):
        inferencia.PERMITIR_CPU = True
    if a.get("solo_inferencia"):
        return int(inferencia.main())
    for paso, modulo in (("01", inferencia), ("02", None), ("03", None)):
        if modulo is None:
            modulo = cargar("02_evaluacion.py" if paso == "02" else "03_figuras_e_informe.py")
        codigo = modulo.main()
        if codigo != 0:
            print(f"ERROR: el paso {paso} del benchmark terminó con código {codigo}.", flush=True)
            return int(codigo) or 1
    return 0


if len(sys.argv) >= 3 and sys.argv[1] == "--interno":
    sys.exit(_benchmark_interno(sys.argv[2]))

import perfil  # noqa: E402  (después del modo interno, que se ejecuta desde otra carpeta)

perfil.aplicar(globals(), "experimentos")


# ------------------------------- definición de los experimentos -------------------------------

def definir():
    """Lista de experimentos: nombre, geometrías a entrenar, cambios de m3 y la pasada del benchmark que les toca."""
    lista = [
        {"nombre": "B_todos", "entrenar": [], "m3": {},
         "bench": {"modo": "columna", "modelos": "sin_finetuning"}},
        {"nombre": "C0_zona_nueva", "entrenar": [], "m3": {},
         "bench": {"modo": "zonas", "test": [ZONA_NUEVA], "modelos": "finetuning", "entrenamientos": ENTRENAMIENTOS_BLOQUES,
                   "permitir_particion_distinta": True}},
    ]

    def con_entrenamiento(nombre, fold, geometrias, m3):
        lista.append({"nombre": nombre, "entrenar": list(geometrias),
                      "m3": {"MODO_PARTICION": "zonas", "ZONAS_TEST": FOLDS[fold], "ZONAS_VAL": ZONA_VAL, "SEED": SEMILLA_BASE,
                             "BORRAR_ULTIMO_AL_TERMINAR": True, **m3},
                      "bench": {"modo": "zonas", "test": FOLDS[fold], "modelos": "finetuning"}})

    for fold in FOLDS:
        con_entrenamiento(f"C_{fold}", fold, GEOMETRIAS_FOLD[fold], {})
    for semilla in SEMILLAS_EXTRA:
        con_entrenamiento(f"S_seed{semilla}", FOLD_REFERENCIA, GEOMETRIAS_EXTRA, {"SEED": semilla})
    for nombre, cambios in ABLACIONES.items():
        con_entrenamiento(f"X_{nombre}", FOLD_REFERENCIA, GEOMETRIAS_EXTRA, cambios)
    pos = {n: i for i, n in enumerate(ORDEN)}
    return sorted(lista, key=lambda e: pos.get(e["nombre"], len(pos)))


def carpeta(exp):
    return RAIZ / RAIZ_EXPERIMENTOS / exp["nombre"]


def perfil_base():
    ruta = os.environ.get("PERFIL", "").strip()
    if not ruta:
        return {}
    base = json.loads(Path(ruta).read_text(encoding="utf-8"))
    return {k: v for k, v in base.items() if k != "experimentos"}


def escribir_perfil(destino, seccion, cambios):
    """Perfil del experimento = perfil base + los cambios de este experimento en `seccion` (los del experimento mandan)."""
    datos = perfil_base()
    datos[seccion] = {**datos.get(seccion, {}), **cambios}
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps(datos, indent=1, ensure_ascii=False), encoding="utf-8")
    return destino


# ------------------------------- estado -------------------------------

def estado_entrenamiento(exp, geom):
    """'hecho' (hay metricas_test.csv), 'a medias' (hay carpeta pero no terminó) o 'pendiente'."""
    raiz = carpeta(exp) / "entrenamientos"
    carpetas = sorted(raiz.glob(f"*_geometrico_{geom}")) if raiz.exists() else []
    if any((c / "metricas_test.csv").exists() for c in carpetas):
        return "hecho"
    return "a medias" if carpetas else "pendiente"


def estado_benchmark(exp):
    return "hecho" if (carpeta(exp) / "resultados" / "03_informe" / "INFORME.md").exists() else "pendiente"


def listar(experimentos):
    lineas = []
    for e in experimentos:
        partes = [f"{g}: {estado_entrenamiento(e, g)}" for g in e["entrenar"]]
        partes.append(f"benchmark: {estado_benchmark(e)}")
        lineas.append(f"  {e['nombre']:<18} " + " | ".join(partes))
    return "\n".join(lineas)


# ------------------------------- ejecución -------------------------------

def lanzar(orden, cwd, ruta_perfil, registro):
    entorno = dict(os.environ, PERFIL=str(ruta_perfil), PYTHONUNBUFFERED="1")
    t0 = time.time()
    with open(registro, "a", encoding="utf-8") as f:
        f.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} | {' '.join(map(str, orden[:3]))} | PERFIL={ruta_perfil}\n")
        f.flush()
        codigo = subprocess.call(orden, cwd=str(cwd), env=entorno, stdout=f, stderr=subprocess.STDOUT)
    return codigo, (time.time() - t0) / 60.0


def entrenar(exp, geom, reintentar):
    d = carpeta(exp)
    estado = estado_entrenamiento(exp, geom)
    if estado == "hecho":
        return "ya estaba"
    if estado == "a medias":
        if not reintentar:
            return "A MEDIAS: no se toca (usa --reintentar para apartarlo a fallidos/ y repetirlo)"
        for c in sorted((d / "entrenamientos").glob(f"*_geometrico_{geom}")):
            destino = d / "fallidos" / f"{c.name}_{int(time.time())}"
            destino.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(c), str(destino))
    p = escribir_perfil(d / f"perfil_m3_{geom}.json", "m3_entrenar_terreno",
                        {**exp["m3"], "GEOMETRICO": geom, "RAIZ_ENTRENAMIENTOS": str(d / "entrenamientos")})
    (d / "entrenamientos").mkdir(parents=True, exist_ok=True)
    registro = d / f"m3_{geom}.log"
    print(f"    entrenando {geom}  (registro: {registro})", flush=True)
    codigo, minutos = lanzar([sys.executable, "-u", SCRIPT_ENTRENAMIENTO], RAIZ, p, registro)
    if codigo != 0 or estado_entrenamiento(exp, geom) != "hecho":
        return f"FALLO (código {codigo}, {minutos:.0f} min): mira {registro}"
    return f"hecho en {minutos:.0f} min"


def benchmark(exp):
    d = carpeta(exp)
    if estado_benchmark(exp) == "hecho":
        return "ya estaba"
    faltan = [g for g in exp["entrenar"] if estado_entrenamiento(exp, g) != "hecho"]
    if faltan:
        return f"NO SE LANZA: faltan entrenamientos de este experimento ({', '.join(faltan)})"
    b = exp["bench"]
    cambios = {"MODO_PARTICION": b["modo"], "CARPETA_RESULTADOS": str(d / "resultados"), "COMPRIMIR_CACHE": bool(COMPRIMIR_CACHE),
               "MAX_PARCHES_POR_ZONA": MAX_PARCHES_BENCHMARK,
               "ENTRENAMIENTOS": str((RAIZ / b["entrenamientos"]) if b.get("entrenamientos") else d / "entrenamientos")}
    if b["modo"] == "zonas":
        cambios.update(ZONAS_TEST=b["test"], ZONAS_VAL=ZONA_VAL)
    p = escribir_perfil(d / "perfil_benchmark.json", "benchmark_comun", cambios)
    registro = d / "benchmark.log"
    print(f"    benchmark  (registro: {registro})", flush=True)
    args = {"modelos": b["modelos"], "permitir_particion_distinta": b.get("permitir_particion_distinta", False),
            "permitir_cpu": bool(PERMITIR_CPU)}
    script = str(Path(__file__).resolve())
    if b["modelos"] == "sin_finetuning" and MODELOS_DA3:
        # Depth Anything 3 vive en otro entorno: primero se rellena su parte de la caché y después sigue el resto con este Python
        if not Path(PYTHON_DA3).exists():
            return f"FALLO: no existe PYTHON_DA3 = {PYTHON_DA3} (corrígelo arriba, o pon MODELOS_DA3 = [] para dejar fuera esos modelos)"
        args_da3 = {**args, "modelos": MODELOS_DA3, "solo_inferencia": True}
        codigo, minutos = lanzar([PYTHON_DA3, "-u", script, "--interno", json.dumps(args_da3)], RAIZ / CARPETA_BENCHMARK, p, registro)
        if codigo != 0:
            return f"FALLO en Depth Anything 3 (código {codigo}, {minutos:.0f} min): mira {registro}"
    if b["modelos"] == "sin_finetuning":
        args["excluir"] = ["da3_mono_large", "da3_metric_large"]
    codigo, minutos = lanzar([sys.executable, "-u", script, "--interno", json.dumps(args)], RAIZ / CARPETA_BENCHMARK, p, registro)
    if codigo != 0 or estado_benchmark(exp) != "hecho":
        return f"FALLO (código {codigo}, {minutos:.0f} min): mira {registro}"
    return f"hecho en {minutos:.0f} min"


def ejecutar(experimentos, reintentar):
    resumen = []
    for e in experimentos:
        print(f"\n=== {e['nombre']} ===", flush=True)
        for g in e["entrenar"]:
            r = entrenar(e, g, reintentar)
            print(f"    {g}: {r}", flush=True)
            resumen.append((e["nombre"], g, r))
        r = benchmark(e)
        print(f"    benchmark: {r}", flush=True)
        resumen.append((e["nombre"], "benchmark", r))
    print("\n=== RESUMEN ===")
    for nombre, paso, r in resumen:
        print(f"  {nombre:<18} {paso:<10} {r}")
    malos = [x for x in resumen if x[2].startswith(("FALLO", "A MEDIAS", "NO SE LANZA"))]
    print(f"\n{len(malos)} paso(s) sin terminar." if malos else "\nTodo terminado. Siguiente: python3 experimentos.py --empaquetar")
    return 1 if malos else 0


# ------------------------------- entrega -------------------------------

def _copiar(origen, destino):
    destino.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(origen, destino)


def _salida_de(orden):
    try:
        return subprocess.run(orden, capture_output=True, text=True, timeout=120).stdout
    except Exception as exc:      # la orden no existe en esta máquina
        return f"(no disponible: {exc})\n"


def _modelos_txt():
    lineas = ["carpeta\tfecha_descarga\trevision_hf"]
    raiz = Path(CARPETA_MODELOS)
    for d in sorted(p for p in raiz.iterdir() if p.is_dir()) if raiz.exists() else []:
        revision = ""
        for m in sorted(d.glob(".cache/huggingface/download/**/*.metadata"))[:1]:
            primera = m.read_text(encoding="utf-8", errors="ignore").splitlines()[:1]
            if primera and len(primera[0].strip()) == 40:
                revision = primera[0].strip()
        ficheros = [f for f in d.rglob("*") if f.is_file()]
        fecha = time.strftime("%Y-%m-%d", time.localtime(min(f.stat().st_mtime for f in ficheros))) if ficheros else ""
        lineas.append(f"{d.name}\t{fecha}\t{revision}")
    return "\n".join(lineas) + "\n"


def empaquetar(experimentos):
    ent = RAIZ / ENTREGA
    if ent.exists():
        shutil.rmtree(ent)
    ent.mkdir(parents=True)
    # scripts tal como se ejecutaron
    for f in list(RAIZ.glob("*.py")) + list(RAIZ.glob("*.json")) + list(RAIZ.glob("*.md")):
        _copiar(f, ent / "scripts" / f.name)
    carpeta_bench = (RAIZ / CARPETA_BENCHMARK).resolve()
    for f in carpeta_bench.glob("*.py"):
        _copiar(f, ent / "scripts" / carpeta_bench.name / f.name)
    # entorno
    (ent / "entorno").mkdir()
    (ent / "entorno" / "pip_freeze.txt").write_text(_salida_de([sys.executable, "-m", "pip", "freeze"]), encoding="utf-8")
    if Path(PYTHON_DA3).exists():
        (ent / "entorno" / "pip_freeze_venv_b.txt").write_text(_salida_de([PYTHON_DA3, "-m", "pip", "freeze"]), encoding="utf-8")
    (ent / "entorno" / "nvidia_smi.txt").write_text(_salida_de(["nvidia-smi"]), encoding="utf-8")
    (ent / "entorno" / "modelos.txt").write_text(_modelos_txt(), encoding="utf-8")
    # dataset: tablas y registros (no las imágenes)
    for nombre in ("manifest.csv", "bloques.csv"):
        if (RAIZ / DATASET / nombre).exists():
            _copiar(RAIZ / DATASET / nombre, ent / "dataset" / nombre)
    for f in RAIZ.glob("*.log"):
        if f.stat().st_size < 50 * 2 ** 20:
            _copiar(f, ent / "dataset" / "registros" / f.name)
    # cada experimento: perfiles, registros, entrenamientos sin checkpoints, tablas e informe (sin la caché de predicciones)
    for e in experimentos:
        d = carpeta(e)
        if not d.exists():
            continue
        dest = ent / e["nombre"]
        for f in list(d.glob("*.json")) + list(d.glob("*.log")):
            _copiar(f, dest / f.name)
        for sub in ("entrenamientos", "fallidos"):
            if (d / sub).exists():
                shutil.copytree(d / sub, dest / sub, ignore=shutil.ignore_patterns("checkpoints", "*.pt"))
        for sub in ("02_evaluacion", "03_informe"):
            if (d / "resultados" / sub).exists():
                shutil.copytree(d / "resultados" / sub, dest / sub)
        inf = d / "resultados" / "01_inferencia"
        for f in inf.iterdir() if inf.exists() else []:
            if f.is_file() and f.suffix.lower() in (".csv", ".txt", ".json"):
                _copiar(f, dest / "01_inferencia" / f.name)
    (ent / "ESTADO.txt").write_text(listar(experimentos) + "\n", encoding="utf-8")
    # un zip por carpeta
    print(f"Entrega en {ent}:")
    for d in sorted(p for p in ent.iterdir() if p.is_dir()):
        z = shutil.make_archive(str(ent / d.name), "zip", root_dir=str(ent), base_dir=d.name)
        mb = Path(z).stat().st_size / 2 ** 20
        aviso = f"   <-- pasa de {MAX_MB_ZIP} MB: si no sube, saca metricas_parche.csv y obstaculos.csv y súbelos aparte" if mb > MAX_MB_ZIP else ""
        print(f"  {Path(z).name:<28} {mb:8.1f} MB{aviso}")
    print("Sube los .zip y ESTADO.txt. Añade a mano LEEME.md (incidencias) y CAMBIOS.md si has tocado código.")
    return 0


def main():
    args = sys.argv[1:]
    opciones = {a for a in args if a.startswith("--")}
    nombres = [a for a in args if not a.startswith("--")]
    desconocidas = opciones - {"--lista", "--reintentar", "--empaquetar"}
    if desconocidas:
        raise SystemExit(f"Opción desconocida: {sorted(desconocidas)}. Opciones: --lista, --reintentar, --empaquetar")
    todos = definir()
    if nombres:
        malos = set(nombres) - {e["nombre"] for e in todos}
        if malos:
            raise SystemExit(f"Experimento(s) desconocido(s): {sorted(malos)}. Hay: {[e['nombre'] for e in todos]}")
        elegidos = [e for e in todos if e["nombre"] in nombres]
    else:
        elegidos = todos
    if "--lista" in opciones:
        print(listar(elegidos))
        return 0
    if "--empaquetar" in opciones:
        return empaquetar(todos)
    return ejecutar(elegidos, "--reintentar" in opciones)


if __name__ == "__main__":
    sys.exit(main())

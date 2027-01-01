"""
Empaqueta los archivos de unos pocos parches de ejemplo para las figuras 1 y 5 del artículo.
No entrena ni evalúa nada y no modifica ni borra ningún archivo: solo copia a figuras_chmv2/ y crea figuras_chmv2.zip.

Uso (desde cualquier carpeta; el script tiene que estar en 2_dems, junto a experimentos_chmv2.py):
    python3 empaquetar_figuras_chmv2.py

Por cada parche de la lista copia: la ortofoto, su meta, las etiquetas (MDSn, MDS, MDT de 0,5 m) y las predicciones guardadas en la
caché de cada experimento (CHMv2 original y dos modelos sin ajustar de B_todos; las redes ajustadas de C_fold* y CH_fold*).
Al final dice cuántos archivos ha copiado, cuáles faltan y cuánto pesa el zip.
"""
import csv
import shutil
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
DATASET = "dataset_terrenov4"
EXPERIMENTOS = "experimentos"
SALIDA = "figuras_chmv2"
COLUMNAS = ["img_path", "meta_path", "lbl_path_ndsm", "lbl_path_mds", "lbl_path_mdt05"]
MODELOS = {"B_todos": ["chmv2", "dav2_large", "moge2_vitl"],
           **{f"{r}_fold{k}": ["finetuning_mdsn", "finetuning_mds", "finetuning_mdt"] for r in ("C", "CH") for k in (1, 2, 3)}}
IDS = [
    "2_valsain_2020_gsd0.828_414328.25_4526744.10",
    "2_valsain_2020_gsd0.579_415563.75_4522533.33",
    "2_valsain_2020_gsd0.579_417510.75_4528508.58",
    "2_valsain_2020_gsd0.810_418142.25_4523366.92",
    "2_valsain_2020_gsd0.381_417774.50_4528830.39",
    "3_selva_irati_2020_gsd0.988_658277.00_4759356.72",
    "3_selva_irati_2020_gsd0.719_654595.75_4759741.81",
    "3_selva_irati_2020_gsd0.422_653160.25_4759505.65",
    "3_selva_irati_2020_gsd0.385_649618.00_4761892.57",
    "3_selva_irati_2020_gsd0.593_658208.50_4759983.08",
    "3_selva_irati_2020_gsd0.654_660476.75_4755362.48",
    "3_selva_irati_2020_gsd0.446_649165.00_4753359.72",
    "9_donana_2016_gsd0.643_725005.75_4097681.93",
    "9_donana_2016_gsd0.509_725737.75_4093841.59",
    "9_donana_2016_gsd0.516_725155.25_4093726.71",
    "9_donana_2016_gsd0.394_725889.00_4096195.66",
    "9_donana_2016_gsd0.555_729010.75_4088858.01",
    "9_donana_2016_gsd0.642_724890.75_4090871.69",
    "A_sierra_nevada_2019_gsd0.496_454456.25_4104688.32",
    "A_sierra_nevada_2019_gsd0.421_461373.00_4109156.17",
    "7_desierto_tabernas_2019_gsd0.936_546886.00_4112690.15",
    "7_desierto_tabernas_2019_gsd0.814_544216.00_4112824.35",
]


def main():
    manifest = RAIZ / DATASET / "manifest.csv"
    if not manifest.exists():
        sys.exit(f"ERROR: no encuentro {manifest}. Copia este script a la carpeta 2_dems (la de experimentos_chmv2.py).")
    with open(manifest, newline="", encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    por_id = {Path(r["img_path"]).stem: r for r in filas}
    salida = RAIZ / SALIDA
    if salida.exists():
        sys.exit(f"ERROR: {salida} ya existe. Bórrala o cámbiale el nombre y vuelve a lanzar.")
    copiados, faltan, elegidas = 0, [], []
    for i in IDS:
        fila = por_id.get(i)
        if fila is None:
            faltan.append(f"manifest: {i}")
            continue
        elegidas.append(fila)
        for c in COLUMNAS:
            rel = (fila.get(c) or "").strip()
            origen = RAIZ / rel
            if not rel or not origen.is_file():
                faltan.append(f"{c}: {rel or i}")
                continue
            destino = salida / "datos" / rel
            destino.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(origen, destino)
            copiados += 1
        for exp, modelos in MODELOS.items():
            for m in modelos:
                d = RAIZ / EXPERIMENTOS / exp / "resultados" / "01_inferencia" / "predicciones" / m
                origen = d / f"{i}.npz"
                if not origen.is_file():
                    continue          # cada parche solo está en el reparto que lo deja fuera: lo normal es que falte en los demás
                destino = salida / "predicciones" / exp / m / origen.name
                destino.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(origen, destino)
                copiados += 1
                if (d / "meta.json").is_file() and not (destino.parent / "meta.json").exists():
                    shutil.copy2(d / "meta.json", destino.parent / "meta.json")
    # comprobación: cada parche debe tener la predicción de CHMv2 original y las tres de cada red ajustada
    for i in IDS:
        n = len(list((salida / "predicciones").glob(f"*/*/{i}.npz"))) if (salida / "predicciones").exists() else 0
        if n < 9:
            faltan.append(f"predicciones: {i} tiene {n} de 9")
    if elegidas:
        with open(salida / "manifest_figuras.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(elegidas[0].keys()))
            w.writeheader()
            w.writerows(elegidas)
    if not copiados:
        sys.exit("ERROR: no se ha copiado nada. Faltan:\n  " + "\n  ".join(faltan))
    zip_ = shutil.make_archive(str(RAIZ / SALIDA), "zip", root_dir=RAIZ, base_dir=SALIDA)
    print(f"Copiados {copiados} archivos de {len(elegidas)} parches a {salida}")
    print(f"Zip: {zip_} ({Path(zip_).stat().st_size / 1e6:.1f} MB)")
    if faltan:
        print(f"FALTAN {len(faltan)}:")
        for x in faltan:
            print("  " + x)
    else:
        print("No falta nada.")


if __name__ == "__main__":
    main()

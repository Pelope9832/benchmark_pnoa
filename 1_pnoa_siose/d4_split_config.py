"""
Partición train/val/test del dataset, a nivel de combinación
(zona, año PNOA, GSD) en vez de por zona completa.

Por qué así: con 10 zonas que son prácticamente 10 tipos de terreno
distintos, reservar ZONAS ENTERAS para val/test mediría "generalización
a un tipo de terreno nunca visto" (muy exigente y poco representativo
del caso de uso real). Reservando combinaciones concretas de año+GSD
DENTRO de cada zona, val/test miden generalización a capturas nuevas
(otro año, otra resolución) de un terreno que el modelo sí conoce — más
cercano a cómo se va a usar el modelo luego.

Cómo editar esta tabla cuando descargues más datos:
  - Cada zona tiene una entrada con la combinación (año, gsd) que va a
    "val" y la que va a "test". Todo lo demás de esa zona va a "train"
    automáticamente.
  - Si añades un año nuevo a una zona ya existente (p.ej. un vuelo PNOA
    más reciente), puedes dejarlo entero para test sin tocar nada más:
    añade su (año, gsd) a la entrada de esa zona.
  - Si añades una ZONA nueva, decide tú si quieres que entre en train
    (añádela con su propia entrada val/test) o si la reservas entera
    para test como "terreno nunca visto" (en ese caso, no la seteas vía
    VAL_TEST_SPLIT: ver `reservar_zona_entera` más abajo).

El GSD nativo (0.25 m) se deja siempre en train a propósito: es el dato
de mayor calidad, no interesa sacrificarlo para validar/testear. Qué
GSD concreto (0.5 / 1.0 / 2.0) se reserva para val y cuál para test se
ha ROTADO entre zonas a propósito, para que train no se quede sin
ejemplos de ningún GSD en ninguna zona.
"""

from __future__ import annotations

import pandas as pd

VAL_TEST_SPLIT: dict[str, dict[str, tuple[int, float]]] = {
    # zona:                {"val": (año, gsd), "test": (año, gsd)}
    "1_maranosa":          {"val": (2020, 0.5), "test": (2020, 1.0)},
    "2_valsain":           {"val": (2020, 1.0), "test": (2020, 2.0)},
    "3_selva_irati":       {"val": (2020, 2.0), "test": (2014, 0.5)},
    "4_monfrague":         {"val": (2019, 0.5), "test": (2012, 1.0)},
    "5_sierra_cazorla":    {"val": (2019, 1.0), "test": (2016, 2.0)},
    "6_monegros":          {"val": (2021, 2.0), "test": (2015, 0.5)},
    "7_desierto_tabernas": {"val": (2019, 0.5), "test": (2016, 1.0)},
    "8_tablas_daimiel":    {"val": (2021, 1.0), "test": (2015, 2.0)},
    "9_donana":            {"val": (2016, 2.0), "test": (2013, 0.5)},
    "A_sierra_nevada":     {"val": (2019, 0.5), "test": (2016, 1.0)},
}

# Si en el futuro quieres reservar una zona COMPLETA para test (terreno
# nunca visto, útil cuando tengas muchas más zonas y te puedas permitir
# sacrificar alguna entera), añádela aquí en vez de en VAL_TEST_SPLIT.
ZONAS_RESERVADAS_ENTERAS_PARA_TEST: list[str] = []


def assign_split(manifest: pd.DataFrame) -> pd.DataFrame:
    """Añade una columna 'split' ('train'/'val'/'test') al manifest,
    según VAL_TEST_SPLIT y ZONAS_RESERVADAS_ENTERAS_PARA_TEST."""
    manifest = manifest.copy()
    splits = []

    for _, row in manifest.iterrows():
        zone = row["zone"]

        if zone in ZONAS_RESERVADAS_ENTERAS_PARA_TEST:
            splits.append("test")
            continue

        combo = (int(row["pnoa_year"]), float(row["gsd"]))
        zone_cfg = VAL_TEST_SPLIT.get(zone)

        if zone_cfg is None:
            # zona nueva sin entrada en la tabla: avisa en vez de asignarla
            # silenciosamente a train (para que no se cuele sin revisar)
            raise ValueError(
                f"La zona '{zone}' no tiene entrada en VAL_TEST_SPLIT ni en "
                f"ZONAS_RESERVADAS_ENTERAS_PARA_TEST. Añádela antes de continuar."
            )
        elif combo == zone_cfg["val"]:
            splits.append("val")
        elif combo == zone_cfg["test"]:
            splits.append("test")
        else:
            splits.append("train")

    manifest["split"] = splits
    return manifest


def resumen_split(manifest: pd.DataFrame) -> pd.DataFrame:
    """Tabla rápida de cuántos parches hay por zona x split, para revisar
    a ojo que el reparto es razonable antes de entrenar."""
    return manifest.pivot_table(index="zone", columns="split", values="img_path", aggfunc="count", fill_value=0)


if __name__ == "__main__":
    import sys
    manifest_path = sys.argv[1] if len(sys.argv) > 1 else "./dataset_multi_gsd/manifest.csv"
    manifest = pd.read_csv(manifest_path)
    manifest = assign_split(manifest)
    print(resumen_split(manifest))
    print(f"\nTotal: train={sum(manifest.split=='train')}, val={sum(manifest.split=='val')}, test={sum(manifest.split=='test')}")
    out_path = manifest_path.replace(".csv", "_con_split.csv")
    manifest.to_csv(out_path, index=False)
    print(f"\nGuardado: {out_path}")

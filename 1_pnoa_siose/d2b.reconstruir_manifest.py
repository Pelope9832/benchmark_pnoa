from pathlib import Path
import pandas as pd
import re

ROOT = Path("dataset_multi_gsd")

# misma tabla que en el generador
INFO = {
    ("1_maranosa", 2020): dict(siose=2020, native=0.25),

    ("2_valsain", 2020): dict(siose=2020, native=0.25),

    ("3_selva_irati", 2020): dict(siose=2020, native=0.25),
    ("3_selva_irati", 2014): dict(siose=2017, native=0.50),

    ("4_monfrague", 2019): dict(siose=2020, native=0.25),
    ("4_monfrague", 2012): dict(siose=2017, native=0.50),

    ("5_sierra_cazorla", 2019): dict(siose=2017, native=0.25),
    ("5_sierra_cazorla", 2016): dict(siose=2017, native=0.50),

    ("6_monegros", 2021): dict(siose=2020, native=0.25),
    ("6_monegros", 2015): dict(siose=2017, native=0.50),

    ("7_desierto_tabernas", 2019): dict(siose=2017, native=0.25),
    ("7_desierto_tabernas", 2016): dict(siose=2017, native=0.50),

    ("8_tablas_daimiel", 2021): dict(siose=2020, native=0.25),
    ("8_tablas_daimiel", 2015): dict(siose=2017, native=0.50),

    ("9_donana", 2016): dict(siose=2017, native=0.25),
    ("9_donana", 2013): dict(siose=2017, native=0.50),

    ("A_sierra_nevada", 2019): dict(siose=2017, native=0.25),
    ("A_sierra_nevada", 2016): dict(siose=2017, native=0.50),
}

rows = []

for img_path in ROOT.rglob("images/*.jpg"):

    stem = img_path.stem

    m = re.match(
        r"(.+)_(\d{4})_gsd([0-9.]+)_(-?\d+)_(-?\d+)$",
        stem
    )

    if m is None:
        print("NO PARSE:", stem)
        continue

    zone = m.group(1)
    pnoa_year = int(m.group(2))
    gsd = float(m.group(3))
    minx = float(m.group(4))
    miny = float(m.group(5))

    patch_px = 512

    maxx = minx + gsd * patch_px
    maxy = miny + gsd * patch_px

    info = INFO.get((zone, pnoa_year), {})

    native_gsd = info.get("native")
    siose_year = info.get("siose")

    lbl_path = (
        img_path.parent.parent
        / "labels"
        / f"{stem}.npy"
    )

    rows.append(
        {
            "zone": zone,
            "pnoa_year": pnoa_year,
            "siose_edition_year": siose_year,
            "gsd": gsd,
            "native_gsd": native_gsd,
            "is_native_gsd":
                abs(gsd - native_gsd) < 1e-9
                if native_gsd is not None
                else False,
            "minx": minx,
            "miny": miny,
            "maxx": maxx,
            "maxy": maxy,
            "patch_px": patch_px,
            "img_path": str(img_path),
            "lbl_path": str(lbl_path),
            "nodata_frac": 0.0,
            "siose_coverage": 1.0,
        }
    )

manifest = pd.DataFrame(rows)

manifest = manifest.sort_values(
    ["zone", "pnoa_year", "gsd"]
).reset_index(drop=True)

out = ROOT / "manifest_nuevo.csv"

manifest.to_csv(out, index=False)

print()
print(f"Filas: {len(manifest)}")
print(f"Guardado en: {out}")
print()
print(manifest.head())
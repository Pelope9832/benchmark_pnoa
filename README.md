# Do monocular depth foundation models transfer to nadir aerial orthophotos?

Code for the paper *Do monocular depth foundation models transfer to nadir aerial orthophotos? A zone-held-out benchmark of zero-shot and fine-tuned height estimation* (Author1 Surname1 and Author2 Surname2, submitted).

The repository does three things:

1. builds height labels (nDSM, DSM, DTM) from airborne LiDAR and cuts multi-resolution patches from Spanish PNOA orthophotos;
2. runs sixteen pre-trained monocular depth and canopy height models on those patches without training, and scores them against LiDAR;
3. fine-tunes Depth Anything V2 and CHMv2 under a three-fold protocol in which every test landscape is absent from training.

Versión en español: [README.es.md](README.es.md).

> **Language note.** Comments, variable names, log messages and output column names are in Spanish. A glossary is given [below](#glossary).

## Main results

Skill is `1 − MAE / MAE of a constant predictor`, pooled over nine held-out landscapes. Zero means no better than predicting no height (nDSM) or a flat surface (DSM, DTM).

| | nDSM | DSM | DTM |
|---|---|---|---|
| Best general depth model, zero-shot, calibrated scale | −0.11 | 0.05 | 0.00 |
| Best general depth model, zero-shot, per-patch oracle scale | 0.42 | 0.28 | 0.24 |
| CHMv2, zero-shot | 0.35 | 0.00 | – |
| Depth Anything V2 Large, fine-tuned | 0.37 | 0.28 | 0.31 |
| CHMv2, fine-tuned | 0.44 | 0.49 | 0.50 |

The oracle row uses the LiDAR of each test patch to set the scale, so it cannot be deployed; for the nDSM, a constant predictor under the same oracle already reaches 0.28. With the oracle, the best depth models still invert the relief in about a third of the patches. Fine-tuning fails in flat terrain (Doñana, Daimiel). See the paper for per-zone results, ablations and intervals.

## Repository layout

```
2_dems/                               data preparation, training, experiment queue
    m0_recortar_siose.py              crops the provincial SIOSE land-cover GeoPackages to each zone
    m0b_comprobar_laz.py              checks how the LAZ tiles are distributed (reads headers only)
    m1_mds_y_mdt.py                   LiDAR point clouds + orthophoto -> nDSM, DSM and DTM rasters
    m0c_comporbar_zonas.py            checks the outputs of m1
    m2_parches_terreno.py             cuts the 518 x 518 px patches and their labels, writes manifest.csv
    siose_modulo.py                   SIOSE reader used by m0 and m2
    perfil.py                         overrides configuration variables from a JSON file (PERFIL)
    m3_entrenar_terreno_chmv2.py      fine-tunes Depth Anything V2 or CHMv2 for one target
    m4_inferencia_terreno.py          applies a fine-tuned network to one image (sliding window)
    experimentos_chmv2.py             queues every experiment of the paper and packages the results
3_benchmark_pnoa/                     evaluation of pre-trained and fine-tuned models
    benchmark_comun.py                shared configuration, model catalogue, data reading, geometry
    00_descargar_modelos.py           downloads the model weights from Hugging Face
    01_inferencia.py                  runs each model and caches its raw output
    02_evaluacion.py                  aligns, scores and calibrates (no GPU needed)
    03_figuras_e_informe.py           figures and an automatic report (INFORME.md)
    prueba_sintetica.py               smoke test of the whole chain without data, weights or GPU
```

The two folders must stay side by side: `experimentos_chmv2.py` looks for the benchmark in `../3_benchmark_pnoa`, and the benchmark looks for the dataset in `../2_dems/dataset_terrenov4`.

## Requirements

- Linux and one CUDA GPU. Fine-tuning Depth Anything V2 Large with batch size 4 peaked at about 13 GB of VRAM. `02_evaluacion.py` and `03_figuras_e_informe.py` run on CPU.
- About 25 GB of disk for the model weights, and tens of GB for the prediction cache of the zero-shot run.
- The experiments of the paper took about 62 h on a single GPU (48 training runs plus the zero-shot evaluation).

Package versions used for the paper:

| Package | Version |
|---|---|
| torch | 2.15.0 |
| torchvision | 0.29.2 |
| transformers | 5.25.0 |
| diffusers | 0.43.0 |
| accelerate | 1.16.0 |
| timm | 1.0.31 |
| numpy | 2.5.5 |
| pandas | 3.1.2 |
| scipy | 1.18.1 |
| matplotlib | 3.11.2 |
| pillow | 13.0.0 |

Data preparation (`m0`, `m1`, `m2`, `m4`) also needs `rasterio`, `laspy` with a LAZ backend, `geopandas` and `shapely`.

Some models ship their own code and are installed from their repositories: Depth Anything 3, UniDepth, MoGe and Metric3D. `00_descargar_modelos.py` prints the install command for each family. **Depth Anything 3 needs a separate environment with `numpy<2`.** The prediction cache is shared, so it does not matter which environment fills it; `experimentos_chmv2.py` calls the second interpreter through `PYTHON_DA3`.

## Data

The data are not included. All of them are open data of the Spanish National Geographic Institute (IGN), available from the [CNIG download centre](https://centrodedescargas.cnig.es) under the [IGN licence](https://www.ign.es/resources/licencia/Condiciones_licenciaUso_IGN.pdf) (CC BY 4.0). The licence requires a visible attribution; for derived products such as the patches and labels of this work it has the form `Obra derivada de <product> <dates> CC-BY 4.0 <producer>`, for example `Obra derivada de PNOA 2010-2013 CC-BY scne.es`. The products used are:

- **PNOA orthophotos**, true colour, 0.25 m and 0.5 m, acquired between 2012 and 2021;
- **PNOA LiDAR, third coverage**, classified LAZ tiles of 1 × 1 km, flown between 2023 and 2025;
- **SIOSE AR** land cover, provincial GeoPackages, used to filter and stratify patches.

Ten zones of mainland Spain are used: La Marañosa (validation only), Valsaín, Irati, Monfragüe, Cazorla, Monegros, Tabernas, Daimiel, Doñana and Sierra Nevada. The orthophoto sheets and LiDAR folders of each zone are declared in `casos` (`m1_mds_y_mdt.py`) and `ZONAS` (`m2_parches_terreno.py`).

The derived patches and the per-patch results are available at https://doi.org/10.5281/zenodo.XXXXXXX [to be completed].

## Configuration

There are almost no command-line options. Each script has a block of UPPER-CASE variables at the top, and those are the settings. Two ways to change them:

- edit the script; or
- leave the script alone and pass a JSON file through the `PERFIL` environment variable, with one section per script:

```bash
PERFIL=my_profile.json python3 -u m1_mds_y_mdt.py > m1.log 2>&1
```

```json
{"m2_parches_terreno": {"COMPRIMIR_ETIQUETAS": true},
 "benchmark_comun": {"MAX_PARCHES_POR_ZONA": null}}
```

A variable that does not exist in the script is an error, which protects against typos. Each script prints what the profile changed.

**Paths you must set before running anything.** The scripts still carry the absolute paths of the machine used for the paper:

| Variable | Script | What it is |
|---|---|---|
| `casos`, `direccion_pnoa` | `m1_mds_y_mdt.py` | LiDAR folders and orthophoto of each zone |
| `ZONAS`, `SIOSE_RECORTADO_DIR` | `m2_parches_terreno.py` | orthophotos, years and SIOSE file of each zone; folder with the SIOSE crops of `m0` |
| `MODEL_PATH` | `m3_entrenar_terreno_chmv2.py` | local folder with the pre-trained weights |
| `CARPETA_MODELOS`, `PYTHON_DA3` | `experimentos_chmv2.py` | weights folder and Depth Anything 3 interpreter |
| `CARPETA_MODELOS`, `DATASET`, `ANIO_LIDAR_POR_ZONA` | `benchmark_comun.py` | weights, dataset and LiDAR year per zone |

## How to run

### 0. Smoke test (no data, no weights, no GPU)

```bash
cd 3_benchmark_pnoa
python3 prueba_sintetica.py
```

It writes an invented dataset with the real format into `prueba/`, runs the three benchmark stages and produces the tables, figures and report. The numbers mean nothing; it only checks the installation.

### 1. Labels and patches

```bash
cd 2_dems
python3 m0b_comprobar_laz.py <folder with the LAZ> > informe_laz.txt   # optional check
python3 -u m1_mds_y_mdt.py > m1.log 2>&1        # nDSM, DSM, DTM rasters per zone
python3 m0c_comporbar_zonas.py mds_y_mdt        # optional check of the rasters
python3 m0_recortar_siose.py                    # crops SIOSE to each zone
python3 -u m2_parches_terreno.py > m2.log 2>&1  # patches, labels, manifest.csv
```

`m1` produces, on the grid of the 0.25 m orthophoto, the nDSM and the DSM at 0.25 m (with gaps where no return falls in the pixel) and the DTM at 0.5 m and 1 m, with a layer that says whether each ground cell was measured or interpolated. A zone must be one contiguous block of 1 × 1 km tiles.

`m2` writes `dataset_terrenov4/` with `manifest.csv`, `bloques.csv`, the JPEG patches and one `.npz` per label. Each patch of 518 × 518 px has a ground sampling distance drawn between the native resolution and 2 m (stratified in log2, with one tenth at the native resolution) and four labels: `ndsm` (absolute height above ground), `mds` (surface, relative to the patch mean), `mdt05` and `mdt1` (terrain, relative to the patch mean).

### 2. Model weights

```bash
cd 3_benchmark_pnoa
export HF_TOKEN=...            # CHMv2 is gated: accept its terms on Hugging Face first
python3 00_descargar_modelos.py
```

This is the only script that needs network access. Choose what to download with `MODELOS_A_DESCARGAR`.

### 3. The experiments of the paper

```bash
cd 2_dems
python3 experimentos_chmv2.py --lista                              # what exists and its state; runs nothing
nohup python3 -u experimentos_chmv2.py --parte1 >> parte1.log 2>&1 &
nohup python3 -u experimentos_chmv2.py --parte2 >> parte2.log 2>&1 &   # after part 1 ends
nohup python3 -u experimentos_chmv2.py --parte3 >> parte3.log 2>&1 &   # after part 2 ends
python3 experimentos_chmv2.py C_fold1 X_sin_gsd                    # only those
python3 experimentos_chmv2.py --empaquetar                         # collects tables and logs, without caches or checkpoints
```

The launcher writes one profile per experiment and calls `m3` and the benchmark with it. Each experiment lives in `experimentos/<name>/` with its profile, logs, trainings and results. It can be relaunched with the same command: finished work is skipped, an interrupted training resumes from its last complete epoch and the benchmark from the patches it already had. A failed experiment does not stop the queue.

| Experiment | What it is |
|---|---|
| `B_todos` | the sixteen pre-trained models without training, on all patches |
| `C_fold1` … `C_fold3` | Depth Anything V2 Large fine-tuned, one fold of three held-out zones each |
| `CH_fold1` … `CH_fold3` | the same with CHMv2 |
| `S_seed43`, `S_seed44`, `SCH_seed43`, `SCH_seed44` | fold 1 repeated with two more seeds (`S` = Depth Anything V2, `SCH` = CHMv2) |
| `X_sin_gsd`, `XCH_sin_gsd` | ablation: no GSD input |
| `X_sin_pendiente`, `XCH_sin_pendiente` | ablation: no slope term in the loss |
| `X_dav2_base`, `X_dav2_small` | ablation: Base and Small backbones |
| `C0_zona_nueva` | earlier block-split trainings evaluated on a zone they had not seen (not used in the paper's tables) |

Folds (test zones): fold 1 = Cazorla, Tabernas, Daimiel; fold 2 = Valsaín, Monegros, Doñana; fold 3 = Irati, Monfragüe, Sierra Nevada. La Marañosa selects the epoch and is never a test zone. Three networks are trained per experiment, one per target (`ndsm`, `mds`, `mdt05`), which gives 48 training runs.

Training recipe (identical for both networks): AdamW, batch size 4, learning rates 5e-6 (encoder), 5e-5 (head) and 5e-4 (new layers), weight decay 0.01, 200 warm-up steps, at most 50 epochs, early stopping after 10 epochs without improvement. The loss is the MAE of the height plus a weighted MAE of the slope (weight 0.5 for nDSM and DSM, 10 for DTM).

### 4. Running the pieces by hand

One training (set `GEOMETRICO`, `MODO_PARTICION`, `MODEL_PATH` first; run from the folder that contains the dataset):

```bash
cd 2_dems
nohup python3 -u m3_entrenar_terreno_chmv2.py > training.log 2>&1 &
```

Each run creates `entrenamientos_dem/entrenamiento_{n}_geometrico_{ndsm|mds|mdt05|mdt1}/` with the configuration, the per-epoch metrics, `checkpoints/mejor.pt` (best epoch, self-contained) and `metricas_test.csv`.

The benchmark, stage by stage:

```bash
cd 3_benchmark_pnoa
python3 01_inferencia.py           # GPU; resumable; choose models with MODELOS_A_EJECUTAR; SOLO_COMPROBAR = True for a quick check
python3 02_evaluacion.py           # CPU; set N_PROCESOS
python3 03_figuras_e_informe.py    # seconds; writes resultados/03_informe/INFORME.md
```

### 5. Applying a fine-tuned network to an image

```bash
python3 m4_inferencia_terreno.py --entrenamiento entrenamientos_dem/entrenamiento_0_geometrico_ndsm --imagen photo.tif --gsd 0.25
python3 m4_inferencia_terreno.py --entrenamiento entrenamientos_dem/entrenamiento_1_geometrico_mdt05 --imagen photo.tif --gsd 0.3 --cota_media 650
```

`--gsd` is the real resolution of the image in metres per pixel; the image is not rescaled, and larger images are processed with overlapping windows.

## Evaluation protocols

Read this before comparing numbers. The three protocols answer different questions and must not be mixed.

| Protocol | What is fitted | Deployable |
|---|---|---|
| **P0** raw | nothing; only for models that output metres | yes |
| **P1** calibrated | one scale per model and GSD interval (plus a shift for the nDSM), fitted on other zones and frozen | yes |
| **P2** oracle | one scale per test patch, fitted to that patch's own LiDAR; constrained to be non-negative | no, upper bound |

- For the DSM and the DTM, prediction and reference are centred on the patch mean, so only the scale is fitted.
- The sign of each model's output (depth or inverse depth) is fixed in advance in `benchmark_comun.py` and never fitted.
- In P2, a negative best-fitting scale means the model places high ground low. The prediction then falls back to the constant, and the share of such patches is reported as `tasa_signo_equivocado`.
- P1 is calibrated on the validation zone when the manifest has a partition. In `B_todos` there is none, so the calibration leaves out the zone being evaluated.
- The fine-tuned networks appear in `metricas_parche.csv` under P0, P1 and P2. **Filter `protocolo == "P0"` before aggregating them**, or their skill comes out inflated.
- The panels of `03_figuras_e_informe.py` show the general depth models aligned with P2 so that their structure can be seen. The deployable figure is the P1 one in the tables.

Where the numbers of the paper come from: `experimentos/<name>/02_evaluacion/ranking_{mdsn,mds,mdt}.csv` (pooled skill, with `habilidad_mae` and `habilidad_oraculo_P2`), `resumen.csv` (by stratum: zone, GSD interval and others) and `metricas_parche.csv` (one row per patch, model, variant and protocol).

## Glossary

| Spanish | English |
|---|---|
| MDSn, `mdsn`, `ndsm` | nDSM, height above ground |
| MDS, `mds` | DSM, surface elevation |
| MDT, `mdt`, `mdt05`, `mdt1` | DTM, terrain elevation (from the 0.5 m or 1 m DTM) |
| parche | patch |
| zona | zone (landscape) |
| habilidad | skill |
| sesgo | bias |
| pendiente | slope |
| entrenamiento | training run |
| ajuste fino, `finetuning` | fine-tuning |
| sin ajustar | zero-shot, without training |
| calibrado / oráculo | calibrated (P1) / oracle (P2) |
| `base_trivial` | constant predictor |
| `base_luminancia` | luminance predictor |
| `oraculo_plano` | oracle plane (best-fitting plane of the reference) |
| `etiqueta_desplazada_1m` | label shifted by 1 m |
| `tophat`, `envolvente` | variants: morphological top-hat (nDSM), lower envelope (DTM) |
| `recortada`, `tasa_signo_equivocado` | scale clipped to zero, wrong-sign rate |
| reparto, `fold` | fold |
| semilla | seed |
| perfil | profile (JSON with configuration overrides) |
| avisos | warnings |

## Pre-trained models

Each model keeps its own licence; check it before use. Hugging Face identifiers as used in `benchmark_comun.CATALOGO`:

| Model | Identifier |
|---|---|
| Depth Anything V1 Large | `LiheYoung/depth-anything-large-hf` |
| Depth Anything V2 Small, Base, Large | `depth-anything/Depth-Anything-V2-{Small,Base,Large}-hf` |
| Depth Anything V2 Metric Outdoor Large | `depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf` |
| Depth Anything 3 Mono Large, Metric Large | `depth-anything/DA3MONO-LARGE`, `depth-anything/DA3METRIC-LARGE` |
| MiDaS 3.1 BEiT-L 512 | `Intel/dpt-beit-large-512` |
| Marigold 1.1 | `prs-eth/marigold-depth-v1-1` |
| Metric3D V2 ViT-L | `JUGGHM/Metric3D` |
| UniDepth V2 ViT-L | `lpiccinelli/unidepth-v2-vitl14` |
| Depth Pro | `apple/DepthPro-hf` |
| MoGe-2 ViT-L | `Ruicheng/moge-2-vitl-normal` |
| Depth Any Canopy Small, Base | `DarthReca/depth-any-canopy-{small,base}` |
| CHMv2 | `facebook/dinov3-vitl16-chmv2-dpt-head` (gated) |

The catalogue also lists ZoeDepth, MiDaS 3.0 and MoGe-3, which were not run for the paper.

## Known limitations

- `m4_inferencia_terreno.py` loads fine-tuned **Depth Anything** checkpoints only. A fine-tuned CHMv2 is loaded by the benchmark through `experimentos_chmv2.py`, not by `m4`.
- `01_inferencia.py` returns exit code 1 when any model fails to load, even if the others ran.
- Several paths are absolute and specific to the original machine (see [Configuration](#configuration)).
- Fine-tuned networks predict relief that does not exist in flat terrain, and underestimate canopy taller than that of their training zones. Do not use them there without checking.
- The orthophotos and the LiDAR are not simultaneous (two to eight years apart), so part of the measured error is real change on the ground.

## Development note

The scripts were written with the assistance of Claude (Anthropic). Author1 Surname1 reviewed all the code and ran all the experiments.

## Citation

```bibtex
@article{surname1_depth_orthophotos,
  author  = {Surname1, Author1 and Surname2, Author2},
  title   = {Do monocular depth foundation models transfer to nadir aerial orthophotos? A zone-held-out benchmark of zero-shot and fine-tuned height estimation},
  journal = {[to be completed]},
  year    = {[to be completed]}
}
```

## Licence

[To be chosen by the authors.] The licence of this code does not extend to the pre-trained models or to the IGN data, which keep their own terms.

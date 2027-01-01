# Benchmark: profundidad monocular frente a fine-tuning sobre ortofotos PNOA

¿Cuánto aporta ajustar una red de profundidad a ortofotos aéreas, frente a usar
tal cual los modelos de profundidad y de altura de dosel que ya existen? Este
repositorio lo mide. Compara, **sin entrenar nada**, una veintena de modelos
públicos con un fine-tuning propio de Depth Anything V2 Large, sobre ortofotos
PNOA y con LiDAR PNOA de tercera cobertura como referencia.

El uso final que motiva el benchmark es filtrar por pendiente el terreno no
transitable en zonas no urbanas. Por eso la pregunta que más pesa no es el
error medio, sino esta: **¿se da por transitable algo que no lo es?**

## Qué se evalúa

| Tarea | Qué predice el modelo | Referencia | Dónde se mide |
| --- | --- | --- | --- |
| `mdsn` | Altura sobre el suelo de vegetación y edificios | MDSn = MDS − MDT del LiDAR | Píxeles con punto LiDAR |
| `mds` | Superficie relativa (terreno + objetos), centrada en la media del parche | MDT + MDSn | Píxeles con punto LiDAR |
| `mdt` | Terreno desnudo relativo a la media del parche | MDT del LiDAR | Solo celdas con suelo medido, no interpolado |
| Obstáculos | Máscara de no transitable, por pendiente o por altura | Derivada del LiDAR | Celdas de 0,5, 1 y 2 m |

Una red de profundidad genérica no predice MDSn ni MDT: predice la superficie
que ve, con terreno y objetos mezclados. Por eso existe la tarea `mds`, que es
la comparación justa para esos modelos, y de ella sale la pendiente.

### Protocolos de alineación

La mayoría de los modelos no dan metros, sino profundidad o disparidad con
escala arbitraria. Cada modelo se reporta bajo tres protocolos que no deben
mezclarse:

| Protocolo | Qué ajusta | Con qué datos | Qué significa |
| --- | --- | --- | --- |
| **P0** crudo | Nada | – | Resultado real. Solo modelos que ya dan metros |
| **P1** calibrado | Escala y desplazamiento por modelo y por GSD | Validación, congelado para test | Lo que se obtendría al desplegar. Cifra principal de un zero-shot |
| **P2** oráculo | Escala y desplazamiento por parche | La propia etiqueta de test | Cota superior. No desplegable |

Además se da el coeficiente de Spearman por parche, que no depende de la
escala. El signo (disparidad: mayor es más alto; profundidad: mayor es más
bajo) se fija por tipo de salida y nunca se ajusta con datos de test.

Para los modelos genéricos hay dos variantes morfológicas: `tophat` (salida
menos su envolvente inferior, para aislar objetos en `mdsn`) y `envolvente`
(la envolvente como estimación de terreno en `mdt`). Un modelo de dosel no
puede dar MDT y no se intenta.

### Habilidad

La cifra de cabecera es la habilidad frente a la línea base trivial
(predecir 0 m en `mdsn`; terreno plano en `mds` y `mdt`):

    habilidad = 1 − error del modelo / error de la línea base

1 es perfecto, 0 es no aportar nada y un valor negativo es peor que no hacer
nada. Se da en MAE y en RMSE.

### Obstáculos y MDP conservador

La pendiente se calcula con el operador de Horn sobre celdas de 0,5, 1 y 2 m,
no sobre el píxel: a 0,25 m el 65 % de las celdas no tiene punto LiDAR y 0,1 m
de ruido equivalen a 22°. Se evalúan dos criterios de obstáculo:

- **pendiente**: pendiente de la superficie (MDT + MDSn) por encima de un umbral;
- **altura**: MDSn por encima de una altura mínima.

Un mapa "siempre igual o más severo que el real" solo lo garantiza marcar todo
como obstáculo. Lo que se mide es el compromiso: para un **recall objetivo**
(95, 99 y 99,9 % de los obstáculos reales), se baja el umbral y se dilata la
máscara en validación hasta alcanzarlo, y en test se comprueba el recall
obtenido y el **área libre perdida**. También se mide, solo con LiDAR, cuántos
obstáculos reales no detecta el criterio de pendiente frente al de altura.

## Modelos

Los pesos se descargan con `00_descargar_modelos.py`. Prioridad 1 es
imprescindible, 2 recomendado, 3 opcional.

| Nombre en el catálogo | Repositorio | Salida | Carga | Prioridad |
| --- | --- | --- | --- | --- |
| `dav2_large` | [depth-anything/Depth-Anything-V2-Large-hf](https://huggingface.co/depth-anything/Depth-Anything-V2-Large-hf) | disparidad | transformers | 1 |
| `dav2_base` | [depth-anything/Depth-Anything-V2-Base-hf](https://huggingface.co/depth-anything/Depth-Anything-V2-Base-hf) | disparidad | transformers | 1 |
| `dav2_small` | [depth-anything/Depth-Anything-V2-Small-hf](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) | disparidad | transformers | 1 |
| `dav2_metric_outdoor_large` | [depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf) | profundidad | transformers | 1 |
| `da3_mono_large` | [depth-anything/DA3MONO-LARGE](https://huggingface.co/depth-anything/DA3MONO-LARGE) | profundidad | [depth_anything_3](https://github.com/ByteDance-Seed/Depth-Anything-3) | 1 |
| `depth_pro` | [apple/DepthPro-hf](https://huggingface.co/apple/DepthPro-hf) | profundidad | transformers | 1 |
| `moge2_vitl` | [Ruicheng/moge-2-vitl-normal](https://huggingface.co/Ruicheng/moge-2-vitl-normal) | profundidad | [moge](https://github.com/microsoft/MoGe) | 1 |
| `depth_any_canopy_base` | [DarthReca/depth-any-canopy-base](https://huggingface.co/DarthReca/depth-any-canopy-base) | altura | transformers | 1 |
| `chmv2` | [facebook/dinov3-vitl16-chmv2-dpt-head](https://huggingface.co/facebook/dinov3-vitl16-chmv2-dpt-head) | altura | transformers | 1 |
| `da3_metric_large` | [depth-anything/DA3METRIC-LARGE](https://huggingface.co/depth-anything/DA3METRIC-LARGE) | profundidad | depth_anything_3 | 2 |
| `unidepth_v2_vitl` | [lpiccinelli/unidepth-v2-vitl14](https://huggingface.co/lpiccinelli/unidepth-v2-vitl14) | profundidad | [UniDepth](https://github.com/lpiccinelli-eth/UniDepth) | 2 |
| `metric3d_v2_vitl` | [JUGGHM/Metric3D](https://huggingface.co/JUGGHM/Metric3D) | profundidad | torch.hub, [Metric3D](https://github.com/YvanYin/Metric3D) | 2 |
| `marigold_v1_1` | [prs-eth/marigold-depth-v1-1](https://huggingface.co/prs-eth/marigold-depth-v1-1) | profundidad | diffusers | 2 |
| `midas31_beit_large_512` | [Intel/dpt-beit-large-512](https://huggingface.co/Intel/dpt-beit-large-512) | disparidad | transformers | 2 |
| `dav1_large` | [LiheYoung/depth-anything-large-hf](https://huggingface.co/LiheYoung/depth-anything-large-hf) | disparidad | transformers | 2 |
| `depth_any_canopy_small` | [DarthReca/depth-any-canopy-small](https://huggingface.co/DarthReca/depth-any-canopy-small) | altura | transformers | 2 |
| `moge3_vitl` | [Ruicheng/moge-3-vitl](https://huggingface.co/Ruicheng/moge-3-vitl) | profundidad | moge | 3 |
| `zoedepth_nk` | [Intel/zoedepth-nyu-kitti](https://huggingface.co/Intel/zoedepth-nyu-kitti) | profundidad | transformers | 3 |
| `midas30_dpt_large` | [Intel/dpt-large](https://huggingface.co/Intel/dpt-large) | disparidad | transformers | 3 |
| `finetuning_mdsn`, `finetuning_mdt`, `finetuning_mds` | El fine-tuning propio (carpetas de `m3_entrenar_terreno.py`) | altura, terreno, superficie | Integrado | 1 |
| `base_luminancia` | Sin pesos: "lo oscuro es alto" | disparidad | – | 1 |

`base_luminancia` es una línea base sin red. Sirve para probar la cadena sin
descargar nada y para saber si un modelo aporta algo sobre mirar el brillo.

CHMv2 tiene acceso restringido: hay que aceptar sus condiciones en Hugging
Face antes de descargarlo. Las licencias de los pesos no son uniformes
(Depth Anything V2 Base y Large son CC-BY-NC-4.0; Depth Pro es solo para
investigación): revisa cada ficha antes de darles otro uso.

Añadir un modelo es añadir una entrada a `CATALOGO` en `benchmark_comun.py`
y, si no carga con `AutoModelForDepthEstimation`, una clase adaptadora en
`01_inferencia.py`.

## Estructura

```
benchmark_comun.py           configuración compartida, lectura de datos, geometría
00_descargar_modelos.py      descarga de pesos (único paso con red)
01_inferencia.py             corre cada modelo y guarda su salida cruda (GPU)
02_evaluacion.py             alinea, mide, calibra y escribe las tablas (CPU)
03_figuras_e_informe.py      figuras, paneles e INFORME.md interpretado (CPU)
prueba_sintetica.py          prueba de humo de toda la cadena sin datos ni pesos
requirements.txt
```

La inferencia y la evaluación están separadas por una caché de predicciones en
disco. Así cada familia de modelos puede ejecutarse en su propio entorno, una
caída en el modelo 12 no pierde los 11 anteriores, y cambiar una métrica no
obliga a repetir horas de GPU. Cada script lleva en su cabecera las
instrucciones de uso y su configuración, en mayúsculas.

## Instalación

Entorno base (basta para evaluar, hacer el informe y los modelos de
transformers y diffusers):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Los modelos con paquete propio tienen dependencias que chocan entre sí
(Depth Anything 3 exige `numpy<2`; UniDepth y MoGe, `numpy>=2`). Hacen falta
dos entornos, y se lanza `01_inferencia.py` desde cada uno con
`MODELOS_A_EJECUTAR` limitado a lo que ese entorno puede cargar. La caché es
común.

Su código no está en Hugging Face. Se clona en una máquina con red y se copia;
en la máquina del benchmark se instala desde la carpeta, sin `git`:

| Familia | En la máquina con red | En la máquina del benchmark |
| --- | --- | --- |
| Depth Anything 3 | `git clone https://github.com/ByteDance-Seed/Depth-Anything-3` | `pip install ./Depth-Anything-3` (entorno con `numpy<2`; sin el extra `[gs]`) |
| UniDepth V2 | `git clone https://github.com/lpiccinelli-eth/UniDepth` | `pip install ./UniDepth` |
| MoGe 2 y 3 | `git clone https://github.com/microsoft/MoGe` y las wheels de abajo | `pip install --no-deps wheelhouse/*.whl ./MoGe` y sus dependencias de PyPI |
| Metric3D v2 | Lo clona `00_descargar_modelos.py` en `modelos/codigo/Metric3D` | `pip install mmengine timm` |

MoGe fija tres dependencias con dirección de git en su `pyproject.toml`. Para
instalarlas sin git se construyen como wheels donde hay red:

```bash
pip wheel --no-deps -w wheelhouse \
  "git+https://github.com/EasternJournalist/utils3d-moge.git@62f09d58509485564e24d5d9f6aac9ee9ebc0c37" \
  "git+https://github.com/EasternJournalist/pipeline.git@1c511390d90226c00c101f34b84df26a0f8789b4" \
  "git+https://github.com/JeffreyXiang/FlexGEMM.git@b2fadb29d41846c7981ade6801ffc689fae119cf"
```

Las wheels solo valen entre máquinas con el mismo sistema, arquitectura y
versión de Python. Las dependencias de PyPI de MoGe son `click scipy trimesh
opencv-python-headless requests tqdm`.

## Datos

El benchmark lee directamente el dataset que genera `m2_parches_terreno.py`,
sin convertirlo:

| Elemento | Contenido |
| --- | --- |
| `manifest.csv` | Una fila por parche: zona, año, GSD, extensión, rutas y fracción de píxeles en cada fase |
| `bloques.csv` | Fase (`train`, `val`, `test`, `buffer`, `ignorar`) de cada bloque de 250 m de cada zona |
| Imagen | JPEG RGB de 518x518 |
| Etiquetas `.npz` | `altura` float32 (NaN = sin etiqueta) y `fiabilidad` uint8 (fracción con suelo medido, 0-255), una por geometría |
| Meta `.npz` | `bloque` uint16: a qué bloque pertenece cada píxel |

Se supone que el benchmark está dentro de la carpeta de trabajo, junto a
`dataset_terrenov4/` y `entrenamientos_dem/`. Si no, se cambia `DATASET` y
`ENTRENAMIENTOS` al principio de `benchmark_comun.py`, que es también donde
están los nombres de columna. Toda la lectura pasa por `leer_manifest()` y
`leer_parche()`.

### Partición

Tiene que ser la misma con la que se entrenó el fine-tuning (`MODO_PARTICION`):

- **`bloques`** (por defecto, como en m3). La partición es por píxel. Un parche
  es de test si al menos el 15 % de sus píxeles lo son, y **solo se evalúan
  esos píxeles**; el resto se descarta al leer el parche. Lo mismo con
  validación, que se usa para calibrar P1 y el MDP conservador.
- **`zonas`**. Zonas enteras de validación y de test.

En el modo `bloques`, muchos parches de test contienen también píxeles de
entrenamiento. El fine-tuning ha visto esas imágenes al entrenar, supervisado
en otros píxeles; los modelos sin ajustar, no. `resumen.csv` separa los dos
casos en el estrato `contacto_entrenamiento`: la fila `sin_entrenamiento` es
la comparación limpia. Si un checkpoint se entrenó con otra partición que la
del benchmark, `01_inferencia.py` se niega a evaluarlo.

Supuestos sobre `fiabilidad` (`FIABILIDAD_MIN`): en MDT un píxel cuenta como
medido si al menos la mitad de su superficie tiene suelo medido (128 de 255,
el mismo criterio que m3); en MDSn basta con que la altura no sea NaN. Con
estos criterios, el MAE y el RMSE del fine-tuning en P0 coinciden con los de
`metricas_test.csv` de m3.

### Acotar el disco

La caché de predicciones ocupa unos 0,5 MB por parche y por modelo. Dos
variables de `benchmark_comun.py` la acotan: `MAX_PARCHES_POR_ZONA` (por
ejemplo `{"test": 150, "val": 30}`; la muestra es fija y la comparten los tres
scripts) y `COMPRIMIR_CACHE`. Se pueden fijar sin editar nada con un perfil:
`PERFIL=/ruta/perfil_90gb.json python 01_inferencia.py`.

## Uso

```bash
# 0. Comprobar la instalación sin datos, pesos ni GPU (unos minutos)
python prueba_sintetica.py

# 1. Descargar los pesos (en la máquina con red) y revisar DATASET y
#    MODO_PARTICION en benchmark_comun.py
python 00_descargar_modelos.py

# 2. Comprobación rápida: SOLO_COMPROBAR = True en 01_inferencia.py
python 01_inferencia.py

# 3. Tirada completa: SOLO_COMPROBAR = False. Es reanudable
python 01_inferencia.py

# 4. Tablas (no usa GPU; se puede repetir al cambiar métricas)
python 02_evaluacion.py

# 5. Figuras e informe
python 03_figuras_e_informe.py
```

El resultado para leer es `resultados/03_informe/INFORME.md`.

Para añadir el fine-tuning cuando esté entrenado: lanza la inferencia con
`MODELOS_A_EJECUTAR = ["finetuning_mdsn", "finetuning_mdt", "finetuning_mds"]`
y repite los pasos 4 y 5. Cada modelo busca solo su carpeta
`entrenamiento_N_geometrico_X` en `ENTRENAMIENTOS`; si hay varias de la misma
geometría, se elige en la entrada `ruta` de `CATALOGO`. El checkpoint de m3 es
autosuficiente: no hace falta el código de entrenamiento.

El informe incluye una sección, *Qué aporta el ajuste fino*, que compara cada
red ajustada con `dav2_large` sin ajustar (el mismo fichero de pesos del que
parte el entrenamiento) y la red de superficie directa (`finetuning_mds`) con
la suma de las de MDT y MDSn (`finetuning_suma`).

### Memoria de GPU

Con parches de 518 px ningún modelo debería acercarse a 16 GB. Aun así, la
inferencia compara la VRAM libre con una estimación por modelo antes de
cargarlo y avisa. Si se queda sin memoria reduce el lote; con lote 1 pasa a
fp16; si sigue sin caber, omite el modelo, lo anota y continúa. Nunca cae a
CPU sin que se le pida. El pico real de cada modelo queda en
`resultados/01_inferencia/inferencia.csv`.

## Salidas

| Archivo | Contenido |
| --- | --- |
| `03_informe/INFORME.md` | Interpretación automática, con tablas y figuras |
| `03_informe/figuras/`, `paneles/` | Figuras comparativas y los mismos parches para todos los modelos |
| `02_evaluacion/ranking_<tarea>.csv` | Clasificación global con intervalos de confianza |
| `02_evaluacion/resumen.csv` | Métricas por zona, GSD, clase SIOSE, desfase temporal y relieve |
| `02_evaluacion/metricas_parche.csv` | Tabla base por modelo, variante, tarea, protocolo y parche |
| `02_evaluacion/mdsn_por_altura.csv` | Error en suelo, matorral, arbolado bajo y alto |
| `02_evaluacion/obstaculos.csv` | Precisión, recall, F1 y área libre perdida |
| `02_evaluacion/mdp_conservador.csv`, `mdp_curva.csv` | Punto de operación por recall objetivo y todos los puntos del barrido |
| `02_evaluacion/severidad_pendiente.csv` | Pendiente predicha menor, mayor o igual que la real |
| `02_evaluacion/fallos_por_altura.csv` | Altura de los obstáculos no detectados |
| `02_evaluacion/criterio_pendiente_vs_altura.csv` | Lo que la pendiente no ve, solo con LiDAR |
| `02_evaluacion/calibracion.csv` | Escala, desplazamiento y ventana de P1 |
| `02_evaluacion/cobertura.csv`, `avisos.txt` | Huecos de LiDAR por parche y todos los avisos |
| `01_inferencia/inferencia.csv`, `omitidos.csv` | Tiempo, VRAM y estado de cada modelo |

### Avisos automáticos

La evaluación avisa, entre otras cosas, si:

- falta LiDAR bajo parte de la ortofoto (bloques de 5 m sin ningún punto);
- quedan pocos parches de test que no toquen entrenamiento;
- un checkpoint del fine-tuning es de otra geometría o de otra partición;
- una combinación de zona y GSD tiene menos de 20 parches de test;
- a un modelo le faltan predicciones en la caché;
- la calibración de un modelo sale con el signo contrario al esperado.

## Qué no se puede concluir

- **Generalización a zonas nuevas**, con la partición por bloques. El test es
  una esquina de cada zona, separada del entrenamiento por una banda de
  exclusión pero dentro del mismo bloque de LiDAR. Mide un sitio no visto de
  un paisaje visto, no un bioma nuevo.
- **Diferencias entre biomas.** Con un sitio por bioma, bioma, vuelo, fecha y
  año de la ortofoto están confundidos.
- **Error absoluto de píxel a GSD fino.** Mezcla el error del modelo con el
  desplazamiento de copas (la ortofoto PNOA no es true-ortho), los cambios
  entre la fecha de la foto y la del LiDAR, y el ruido de la etiqueta. Las
  filas "etiqueta desplazada 1 m y 2 m" acotan ese suelo; no lo eliminan. Las
  métricas por bloque y por parche son más fiables que las de píxel.
- **MDT en llano y bajo bosque denso.** En llano no hay relieve que predecir;
  bajo dosel solo se evalúa donde el láser llegó al suelo.
- **Que el mejor modelo sin entrenar sea la mejor base para ajustar.** El
  rendimiento zero-shot no predice el rendimiento tras el fine-tuning.
- **Garantías del MDP conservador fuera de los sitios evaluados.**
- **La comparación con el fine-tuning no es una pelea justa**, ni lo pretende:
  el modelo ajustado ha visto el sensor y el paisaje. Mide cuánto aporta el
  ajuste.

La alineación P1 y P2 minimiza el error cuadrático. La habilidad en RMSE es
por tanto la que juzga a esos protocolos en su propio terreno; la habilidad en
MAE es más exigente en MDSn, donde la mayoría de los píxeles son suelo.

## Estado de verificación

Probado, en CPU y con datos sintéticos:

- la cadena del benchmark (inferencia, evaluación, figuras e informe), con
  `prueba_sintetica.py`, que escribe un dataset con el formato de m2;
- la cadena completa desde los datos brutos: LAZ por teselas, ortofoto
  GeoTIFF y SIOSE en GeoPackage inventados, pasados por m1, m2 y m3 (con un
  Depth Anything diminuto de pesos aleatorios) y evaluados aquí. El MAE y el
  RMSE del fine-tuning en P0 coinciden con los de `metricas_test.csv` de m3
  en las tres geometrías, sobre los mismos parches y píxeles;
- el adaptador de transformers y el del fine-tuning, con esos pesos diminutos;
- la degradación por falta de memoria y los fallos de carga, con errores
  simulados.

Las pruebas se hicieron con Python 3.13, PyTorch 2.15 y transformers 5.24.

Sin probar, porque exige pesos, GPU o código que no estaban disponibles al
escribirlo:

- la descarga desde Hugging Face;
- la carga de los pesos reales de ningún modelo, la ejecución en GPU y fp16;
- los adaptadores de Depth Anything 3, UniDepth, MoGe, Metric3D y Marigold,
  escritos contra el código de sus repositorios a noviembre de 2026, y su
  instalación sin git;
- nada con datos reales del PNOA.

Por eso el paso 2 del uso (`SOLO_COMPROBAR = True`) no es opcional.

## Referencias

- Depth Anything V2: <https://github.com/DepthAnything/Depth-Anything-V2>
- Depth Anything 3: <https://github.com/ByteDance-Seed/Depth-Anything-3>
- Depth Pro: <https://github.com/apple/ml-depth-pro>
- MoGe: <https://github.com/microsoft/MoGe>
- UniDepth: <https://github.com/lpiccinelli-eth/UniDepth>
- Metric3D: <https://github.com/YvanYin/Metric3D>
- Marigold: <https://github.com/prs-eth/marigold>
- Depth Any Canopy: <https://arxiv.org/abs/2408.04523>
- CHMv2: <https://arxiv.org/abs/2603.06382>
- Ortofotos y LiDAR: Plan Nacional de Ortofotografía Aérea (PNOA), Instituto
  Geográfico Nacional

# Generador de mallas partícula-matriz con Neper, Gmsh y SAT

[![CI](https://github.com/MC-Andes/Delaunay_mesher/actions/workflows/ci.yml/badge.svg)](https://github.com/MC-Andes/Delaunay_mesher/actions/workflows/ci.yml)
[![Licencia MIT](https://img.shields.io/badge/licencia-MIT-blue.svg)](LICENSE)
[![Estándares MC--Andes](https://img.shields.io/badge/MC--Andes-estándares-5b4b8a.svg)](https://github.com/MC-Andes/standards)

Este repositorio genera geometrías y mallas reproducibles de agregados convexos
dentro de una matriz continua. Incluye flujos 2D y 3D, campañas paramétricas de
72 casos, control granulométrico, partículas convexas no alargadas e irregulares, validación
geométrica independiente y exportación a archivos TXT orientados a simulación.

El proyecto ofrece dos familias de trabajo:

- `neper_delaunay.py`: teselaciones históricas y modelos partícula-matriz con
  contenedores de Laguerre, geometría Gmsh y mallado opcional.
- `external_postprocess`: generación externa de inclusiones, empaquetamiento,
  construcción explícita de la matriz, exportación TXT y campañas auditables.

Los resultados no se versionan. Los directorios `output/`, `neper_output/` y
`visualizations/` están ignorados para que Git contenga únicamente código,
pruebas, configuraciones y ejemplos reproducibles.

## Estado y gobernanza

El proyecto está en fase alfa y aún no ha publicado `v0.1.0`. Sigue las
[normas de MC-Andes](https://github.com/MC-Andes/standards): cambios mediante
Pull Request, Conventional Commits, revisión independiente, Semantic Versioning
y CI obligatoria. Consulte [`CONTRIBUTING.md`](CONTRIBUTING.md) antes de proponer
cambios y [`SUPPORT.md`](SUPPORT.md) para elegir el canal adecuado.

## Capacidades principales

- Modelos 2D y 3D con semillas deterministas.
- Granulometrías G1–G4 y fracciones de agregado CA1–CA4 configurables.
- Campaña canónica de 72 casos: 6 escenarios × 4 granulometrías × 3 réplicas.
- Profundidad 3D configurable; el ejemplo `3d_w100` usa un dominio de
  `100 × 200 × 100 mm`.
- Partículas irregulares no alargadas con `L/D` entre `1.0` y `1.35`; la
  configuración canónica desactiva las partículas alargadas.
- Intervalo solicitado de 5–10 lados en 2D o caras en 3D para las formas
  generadas directamente, sin recurrir a prismas o polígonos regulares. Cada
  forma supera además umbrales auditables de irregularidad, ruptura de simetría
  y separación entre lados, aristas o caras casi paralelos. El flujo que encoge
  celdas `.tess` conserva, por diseño, la topología y el número de caras de cada
  celda de Neper.
- Distribución espacial aleatoria validada frente a segregación por tamaño.
- Detección de contactos mediante el teorema del eje separador (SAT), control de
  contención y validación independiente de todos los pares.
- Matriz continua descrita explícitamente en `input_elements.txt`.
- Vistas PNG exteriores, con corte y con secciones ortogonales.

## Requisitos

- macOS o Linux.
- Python 3.11 o 3.12.
- Compilador C/C++, CMake, Ninja y utilidades de construcción.
- Neper 5.0.0 para los flujos basados en teselaciones.
- Gmsh para el mallado del modelo partícula-matriz.

Las dependencias Python fijadas en `requirements.txt` son NumPy, Gmsh, meshio,
pytest, CMake y Ninja. El instalador del repositorio también compila GSL y Neper
en un entorno local:

```bash
git clone https://github.com/MC-Andes/Delaunay_mesher.git
cd Delaunay_mesher
bash scripts/setup_environment.sh
source .venv/bin/activate
```

Para comprobar la instalación:

```bash
python --version
neper --version
gmsh --version
python -m pytest -q
```

## Inicio rápido: campaña externa 2D

El archivo `examples/external_campaign.json` define el dominio, materiales,
granulometrías, escenarios, formas, condiciones de frontera y colocación:

```bash
python -m external_postprocess.cli generate-campaign \
  --config examples/external_campaign.json \
  --outdir output/external_campaign_2d
```

Durante una prueba puede limitarse la ejecución:

```bash
python -m external_postprocess.cli generate-campaign \
  --config examples/external_campaign.json \
  --outdir output/prueba_2d \
  --case CA1_A2_G1_R01
```

Las opciones `--limit`, `--overwrite`, `--resume`, `--continue-on-error` y
`--no-previews` permiten controlar la campaña. Use `--help` para consultar el
contrato vigente.

## Campaña 3D con celdas de Neper encogidas

Este flujo usa cada celda convexa de una teselación como contenedor disjunto,
redondea su geometría mediante una transformación afín, la encoge al volumen
objetivo y elimina del archivo final las fronteras artificiales entre
contenedores. El volumen restante se exporta como una única matriz.

Para generar la teselación de cada caso con Neper y ejecutar la campaña:

```bash
python -m external_postprocess.neper_cell_shrink_campaign \
  --config examples/external_campaign_3d_w100.json \
  --outdir output/external_campaign_3d_w100 \
  --neper .venv/bin/neper \
  --workers 4
```

Para reutilizar una teselación `.tess` compatible:

```bash
python -m external_postprocess.neper_cell_shrink_campaign \
  --config examples/external_campaign_3d_w100.json \
  --outdir output/external_campaign_3d_w100 \
  --tess ruta/a/plantilla.tess \
  --workers 4
```

La opción `--resume` conserva casos ya validados. `--case` selecciona un caso y
`--limit` limita la cantidad. No use `--skip-preflight` en una campaña que vaya
a aceptarse como resultado final.

La aleatoriedad espacial no depende de ordenar celdas por tamaño. El flujo
asigna identificadores de partícula a las semillas en un orden pseudoaleatorio
determinista y audita correlaciones por eje, distancia radial, asociación entre
cuartiles de tamaño y octantes, ocupación y variación volumétrica de la malla.

## Motor 3D PyBullet + SQP + SAT exacto

`examples/external_campaign_3d_w100_pybullet_sqp_exact.json` configura el motor
productivo alternativo. Antes de cualquier dinámica, la estrategia
`deterministic_global_layers_maxrect` hace una única pasada de capas Y con
MaxRects X-Z. Sólo si esa pasada termina con el diagnóstico certificado
`global_layers_maxrect_exhausted`, la estrategia
`deterministic_terminal_layer_exact_continuation` congela todas las capas
inferiores, revierte exactamente la capa terminal completa, reconstruye el
espacio libre restando los slots congelados y coloca una sola vez el conjunto
residual. Durante esa reconstrucción descarta de forma segura cajas incapaces
de alojar el mínimo residual por eje. No descarta todo el prefijo ni ejecuta
MEB desde cero. Tampoco hay
guillotina, parámetros de rescate, reinicios, PyBullet, SQP o crecimiento SAT.
El reporte sella la capa revertida, los conteos congelado/revertido/residual, el
SHA-256 de las poses congeladas, la reconstrucción exacta y uno o dos intentos
estructurales. La separación queda garantizada por construcción y las cuatro
métricas deben ser exactamente nulas.

La política pasó los 27/27 casos observados que agotaban capas, con escala 1,0,
SAT exacto y cero contactos. El barrido está sellado por SHA-256
`f30d1f40f499aad0b48c6cbc9813bd2ff09bfb94c3f1d5e1e3c8d5815990996f`.
Ese certificado se conserva: PyBullet y el worker QP se omiten, el terminador
registra `already_separated` y SAT independiente decide la aceptación. Las rutas
aisladas siguen configuradas y sondeadas para ligar el entorno, pero una etapa
omitida conserva versiones ejecutadas en `null`. El backend registra este
contrato observable como `pybullet_sqp_exact/7`. La ruta `/6`, que reiniciaba
MEB desde cero, se conserva únicamente como historia de una campaña detenida.

Este motor trabaja con cierre seguro: una campaña completa o reanudada exige
una autorización válida de puerta E y métricas finales de contacto exactamente
nulas. Una vez disponibles los dos entornos y la autorización:

```bash
python -m external_postprocess.cli generate-campaign \
  --config examples/external_campaign_3d_w100_pybullet_sqp_exact.json \
  --outdir output/external_campaign_3d_w100 \
  --authorization output/packing_research/gate_e/gate_e_authorization.json \
  --resume \
  --continue-on-error
```

El script `scripts/run_external_campaign_3d_server.sh` añade ejecución en
segundo plano, archivo PID, registro y comprobación previa de la autorización:

```bash
bash scripts/run_external_campaign_3d_server.sh start
bash scripts/run_external_campaign_3d_server.sh status
```

## Campañas emparejadas de granos irregulares 2D y 3D

Las configuraciones nuevas no sobrescriben las campañas históricas:

- `examples/external_campaign_irregular_2d.json`;
- `examples/external_campaign_irregular_3d_w100.json`;
- `examples/external_campaign_irregular_3d_w100_pybullet_sqp_exact.json`.

Las dos dimensiones comparten semilla maestra, materiales,
granulometrías G1–G4, objetivos CA1–CA4, escenarios, réplicas, relación de
aspecto y umbrales geométricos. Cada una expande 72 casos: el entregable
emparejado contiene 144 ejecuciones. La única diferencia física del dominio es
`Lz=100 mm` en 3D; cada dimensión usa una estrategia de forma y colocación
registrada explícitamente.

El contrato irregular exige 5–10 lados/caras, `radial_jitter=0.28`, índice de
irregularidad mínimo `0.12`, separación mínima `4°` y ruptura radial de simetría
mínima `0.002`. En 2D se comparan lados no adyacentes; en 3D se comparan por
separado todas las normales de cara y todas las direcciones de arista, y se
toma el mínimo. Estas condiciones se verifican otra vez después de la
colocación y quedan registradas en `audit/validation_report.json`.

El índice de irregularidad es adimensional: combina mediante media cuadrática
los coeficientes de variación de longitudes de arista y giros (2D), o de
longitudes de arista y áreas de cara (3D). La separación angular usa
`acos(abs(dot(u,v)))`. La ruptura de simetría es el menor valor de
`|r_i-r_j|/media(r)` entre radios de vértice medidos desde su centroide; por eso
una pirámide regular, un prisma o una simetría de reflexión exacta obtienen cero
y se rechazan. Consulte `docs/reproducibility.md` para el contrato completo.

Canario aislado 2D:

```bash
python -m external_postprocess.cli generate-campaign \
  --config examples/external_campaign_irregular_2d.json \
  --outdir output/packing_research/irregular/gate_a/2d_CA2_A2_G1_R01 \
  --case CA2_A2_G1_R01 --no-previews
```

Cada dimensión comienza por 1.000 formas y un montaje de 50 granos. La puerta
3D ejecuta nueve casos independientes, incluidos `CA4_A1_G4_R02`, que detuvo
`/6`, y `CA4_A3_G2_R02`, que cubre la continuación A3 costosa; la puerta 2D
conserva sus seis casos. Las ejecuciones pesadas están bloqueadas salvo que se
habiliten explícitamente en `solarlivinglabx`. El acceso SSH conservado es
`100.94.81.38`, mientras que la identidad Tailscale verificada por el propio
servidor es `100.94.81.39`; los lanzadores sellan esta última:

```bash
IRREGULAR_REMOTE_EXECUTION=1 \
  bash scripts/run_irregular_progressive_gates_3d.sh

IRREGULAR_2D_REMOTE_EXECUTION=1 \
  bash scripts/run_irregular_progressive_gates_2d.sh
```

Cada script solo emite su autorización cuando las 1.000 formas, el PNG y todos
sus casos progresivos pasan. La autorización liga byte a byte esa evidencia, la
configuración, el código, el launcher y, cuando aplica, los workers. Las salidas
oficiales nuevas son `output/external_campaign_2d_randomized_v3_irregular` y
`output/external_campaign_3d_w100_randomized_v3_irregular`:

```bash
python -m external_postprocess.irregular_gate_e_authorization
bash scripts/run_irregular_campaign_3d_server.sh start
bash scripts/run_irregular_campaign_3d_server.sh status

python -m external_postprocess.irregular_gate_2d_authorization
bash scripts/run_irregular_campaign_2d_server.sh start
bash scripts/run_irregular_campaign_2d_server.sh status
```

No sirve para la campaña histórica ni acepta selecciones parciales, `--limit`,
`--overwrite` o una salida distinta. El inicializador de producción no destruye
un estado que ya demuestra cero contactos y cero paredes. Ordena
determinísticamente las AABB orientadas, abre capas globales disjuntas en Y y
mantiene dentro de cada capa el espacio libre máximo en X-Z. Ante agotamiento
estructural congela todas las capas inferiores, revierte la capa terminal,
reconstruye exactamente el espacio libre restante y ejecuta una única
continuación MEB para ese residual. Nunca reinicia MEB desde cero; cualquier
otro fallo termina el caso. No existe fallback de crecimiento SAT, guillotina o
barrido de parámetros: el flujo no retorna al estado penetrado de ruido azul,
no entra a PyBullet y no usa un cuboctaedro de emergencia.
Los poliedros 3D nuevos usan `compact_chamfered_cube`: siguen siendo convexos e
irregulares, con 6–10 caras, pero la puerta limita la inflación OBB/volumen a
media `1.55` y máximo `2.0`. El valor histórico `random_halfspaces` permanece
como predeterminado fuera de este perfil. En 2D, `irregular_slot_2d` intenta
rectángulos orientados guillotina y cae a colocación SAT secuencial; ambas rutas
parten y terminan sin solapes y quedan registradas.
Solo este perfil conserva explícitamente
`terminal_scale_policy=prefer_relaxed_0.999` por compatibilidad con el terminador
reutilizable. La política nunca reduce un estado ya válido a escala `1.0`: los
canarios certificados deben terminar a escala completa, con
`pybullet_worker_executed=false`, `sqp_worker_executed=false`, lista OSQP vacía y
versiones de ambos workers ejecutados en `null`. Los intérpretes configurados se
siguen sondeando y sellando en la autorización sin fingir que fueron invocados.
Al terminar ambas, `scripts/audit_irregular_campaign_pair.py` y el modo `pair`
de `scripts/characterize_irregular_campaign.py` exigen 72/72 válidos por
dimensión, 144 claves dimensionales únicas, hashes de terminación íntegros,
fracciones dentro de tolerancia y métricas terminales exactamente nulas.

## Modelo partícula-matriz y mallado con Gmsh

El flujo general acepta un CSV con columnas exactas `diameter_in` y
`particle_volume_percent`. Este ejemplo crea 100 partículas 3D con fracción
volumétrica 0.50 y malla la geometría con Gmsh:

```bash
python neper_delaunay.py \
  --model particle-matrix \
  --spatial-dimension 3 \
  --particle-count 100 \
  --particle-fraction 0.50 \
  --gradation-file examples/gradation_case_001.csv \
  --container-strategy continuation \
  --mesher gmsh \
  --outdir neper_output/particle_matrix_3d
```

En 2D cambie `--spatial-dimension 3` por `2`. El tamaño del dominio se deriva de
la cantidad de partículas, la granulometría y la fracción solicitada. La opción
`--mesher none` genera y valida la geometría sin mallarla.

## Archivos TXT exportados

Cada caso 2D contiene:

- `Input_nodos.txt`: coordenadas y condiciones de frontera nodales.
- `input_elements.txt`: conectividad y propiedades materiales de agregados y
  de la matriz explícita.

Cada caso 3D añade:

- `Input_aristas.txt`: aristas orientadas mediante identificadores con signo.
- `Input_caras.txt`: caras orientadas y sus referencias de arista.

En 3D, `input_elements.txt` referencia caras con signo para definir volúmenes
cerrados. En el perfil `single_matrix`, la matriz puede tener varias envolventes:
el dominio exterior y una cavidad por inclusión. La matriz no se infiere como un
vacío implícito; existe como elemento material, con su propio módulo de Young y
coeficiente de Poisson. Los validadores rechazan una exportación sin matriz.

Cada directorio de caso incluye además informes JSON y CSV en `audit/`, junto
con vistas previas cuando no se usa `--no-previews`. En la raíz de campaña se
escriben `campaign_manifest.json` y `campaign_summary.csv`.

## Visualización de resultados 3D

Para producir PNG exteriores, con corte y con secciones X/Y/Z a partir de una
campaña ya generada:

```bash
python scripts/render_external_campaign_3d.py \
  --campaign output/external_campaign_3d_w100 \
  --outdir visualizations/external_campaign_3d_w100 \
  --case CA2_A2_G1_R01
```

Repita el comando para cada caso que quiera inspeccionar. Consulte
`python scripts/render_external_campaign_3d.py --help` para ajustar las
dimensiones de imagen y la ruta de POV-Ray.

## Validación y reproducibilidad

Cada caso se acepta únicamente si cumple, según el flujo utilizado:

- número de partículas, identidad, clase y medida objetivo;
- relación de aspecto máxima y características geométricas mínimas;
- contención completa dentro del dominio;
- ausencia de solapes SAT por encima de la tolerancia;
- topología cerrada, orientada y sin entidades degeneradas;
- matriz explícita y materiales diferenciados;
- lectura de retorno de los archivos TXT sin pérdida de información;
- distribución espacial no segregada por tamaño;
- suma de áreas o volúmenes compatible con el dominio.

La misma semilla y configuración producen la misma selección granulométrica,
formas, orden pseudoaleatorio y estructura de campaña. Los informes de auditoría
registran semillas derivadas, opciones resueltas, métricas y fallos controlados.

Ejecute la suite completa antes de integrar cambios:

```bash
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider
```

La CI añade Ruff, cobertura global mínima de 70 % y documentación MkDocs
estricta. Los comandos completos están en [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Estructura del repositorio

- `external_postprocess/`: campaña externa, empaquetamiento, topología,
  exportadores, validadores y motores 3D.
- `examples/`: configuraciones de campaña y granulometrías de ejemplo.
- `scripts/`: instalación, operación en servidor, auditoría y renderizado.
- `tests/`: pruebas unitarias, de integración y de contratos de producción.
- `neper_delaunay.py`: interfaz principal de teselación y modelo partícula-matriz.
- `neper_topology.py`: lector y normalizador del formato `.tess`.
- `particle_*.py`: planificación, geometría, solución de contenedores, ejecución
  y validación del modelo partícula-matriz.
- `patches/`: ajuste reproducible para compilar Neper sin OpenMP.

## Desarrollo responsable

No edite manualmente resultados para convertir un caso fallido en válido. Los
cambios geométricos deben acompañarse de pruebas y conservar las validaciones
independientes. Las salidas de campañas, entornos virtuales, dependencias
compiladas, imágenes y documentos de investigación deben permanecer fuera de
Git.

## Excepciones técnicas documentadas

Este repositorio precede a la plantilla Python de MC-Andes y conserva módulos
planos además del paquete `external_postprocess`; migrarlos a `src/` alteraría
interfaces existentes. Asimismo, la evidencia de la campaña 3D sella
`requirements.txt`, la configuración productiva y el núcleo Python. Por ello:

- CI cubre Python 3.11 y 3.12; Python 3.13 queda pendiente de validar el stack
  científico fijado;
- Ruff comienza con errores críticos de sintaxis y nombres; la adopción del
  perfil completo `E/F/I/B/UP` será incremental;
- no se hará una migración masiva de layout, formato o tipado junto con cambios
  numéricos.

Estas excepciones protegen la reproducibilidad y no reducen pruebas, cobertura,
revisión por pares, documentación ni protección de `main`.

## Citación

Use los metadatos de [`CITATION.cff`](CITATION.cff). Hasta publicar la primera
release, cite además el commit exacto utilizado y la configuración de campaña.

## Seguridad y licencia

Las vulnerabilidades se reportan de forma privada según
[`SECURITY.md`](SECURITY.md). El código propio se distribuye bajo la
[licencia MIT](LICENSE). Neper, Gmsh, PyBullet, OSQP y las demás dependencias
externas conservan sus licencias respectivas y no quedan relicenciadas por este
repositorio.

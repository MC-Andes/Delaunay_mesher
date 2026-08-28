# Teselaciones y modelo partícula–matriz para FEM

La idea del proyecto es sencilla: llenar un paralelepípedo con granos
poliedricos arbitrarios, decidir si hace falta mallarlo y revisar que el
resultado tenga sentido antes de usarlo en un modelo FEM de fractura.

El modo histórico `tessellation` no separa fases ni asigna materiales: cada
grano queda identificado como grupo físico. El modo nuevo `particle-matrix` sí
construye partículas poliédricas reducidas dentro de una única matriz uniforme,
con interfaces compartidas y grupos listos para asignar propiedades FEM. En
ninguno de los dos modos se asignan todavía leyes constitutivas, ITZ ni elementos
cohesivos.

## Modelo partícula–matriz 2D/3D

Este modo interpreta los diámetros del CSV como diámetros equivalentes en
pulgadas. Los porcentajes se refieren solo a la fase de partículas; la fracción
global respecto del dominio se fija aparte con `--particle-fraction`. En 2D se
trabaja con áreas y en 3D con volúmenes. Los dos planes son independientes.

El planificador calcula conteos continuos, reserva al menos una partícula por
clase, reparte enteros por restos mayores y mejora la solución mediante
intercambios unitarios con un criterio lexicográfico. Si el error máximo no cabe
en `--gradation-tolerance`, el comando falla y recomienda aumentar el número de
partículas; nunca cambia los diámetros ni los porcentajes.

Después, el flujo:

1. calcula automáticamente el lado del cuadrado o cubo para obtener la fracción
   global solicitada;
2. genera una celda Laguerre 2D/3D por partícula con objetivos individuales,
   directamente o mediante una continuación desde capacidades balanceadas;
3. conserva IDs reproducibles aunque Neper ordene internamente los tamaños
   durante la inicialización por empaquetamiento;
4. reduce cada celda respecto de su centroide geométrico con
   `s=(medida_partícula/medida_celda)^(1/D)`;
5. elimina microaristas y, en 3D, microcaras menores que el umbral físico,
   reconstruye la envolvente convexa y recupera exactamente la medida objetivo;
6. escribe una sola región `MATRIX`, una región por partícula y fronteras
   compartidas sin conservar las interfaces artificiales de los contenedores;
7. opcionalmente genera triángulos 2D o tetraedros 3D conformantes con Gmsh.

La política exterior de esta versión es `contained`: cada partícula queda
estrictamente dentro de su contenedor y la matriz alcanza todas las caras del
espécimen. `PARTICLE_MATRIX_INTERFACE` y el mapa por `particle_id` se conservan
para añadir una ITZ en una etapa futura.

### CSV granulométrico

El encabezado es exacto y los porcentajes deben sumar 100:

```csv
diameter_in,particle_volume_percent
0.0625,10
0.1250,25
0.1875,30
0.2500,20
0.3750,15
```

El caso está en `examples/gradation_case_001.csv`. También se incluye
`examples/gradation_uniform_smoke.csv` para pruebas geométricas pequeñas.

### Control de microaristas y microcaras

`--minimum-feature-ratio` fija el tamaño mínimo respecto del menor diámetro de
la granulometría. Su valor predeterminado `0.05` equivale a `0.003125 in` para
el CSV de referencia. En 2D se controla cada arista; en 3D se controlan tanto
las aristas como el diámetro equivalente de cada cara. `0` recupera la
homotecia sin regularización.

La regularización no elimina partículas, no cambia los cinco diámetros ni la
fracción partícula/matriz. Solo retira la restricción o el vértice que produce
el rasgo subresuelto, reconstruye un polígono/poliedro convexo, lo reescala a
su área/volumen exacto y vuelve a comprobar contención y no solapamiento. Las
métricas por partícula quedan en `particle_geometry_report.json` y la geometría
final explícita en `particle_shapes.json`.

Un corte plano exacto de un modelo 3D todavía puede mostrar una sección muy
pequeña cuando el plano roza una partícula grande. Esa sección rasante no es un
grano pequeño ni una microcara del modelo; la superficie 3D y
`particle_shapes.json` conservan el tamaño completo correcto.

### Caso de referencia 3D, 1000 partículas y sin malla

```bash
python neper_delaunay.py \
  --model particle-matrix \
  --spatial-dimension 3 \
  --particle-count 1000 \
  --particle-fraction 0.50 \
  --gradation-file examples/gradation_case_001.csv \
  --gradation-tolerance 0.01 \
  --seed 20260824 \
  --container-strategy continuation \
  --continuation-initial-step 0.10 \
  --continuation-min-step 0.00625 \
  --balanced-maximum-scale 0.95 \
  --container-stage-maxiter 10000 \
  --minimum-feature-ratio 0.05 \
  --mesher none \
  --outdir particle_case_001_3d
```

El plan determinista produce conteos `[677, 217, 79, 22, 5]`, volumen de
partículas `0.8991684052 in³` y lado `1.2160656223 in`; estas cifras están
cubiertas por pruebas unitarias. Con la estrategia de continuación, la puerta
real alcanzó `lambda=1` en siete etapas, produjo 1000 contenedores válidos y
cero partículas imposibles. El error máximo de volumen fue `0.0486604`, el RMS
`0.0128517` y el error relativo del dominio `5.40e-13`. Los factores homotéticos
quedaron entre `0.781229` y `0.806056`; la geometría final también fue válida.
Con `--minimum-feature-ratio 0.05`, la arista mínima pasó de
`3.0020e-05 in` a `0.0031304 in` y el diámetro equivalente mínimo de cara de
`5.5718e-05 in` a `0.0031271 in`. Se regularizaron 663 partículas mediante
1173 operaciones, sin modificar ningún diámetro, volumen ni la fracción global
de partículas.

El caso real 2D de 50 partículas usa el mismo umbral `0.003125 in`: su arista
mínima pasó de `0.0010269 in` a `0.0052784 in`; se regularizaron 3 partículas
y todas las comprobaciones geométricas siguieron siendo válidas.

### Exportar las visualizaciones corregidas

El exportador 3D escribe vistas completas, de corte, secciones exacta y
representativa, la teselación previa y archivos con caras poligonales reales
para ParaView:

```bash
python scripts/export_particle_visualization.py \
  --result-dir particle_case_001_3d_corrected_output \
  --outdir visualizations/n1000_corrected \
  --render-png
```

La sección representativa omite únicamente intersecciones rasantes con diámetro
equivalente menor que la mitad del diámetro de la clase mínima o ancho menor que
un cuarto de ese diámetro. Es un filtro de presentación; la sección exacta y
los archivos de ParaView conservan todas las partículas completas.

El equivalente 2D genera la vista simultánea partícula–matriz y la teselación
anterior a la reducción:

```bash
python scripts/export_particle_visualization_2d.py \
  --result-dir particle_case_2d_50_corrected_output \
  --outdir visualizations/n50_2d_corrected \
  --render-png
```

### Estrategias de contenedor y reanudación

`--container-strategy direct` sigue siendo el valor predeterminado para
regresión y casos pequeños. `continuation` resuelve primero capacidades
balanceadas:

```text
C_bal,i = max(gamma P_i, tau),  gamma = 1 / s_max^D
```

`tau` se obtiene por *water filling* para conservar exactamente la medida del
dominio. Después el solver interpola hasta los objetivos estrictos, adapta el
paso de `lambda`, reutiliza coordenadas y pesos Laguerre y corrige por celda el
cuadrado de los pesos. Si aparece una degeneración topológica, solo perturba de
forma determinista las semillas afectadas.

Las opciones principales son:

```text
--container-strategy {direct,continuation}
--continuation-initial-step 0.10
--continuation-min-step 0.00625
--balanced-maximum-scale 0.95
--container-stage-maxiter 10000
--resume-container-search PATH
--minimum-feature-ratio 0.05
```

Una búsqueda interrumpida se reanuda desde un directorio de salida o desde su
`container_continuation_report.json`. Antes de continuar se vuelven a validar
el TESS, `.stcell`, los objetivos y la firma del plan; una búsqueda ya completa
se reutiliza sin repetir sus etapas aceptadas:

```bash
python neper_delaunay.py \
  --model particle-matrix \
  --spatial-dimension 3 \
  --particle-count 1000 \
  --particle-fraction 0.50 \
  --gradation-file examples/gradation_case_001.csv \
  --gradation-tolerance 0.01 \
  --seed 20260824 \
  --container-strategy continuation \
  --resume-container-search particle_case_001_3d \
  --mesher none \
  --outdir particle_case_001_3d_resumed
```

### Casos mallados pequeños

Una prueba 3D rápida con una sola clase:

```bash
python neper_delaunay.py \
  --model particle-matrix \
  --spatial-dimension 3 \
  --particle-count 10 \
  --particle-fraction 0.50 \
  --gradation-file examples/gradation_uniform_smoke.csv \
  --mesher gmsh \
  --outdir particle_smoke_3d
```

El mismo CSV de referencia alcanza la tolerancia predeterminada en 2D desde el
caso probado de 50 partículas:

```bash
python neper_delaunay.py \
  --model particle-matrix \
  --spatial-dimension 2 \
  --particle-count 50 \
  --particle-fraction 0.50 \
  --gradation-file examples/gradation_case_001.csv \
  --gradation-tolerance 0.01 \
  --mesher gmsh \
  --outdir particle_case_2d_50
```

El tamaño automático cumple `h <= diámetro_mínimo/4`; `--mesh-size` permite
anularlo explícitamente. En `particle-matrix` solo se admiten `--mesher none` y
`--mesher gmsh`. Las rutas `neper` y `both` se rechazan porque mallarían las
celdas contenedoras, no las fases reducidas.

### Archivos y grupos del modo nuevo

Los resultados auditables principales son:

- plan: `gradation_input.csv`, `particle_plan.json`,
  `gradation_report.csv`, `particle_instances.csv` y
  `particle_container_targets.txt`; `container_target_plan.json` conserva
  `gamma`, `tau` y los extremos balanceado/estricto, y
  `particle_container_ids.txt` documenta el reordenamiento reproducible que
  necesita la inicialización por empaquetamiento;
- contenedores: `container_tessellation.tess`, `.geo`, `.stcell`,
  `container_report.json`, `constraint_search_report.json` y, en continuación,
  `container_continuation_report.json` más un directorio auditable por etapa en
  `construction/` con objetivos, warm start, log e historial de convergencia;
- fases: `particle_matrix.geo`, `particle_geometry_report.json`,
  `particle_shapes.json` y `physical_groups.json`;
- malla opcional: `mesh_gmsh.msh`, `.vtu`, `.inp` y
  `mesh_gmsh_report.json`;
- síntesis: `summary.json`, con configuración solicitada/derivada, semillas,
  tiempos, teselación, fases, malla y validez global. También se escribe una
  síntesis parcial y JSON finito cuando la búsqueda falla de forma controlada.

Los grupos son `MATRIX`, `PARTICLE_CLASS_<class_id>`,
`PARTICLE_MATRIX_INTERFACE`, `X0`, `X1`, `Y0`, `Y1` y, en 3D, `Z0`, `Z1`.
El MSH conserva entidades de interfaz; el INP exporta `ELSET` por fase y `NSET`
para interfaces y fronteras.

### Validaciones y pruebas

Se comprueban el esquema del CSV, los conteos y errores granulométricos, la
medida del dominio, topología TESS cerrada, centroides interiores, factores
`0<s<1`, diámetro final, contención, ausencia de solapamientos, matriz positiva,
fracción global, tamaño mínimo de rasgos, interfaces y grupos. La malla añade jacobianos, duplicados,
degeneración, medida por fase, conectividad, componentes, fronteras y calidad.

La suite cotidiana no necesita ejecutar programas externos:

```bash
.venv/bin/pytest -q
```

Las puertas reales se habilitan de forma explícita:

```bash
RUN_PARTICLE_INTEGRATION_TESTS=1 .venv/bin/pytest -q -m integration
RUN_PARTICLE_SCALING_TESTS=1 .venv/bin/pytest -q -m slow
RUN_PARTICLE_CONTINUATION_TESTS=1 .venv/bin/pytest -q \
  tests/test_particle_pipeline.py::test_real_progressive_continuation_gate
RUN_PARTICLE_1000_TEST=1 .venv/bin/pytest -q \
  tests/test_particle_pipeline.py::test_real_reference_1000_particle_geometry_without_mesh
```

Las pruebas de escalamiento dependen del hardware. Una sola región 3D con
muchas cavidades y una malla controlada por el diámetro mínimo puede consumir
tiempo y memoria considerables; conviene progresar 10 → 50 → 100 → 250 → 1000
y reservar el mallado de 1000 partículas para un estudio de costo específico.

### Límites verificados

En este entorno se verificaron con Neper y Gmsh los flujos completos 2D con 50
partículas, 3D multiclase con 10 y 3D uniforme con 50, además de los casos
pequeños 2D/3D con y sin malla. La continuación multiclase sin malla alcanzó
también N=100, N=250 y N=1000. La BRep sintética comprobó una sola matriz y
adyacencias de interfaz compartidas.

| Puerta real | Neper | Geometría | Gmsh + validación | Malla | Error máx. contenedor |
|---|---:|---:|---:|---:|---:|
| 2D, N=50, regularizado, sin malla | 17.01 s | 0.013 s | no aplica | no aplica | 0.00110 |
| 3D, N=10, multiclase | 0.54 s | 0.064 s | 2.00 s | 7939 nodos / 39777 tetraedros | 0.00143 |
| 3D, N=50, uniforme | 12.17 s | 0.93 s | 2.96 s | 10463 nodos / 56410 tetraedros | 0.00028 |
| 3D, N=100, multiclase, continuación, sin malla | 21.26 s | 2.11 s | no aplica | no aplica | 0.04934 |
| 3D, N=250, multiclase, continuación, sin malla | 206.78 s | 7.58 s | no aplica | no aplica | 0.01688 |
| 3D, N=1000, multiclase, continuación, regularizado, sin malla | 1001.16 s | 409.43 s | no aplica | no aplica | 0.04866 |

Los tiempos corresponden a este equipo y sirven como registro de escala, no
como garantía de rendimiento en otro sistema.

La ruta directa de Neper 5.0.0 sigue sin resolver por sí sola la disparidad
volumétrica 216:1 del caso multiclase N=1000; por eso continúa disponible como
regresión, pero no es el comando recomendado para esa puerta. La continuación
reduce inicialmente la relación de capacidades a menos de 26:1 y luego recupera
los objetivos originales sin cambiar diámetros, porcentajes ni la tolerancia
solicitada. En las tres puertas multiclase registradas alcanzó `lambda=1`, sin
celdas inválidas o imposibles, con cruce TESS/`.stcell` válido. El mallado de
1000 partículas permanece fuera de esta puerta: el resultado verificado usa
`--mesher none` y valida la BRep, pero no su costo de tetraedrización.

<!-- Registro histórico de la limitación superada por continuation:
considera esto una restricción física incumplida: no expande partículas, no
reescalona diámetros y no relaja automáticamente `--max-volume-difference`.
La geometría 3D uniforme ya está verificada con 50 partículas. Conviene probar
más regularización o subconjuntos antes de declarar la granulometría multiclase
3D de 100/250/1000 como soportada; con N=50 esa granulometría ni siquiera puede
cumplir todavía la tolerancia discreta de 0.01. -->

`--mesher none` valida la topología TESS, su cruce con `.stcell`, la homotecia,
la contención, los solapamientos y la BRep emitida sin buscar Gmsh. Por diseño,
solo `--mesher gmsh` confirma además que el kernel de Gmsh abre y malla esa
geometría.

## Cómo está hecho

El archivo principal es `neper_delaunay.py`. En el modo predeterminado hace lo
siguiente:

1. Neper genera varias teselaciones Laguerre directamente en 3D, con posiciones
   y pesos `x,y,z,w` libres para acercarse a los volúmenes objetivo.
2. Se prueban cuatro semillas y varias intensidades de regularización. No se
   usan patrones 2D, extrusiones, capas ni prismas repetidos.
3. Se descarta cualquier candidato que incumpla el volumen o que tenga celdas
   sin suficientes caras inclinadas en 3D. Si hay inclusiones, sus volúmenes y
   los de la matriz se revisan como dos poblaciones distintas.
4. Entre los candidatos válidos se escoge el de menor complejidad de caras:
   primero el menor máximo por celda y después el menor promedio.
5. Según `--mesher`, el programa puede detenerse después de validar la
   teselación, producir una malla con Neper, otra con Gmsh o las dos. Las mallas
   pasan por las mismas comprobaciones.

“Mínimo” significa el menor valor encontrado dentro de la búsqueda reproducible
que ejecuta el programa; no es una prueba matemática del mínimo global de todas
las teselaciones posibles.

## Las caras son una opción, no un fallback

Hay dos comportamientos explícitos:

```bash
# Predeterminado: minimiza las caras y mantiene obligatorio el volumen
python neper_delaunay.py --face-mode minimize

# Alternativo: exige 5–10 caras y falla si ningún candidato las cumple
python neper_delaunay.py \
  --face-mode range \
  --min-faces 5 \
  --max-faces 10
```

El programa nunca empieza con 5–10 y luego relaja la condición sin avisar. En
`minimize`, ese intervalo ni siquiera es una condición de aceptación. En
`range`, es obligatorio y no existe fallback automático.

Sin inclusiones, la condición de volumen se conserva exactamente como antes en
ambos modos:

```text
(volumen_maximo - volumen_minimo) / volumen_objetivo <= 0.05
```

Se comparan los extremos para que un promedio no esconda una celda demasiado
grande o demasiado pequeña.

Con inclusiones esa comparación global sería engañosa: una inclusión grande y
una celda de matriz pequeña pueden ser ambas correctas. Por eso se aplica la
misma fórmula por separado dentro de las inclusiones y dentro de la matriz.
También se comprueba aparte la fracción volumétrica total de inclusiones.

## Generar únicamente la teselación

`--mesher none` construye y valida la geometría sin ejecutar ningún mallador:

```bash
python neper_delaunay.py \
  --cells 100 \
  --face-mode minimize \
  --mesher none \
  --outdir tessellation_output
```

En este modo no se busca el ejecutable de Gmsh, no se calcula un tamaño de
elemento y no se llaman las funciones de mallado de Neper ni Gmsh. El resultado
puede ser válido basándose solo en la geometría; `summary.json` deja
`"meshes": {}`. Los archivos principales son `tessellation.tess`,
`tessellation.geo`, `tessellation.stcell`, `tessellation_report.json`,
`irregularity_report.json`, `constraint_search_report.json` y `summary.json`.
No se crean archivos `mesh_neper.*`, `mesh_boundary.*` ni `mesh_gmsh.*`.

## Configurar celdas para inclusiones

Las inclusiones se describen con tres categorías, pero solo se dan dos porque
la tercera se calcula:

- cantidad: `--inclusion-count` o `--inclusion-cell-fraction`;
- volumen total: `--inclusion-volume-fraction`;
- tamaño individual: `--inclusion-cell-volume` o
  `--inclusion-equivalent-diameter`.

No se pueden usar a la vez las dos opciones de una misma categoría ni entregar
las tres categorías. Por ahora esta población se admite con la morfología
predeterminada `irregular`, ya que allí los tamaños entran realmente en la
optimización Laguerre. No se toma una teselación uniforme para etiquetarla al
final.

Cantidad directa más fracción volumétrica total:

```bash
python neper_delaunay.py \
  --cells 100 \
  --mesher none \
  --inclusion-count 10 \
  --inclusion-volume-fraction 0.20
```

Fracción del número de celdas más diámetro individual:

```bash
python neper_delaunay.py \
  --cells 100 \
  --mesher none \
  --inclusion-cell-fraction 0.10 \
  --inclusion-equivalent-diameter 0.30
```

Fracción volumétrica más volumen individual; aquí se deriva el número entero:

```bash
python neper_delaunay.py \
  --cells 100 \
  --mesher none \
  --inclusion-volume-fraction 0.15 \
  --inclusion-cell-volume 0.008
```

El volumen y el diámetro esférico equivalente son dos formas de expresar el
mismo tamaño:

```text
volumen = pi / 6 * diametro^3
diametro = (6 * volumen / pi)^(1/3)
```

El diámetro usa las mismas unidades de longitud de `--dimensions`; el volumen
usa esas unidades al cubo. La celda sigue siendo un poliedro 3D arbitrario: el
diámetro solo describe la esfera que tendría su mismo volumen.

Cuando una fracción implica un conteo no entero se escoge el entero más
cercano. Para la combinación fracción volumétrica + tamaño, el error absoluto
predeterminado permitido es `0.01`, es decir, un punto porcentual. Se puede
cambiar con `--inclusion-volume-fraction-tolerance`. Si ni el entero inferior
ni el superior permiten cumplirlo, el programa falla mostrando ambos conteos,
la fracción que produciría cada uno y sus desviaciones; nunca presenta el
redondeo como coincidencia exacta.

Neper recibe `inclusion_cell_targets.txt`, con un volumen objetivo por línea y
por ID. Los IDs reservados se eligen de forma determinista con `--seed`, las
celdas restantes se reparten el volumen de matriz y la suma de los objetivos
coincide con el dominio. Los grupos físicos de las mallas siguen siendo uno por
celda: no se combinan todas las inclusiones en una fase única.

`inclusion_report.json` guarda lo solicitado, lo derivado, el redondeo, los IDs
de inclusión y matriz, los volúmenes y diámetros objetivo y reales, la fracción
volumétrica obtenida, las desviaciones, tolerancias y cada comprobación. La
misma información aparece en la clave `inclusions` de `summary.json`. El campo
`materials_or_fem_phases_assigned` permanece en `false` porque esto todavía no
asigna materiales ni fases FEM.

## Por qué también se usa Gmsh

Neper es la herramienta natural para crear estas teselaciones y además trae su
propio mallador. Aun así, comprobar todo únicamente con Neper deja una prueba
bastante cerrada. Gmsh es una librería más grande, conocida y usada en muchos
flujos FEM, así que sirve como un buen punto de comparación sobre la correcta
generación de la geometría.

Para evitar problemas al tetraedrizar muchas regiones que comparten caras,
Neper prepara una sola triangulación superficial conformante. Gmsh rellena cada
volumen usando esos mismos nodos y triángulos de interfaz. Así la segunda ruta
sigue siendo un mallado volumétrico hecho por Gmsh y no pierde continuidad
entre granos.

## Preparar el entorno

Todo queda en el mismo entorno local `.venv`:

```bash
./scripts/setup_environment.sh
source .venv/bin/activate
```

El instalador incluye Neper 5.0.0, Gmsh 4.15.2 y su API de Python, GSL, NumPy,
meshio, pytest, CMake y Ninja. En macOS, Neper se compila sin OpenMP para no
depender de otra instalación externa; el ajuste está guardado en
`patches/neper-5.0.0-no-openmp.patch`.

## Ejecutar la prueba

La prueba completa predeterminada usa 100 celdas, minimiza las caras, conserva
la diferencia de volumen en 5 % y genera las dos mallas:

```bash
python neper_delaunay.py \
  --cells 100 \
  --face-mode minimize \
  --max-volume-difference 0.05 \
  --mesher both
```

También se puede ejecutar un solo mallador o ninguno:

```bash
python neper_delaunay.py --cells 100 --mesher neper
python neper_delaunay.py --cells 100 --mesher gmsh
python neper_delaunay.py --cells 100 --mesher both
python neper_delaunay.py --cells 100 --mesher none
```

Las morfologías `voronoi`, `uniform` y `constrained` se conservan como casos de
comparación. `constrained` genera cuboides regulares, así que no representa los
granos arbitrarios buscados aquí.

```bash
python neper_delaunay.py --cells 100 --morphology voronoi
python neper_delaunay.py --cells 100 --morphology uniform
python neper_delaunay.py --cells 100 --morphology constrained
```

Para ver todos los parámetros:

```bash
python neper_delaunay.py --help
```

## Ver la teselación

En macOS conviene renderizar desde la carpeta de salida. Esto evita el problema
de Neper al combinar ciertas rutas completas con el nombre de la imagen:

```bash
cd neper_output
../.venv/bin/neper --rcfile none \
  -V tessellation.tess \
  -datacellcol id \
  -imagesize 900:450 \
  -print irregular
open irregular.png
cd ..
```

## Archivos generados

Los resultados principales quedan en `neper_output/`:

- `tessellation.tess`, `tessellation.geo` y `tessellation.stcell`;
- `constraint_search_report.json`, con todos los candidatos y el criterio de
  selección;
- `irregularity_report.json`, con la comprobación 3D de cada celda;
- `inclusion_cell_targets.txt` e `inclusion_report.json` cuando se configuraron
  inclusiones;
- `mesh_neper.msh`, `.inp`, `.vtk` y `.vtu`;
- `mesh_gmsh.msh`, `.inp` y `.vtu`;
- un reporte JSON por malla y `summary.json` con el resultado completo.

Los candidatos Laguerre 3D quedan en `neper_output/construction/`, separados de
la geometría escogida. El INP de Gmsh incluye un `ELSET` por celda y los `NSET`
`X0`, `X1`, `Y0`, `Y1`, `Z0` y `Z1` para localizar las caras exteriores.

## Qué se valida

Antes de aceptar el resultado se revisa:

- cantidad de celdas, volumen del dominio y diferencia entre volúmenes;
- con inclusiones, uniformidad contra el objetivo dentro de cada población y
  fracción volumétrica total, sin comparar directamente los extremos de ambas;
- poliedros Laguerre construidos realmente en 3D;
- varias caras no alineadas con los ejes en cada una de las celdas;
- variación suficiente de longitudes de arista dentro de cada poliedro;
- variación de conteos de caras y de esfericidad;
- volumen, caja envolvente y conectividad de cada malla;
- jacobianos positivos y ausencia de tetraedros degenerados;
- nodos, elementos e interfaces internas sin duplicados ni huecos;
- una sola componente conectada, cero caras *non-manifold* y un grupo por celda;
- calidad tetraédrica *mean ratio* por encima del umbral configurado.

Esto deja una prueba geométrica y de mallado, no un modelo de fractura completo.
Todavía faltaría escoger la formulación, clasificar las fases, asignar
propiedades y preparar interfaces o elementos cohesivos si el método los usa.

Documentación útil: [Neper -T](https://neper.info/doc/neper_t.html),
[Neper -M](https://neper.info/doc/neper_m.html) y
[manual de Gmsh](https://gmsh.info/doc/texinfo/gmsh.html).

## Generador externo partícula–matriz

`external_postprocess` implementa el contrato descrito en
`EXTERNAL_POSTPROCESSING_DESIGN_PLAN.md` como una herramienta separada. No
añade opciones a `neper_delaunay.py` ni se ejecuta desde el pipeline normal.
El ejemplo incluye las tablas CA1–CA4, A1–A3, G1–G4, los seis escenarios, tres
réplicas y todas las decisiones D1–D12 resueltas o registradas explícitamente.
Por la enmienda geométrica del 28 de agosto de 2026, A1–A3 se conservan en los
IDs históricos, pero la generación activa no crea partículas alargadas: usa
perturbación radial `0.08`, exige `1.0 <= L/D <= 1.35` y controla el número de
caras con `face_count_range: [5, 10]`. En 2D son 5-10 lados del polígono; en
3D son 5-10 caras geométricas reales del poliedro, no puntos ni triángulos
auxiliares de una envolvente:

```bash
.venv/bin/python -m external_postprocess.cli generate-campaign \
  --config examples/external_campaign.json \
  --outdir external_campaign_output
```

La política del ejemplo es `best_discrete` con tolerancia normalizada de 5 %.
`strict_measure` está disponible y falla antes de crear casos cuando un rango
es discretamente imposible, como ocurre con los rangos superiores señalados
en el documento de diseño. La herramienta nunca cambia de política ni reduce
partículas silenciosamente. Para una campaña 3D hay que cambiar `dimension` a
`3`, declarar obligatoriamente `box.Lz` y añadir la componente `z` de las
condiciones de borde.

La campaña 3D equivalente ya está declarada en
`examples/external_campaign_3d_w100.json`: usa una caja de
`100 x 200 x 100 mm`, conserva los 72 IDs y granulometrías, no genera
partículas alargadas y exige 5-10 caras por poliedro. Por ser una población de
hasta 60 % de agregado, usa empaquetamiento incremental con un presupuesto de
5000 barridos y dos reinicios deterministas.

En un servidor, el lanzador reanudable se usa así:

```bash
./scripts/run_external_campaign_3d_server.sh start
./scripts/run_external_campaign_3d_server.sh status
```

La salida queda, por defecto, en `output/external_campaign_3d_w100` y el log
en `.campaign_runtime/external_campaign_3d.log`. El comando siempre usa
`--resume`: conserva los casos cuyo `audit/validation_report.json` es válido,
regenera solo los faltantes o fallidos y actualiza `campaign_summary.csv`
después de cada caso. Las rutas pueden cambiarse con `CAMPAIGN_OUTDIR`,
`CAMPAIGN_CONFIG`, `CAMPAIGN_PYTHON` y `CAMPAIGN_RUNTIME_DIR`.

`stereological_section` es una salida 2D derivada de una población 3D: se
mantiene `dimension: 2`, se declara `box.Lz`, se muestrea y empaca por volumen,
y se exporta la intersección convexa con el plano medio `Z=Lz/2`. La fracción y
granulometría observadas en el plano se reportan, pero no se fuerzan a coincidir
con la distribución volumétrica original.

Cada caso escribe los archivos del lector externo, auditorías JSON/CSV, un PNG
y un `preview.vtm` para ParaView. `input_elements.txt` contiene explícitamente
la matriz: sus columnas iniciales son `element_id,E,nu` y, con
`single_matrix`, la fila 1 usa `E=35000 MPa`, `nu=0.16` y enumera el contorno
exterior más los huecos de todas las partículas. En 2D, el nodo `0` separa
esos bucles; en 3D se conservan IDs firmados de aristas y caras para la
orientación. La validación falla si no encuentra al menos un elemento de
matriz. Todos los archivos escritos se vuelven a leer y se comparan con la
topología original antes de aceptar el caso.

El perfil general generado es `single_matrix`. La implementación sin una
biblioteca booleana externa admite `conforming_partition` únicamente al
exportar geometrías existentes formadas por rectángulos 2D o cajas 3D alineadas
con los ejes; otras formas fallan de manera explícita y nunca cambian de perfil.

Para exportar un `particle_shapes.json` existente o un `geometry.json`
compatible:

```bash
.venv/bin/python -m external_postprocess.cli export-existing \
  --result-dir RESULT_DIR \
  --config materials_and_bc.json \
  --outdir external_export
```

La configuración de exportación debe declarar `source_length_unit` (`mm`,
`cm`, `m` o `in`) y los materiales. Las coordenadas y módulos elásticos se
convierten de forma auditable a N–mm–MPa. Use `--overwrite` de manera explícita
para actualizar un directorio no vacío; sin esa opción no se sobrescribe
contenido existente.

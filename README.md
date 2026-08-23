# Teselación 3D lista para probar en FEM

La idea del proyecto es sencilla: llenar un paralelepípedo con granos
poliedricos arbitrarios, decidir si hace falta mallarlo y revisar que el
resultado tenga sentido antes de usarlo en un modelo FEM de fractura.

Aquí no se separan fases ni se asignan materiales. Cada grano queda identificado
como un grupo físico. También se puede reservar una población geométrica con
tamaños especiales para futuras inclusiones, pero convertirla en una fase FEM,
asignarle material o crear interfaces cohesivas sigue siendo un proceso
posterior.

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

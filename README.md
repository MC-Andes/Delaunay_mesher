# Teselación 3D lista para probar en FEM

La idea del proyecto es sencilla: llenar un paralelepípedo con granos
poliedricos arbitrarios, mallarlo por dos caminos distintos y revisar que el
resultado tenga sentido antes de usarlo en un modelo FEM de fractura.

Aquí no se separan fases ni se asignan materiales. Cada grano queda identificado
como un grupo físico, pero decidir cuáles representan cemento o inclusiones es
un proceso posterior.

## Cómo está hecho

El archivo principal es `neper_delaunay.py`. En el modo predeterminado hace lo
siguiente:

1. Neper genera varias teselaciones Laguerre directamente en 3D, con posiciones
   y pesos libres para acercar los volúmenes entre sí.
2. Se prueban cuatro semillas y varias intensidades de regularización. No se
   usan patrones 2D, extrusiones, capas ni prismas repetidos.
3. Se descarta cualquier candidato cuya diferencia global de volumen sea mayor
   al límite o que tenga celdas sin suficientes caras inclinadas en 3D.
4. Entre los candidatos válidos se escoge el de menor complejidad de caras:
   primero el menor máximo por celda y después el menor promedio.
5. Neper produce una malla tetraédrica y Gmsh produce otra sobre la misma
   geometría. Las dos pasan por las mismas comprobaciones.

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

La condición de volumen sí se conserva en ambos modos:

```text
(volumen_maximo - volumen_minimo) / volumen_objetivo <= 0.05
```

Se comparan los extremos para que un promedio no esconda una celda demasiado
grande o demasiado pequeña.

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

También se puede ejecutar un solo mallador:

```bash
python neper_delaunay.py --cells 100 --mesher neper
python neper_delaunay.py --cells 100 --mesher gmsh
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
- `mesh_neper.msh`, `.inp`, `.vtk` y `.vtu`;
- `mesh_gmsh.msh`, `.inp` y `.vtu`;
- un reporte JSON por malla y `summary.json` con el resultado completo.

Los candidatos Laguerre 3D quedan en `neper_output/construction/`, separados de
la geometría escogida. El INP de Gmsh incluye un `ELSET` por celda y los `NSET`
`X0`, `X1`, `Y0`, `Y1`, `Z0` y `Z1` para localizar las caras exteriores.

## Qué se valida

Antes de aceptar el resultado se revisa:

- cantidad de celdas, volumen del dominio y diferencia entre volúmenes;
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

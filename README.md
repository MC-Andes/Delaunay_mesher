# Cubo Voronoi listo para mallar

La idea de este proyecto es bastante directa: crear un cubo, llenarlo con una
teselación Voronoi 3D y comprobar que esa geometría se puede convertir en una
malla tetraédrica continua. Es una base para representar materiales como
cemento con inclusiones, aunque aquí todavía **no se separan fases ni se asignan
materiales**. Esa parte queda para el flujo posterior.

El script principal es `neper_delaunay.py`. Con una sola ejecución genera la
teselación, construye dos mallas alternativas y revisa que ambas cubran el cubo
sin huecos, solapes ni interfaces abiertas.

## ¿Cómo está armado?

El proceso se hace más o menos así:

1. Neper crea las semillas y recorta la teselación dentro del cubo.
2. La geometría se regulariza para evitar entidades demasiado pequeñas que
   después suelen dar problemas al mallar.
3. Neper genera una primera malla con su módulo `-M`.
4. Gmsh genera una segunda malla volumétrica usando la misma geometría y la
   misma triangulación de las interfaces.
5. Las dos mallas pasan por exactamente las mismas comprobaciones de volumen,
   conectividad, orientación y calidad.

Cada celda Voronoi queda guardada como un grupo físico independiente. Esto no
significa que ya sea una fase distinta; simplemente deja la información lista
para clasificar las celdas más adelante.

## ¿Por qué también se usa Gmsh?

Neper es la herramienta natural para crear y mallar este tipo de teselaciones,
pero revisar el resultado solo con Neper deja una comparación bastante cerrada.
Gmsh es una librería mucho más conocida, grande y usada en flujos FEM muy
distintos. Por eso se agregó como segundo mallador: si ambos pueden llenar la
misma geometría y pasan las mismas pruebas, hay un punto de comparación más
claro sobre si la teselación está bien construida.

Hay un detalle importante. Gmsh puede tener errores PLC cuando intenta
tetraedrizar de una sola vez muchas regiones que comparten caras coplanares. Para
evitarlo, Neper prepara una única malla superficial conformante y Gmsh
tetraedriza el interior de cada celda por separado. Después se ensamblan los
volúmenes usando exactamente los mismos nodos y triángulos de interfaz. Así
Gmsh sigue generando todos los tetraedros de la segunda ruta, pero no se pierde
la continuidad entre celdas.

## Preparar el entorno

Todo se instala localmente en `.venv`; no hace falta mezclar Conda, Homebrew y
paquetes de Python en varios entornos.

```bash
./scripts/setup_environment.sh
source .venv/bin/activate
```

El instalador deja disponibles:

- Neper 5.0.0;
- Gmsh 4.15.2 y su API de Python;
- GSL 2.8;
- NumPy, meshio y pytest;
- CMake y Ninja para compilar Neper.

En macOS, Neper se compila sin OpenMP. Esto hace que una corrida grande pueda
tardar varios minutos, pero evita depender de una instalación externa de
OpenMP. El pequeño ajuste necesario para Neper 5.0.0 está guardado en
`patches/neper-5.0.0-no-openmp.patch`.

## Probarlo

Una prueba corta y cómoda para revisar que todo funciona:

```bash
python neper_delaunay.py \
  --cells 12 \
  --seed 7 \
  --mesh-size 0.15 \
  --mesher both \
  --outdir test_output
```

El caso normal usa 100 celdas y calcula automáticamente el tamaño de elemento:

```bash
python neper_delaunay.py --cells 100 --mesher both
```

También se puede ejecutar una sola ruta:

```bash
python neper_delaunay.py --cells 100 --mesher neper
python neper_delaunay.py --cells 100 --mesher gmsh
```

La opción predeterminada es un Voronoi Poisson. Si se quieren volúmenes más
parecidos entre sí, se puede pedir la optimización de Laguerre:

```bash
python neper_delaunay.py --cells 100 --morphology uniform
```

Para ver todos los parámetros:

```bash
python neper_delaunay.py --help
```

## ¿Qué archivos salen?

En el directorio indicado por `--outdir` aparecen:

- `tessellation.tess`, `tessellation.geo` y `tessellation.stcell`;
- `mesh_neper.msh`, `mesh_neper.inp`, `mesh_neper.vtk` y `mesh_neper.vtu`;
- `mesh_gmsh.msh`, `mesh_gmsh.inp` y `mesh_gmsh.vtu`;
- un registro `.log` por cada etapa;
- informes JSON por malla y un `summary.json` con la comparación final.

El INP generado para la ruta Gmsh incluye un `ELSET` por celda y los `NSET`
`X0`, `X1`, `Y0`, `Y1`, `Z0` y `Z1`. Estos últimos sirven para localizar las
seis caras exteriores del cubo cuando se definan condiciones de frontera.

## ¿Qué se revisa antes de aceptar una malla?

El script no se limita a comprobar que el archivo exista. Para considerar una
malla válida exige:

- volumen total y caja envolvente iguales al cubo solicitado;
- jacobianos positivos y ningún tetraedro degenerado;
- ausencia de nodos y elementos duplicados o huérfanos;
- una sola componente conectada;
- cero caras no-manifold;
- cero caras de frontera abiertas dentro del cubo;
- un grupo volumétrico por celda;
- calidad tetraédrica *mean ratio* por encima del umbral configurado.

No se obliga a que todas las celdas tengan entre 5 y 10 caras ni a que sus
volúmenes sean casi iguales. Esas condiciones pueden rechazar un Voronoi 3D
perfectamente válido y no dicen por sí solas si la malla sirve para FEM.

## Lo que todavía no hace

Esta es una prueba de geometría y mallado. Para llegar a un modelo de fractura
completo todavía habría que agregar, según el método elegido, la clasificación
de fases, propiedades de material, duplicación de interfaces, elementos
cohesivos o la formulación de fractura correspondiente.

Documentación útil: [Neper -T](https://neper.info/doc/neper_t.html),
[Neper -M](https://neper.info/doc/neper_m.html) y
[manual de Gmsh](https://gmsh.info/doc/texinfo/gmsh.html).

# Handoff autocontenido: modelo partícula–matriz 2D/3D y caso multiclase N=1000

Fecha de actualización: `2026-08-24`.

## 1. Propósito y estado actual

Este documento contiene todo el contexto necesario para continuar el trabajo en
un hilo nuevo, sin depender de conversaciones anteriores.

El proyecto implementa un modelo geométrico formado por partículas poligonales
o poliédricas irregulares dentro de una única matriz uniforme. Las partículas
se obtienen reduciendo homotéticamente celdas Laguerre generadas por Neper. La
geometría final puede validarse sin malla o mallarse de forma conformante con
Gmsh.

El flujo seguro está implementado y probado en 2D y 3D. El único criterio de
escalamiento pendiente es la convergencia del caso de referencia multiclase 3D
con 1000 partículas. El plan matemático de ese caso es correcto, pero Neper
5.0.0 no consiguió contenedores admisibles en cuatro intentos directos.

Estado resumido:

- planificador granulométrico: terminado;
- CLI independiente `particle-matrix`: terminada;
- parser TESS común 2D/3D: terminado;
- contraste TESS contra `.stcell`: terminado;
- homotecia y validación geométrica: terminadas;
- matriz única con cavidades e interfaces compartidas: terminada;
- mallado y validación 2D/3D: terminados;
- exportaciones MSH, VTU e INP: terminadas;
- regresión del modelo histórico: preservada;
- casos reales hasta 50 partículas: verificados;
- caso multiclase 3D/N=1000: plan válido, optimización de contenedores pendiente.

La siguiente etapa no debe reescribir el flujo completo. Debe mejorar
específicamente la generación de contenedores mediante continuación gradual,
warm starts e inicialización con holgura balanceada.

## 2. Repositorio y entorno verificado

Repositorio:

```text
/Users/nuseche/Desktop/Diego_uribe
```

Punto de entrada:

```text
neper_delaunay.py
```

Revisión base del repositorio:

```text
c9767fa
```

El código y las pruebas descritos aquí existen en el árbol de trabajo local y
todavía no están consolidados en un commit posterior a esa revisión base.

Entorno local comprobado:

```text
Python  3.9.6
Neper   5.0.0
Gmsh    4.15.2
```

Los ejecutables están en `.venv/bin`. La configuración de `pytest.ini` ya
incluye la raíz del repositorio en `sys.path`, por lo que no hace falta definir
`PYTHONPATH=.`.

Suite cotidiana verificada:

```bash
cd /Users/nuseche/Desktop/Diego_uribe
.venv/bin/pytest -q
```

Resultado actual:

```text
148 passed, 14 skipped
```

## 3. Contrato físico que debe preservarse

Las siguientes decisiones continúan siendo requisitos cerrados:

1. Los tamaños del CSV son diámetros equivalentes, no radios.
2. Los diámetros se expresan en pulgadas.
3. El modelo admite exactamente dos dimensiones independientes: 2D y 3D.
4. El modelo 2D usa áreas y espesor unitario; no es una sección ni una extrusión
   del modelo 3D.
5. Cada celda contenedora produce exactamente una partícula.
6. El número de celdas es igual al número de partículas.
7. Los porcentajes granulométricos se refieren a la fase de partículas, no al
   dominio completo.
8. La fracción global de partículas se controla mediante un parámetro separado.
9. El lado del cuadrado o cubo se deriva automáticamente.
10. Las partículas se generan mediante reducción homotética respecto del
    centroide geométrico de su contenedor.
11. La matriz es una única fase uniforme y ocupa el complemento de las
    partículas.
12. Partícula y matriz comparten la misma interfaz; no hay vacío intermedio.
13. La frontera exterior es física y la matriz alcanza todas sus caras.
14. La política actual es `contained`: ninguna partícula puede ser cortada por
    la frontera.
15. El ITZ no se genera todavía, pero las interfaces conservan metadatos para
    añadirlo posteriormente.
16. Los diámetros, porcentajes o la fracción global nunca se modifican para
    ocultar un fallo de Neper.

## 4. Arquitectura implementada

### `neper_delaunay.py`

Responsabilidades:

- parser de CLI;
- ruta histórica `tessellation`;
- bifurcación temprana hacia `particle-matrix`;
- utilidades compartidas para ejecutar herramientas externas;
- análisis histórico de irregularidad, ahora consumiendo el parser TESS común.

El modelo histórico sigue siendo el valor predeterminado:

```text
--model tessellation
```

### `particle_model.py`

Responsabilidades:

- lectura estricta del CSV;
- fórmulas de área y volumen equivalente;
- conteos continuos;
- reparto entero por restos mayores;
- refinamiento determinista mediante intercambios unitarios;
- cálculo del dominio;
- creación reproducible de instancias;
- escritura de los reportes del plan.

No reutiliza el `InclusionPlan` histórico.

### `neper_topology.py`

Responsabilidades:

- un único parser estructurado de TESS 2D/3D;
- vértices, aristas, caras, polígonos, poliedros y fronteras;
- orientaciones firmadas;
- IDs lógicos de celda;
- área, volumen, centroide y caja envolvente;
- cierre, orientación, degeneración y centroide interior;
- adaptador hacia `particle_geometry.ConvexCell`.

El análisis histórico de irregularidad también usa este módulo. No debe volver
a introducirse otro parser manual en `neper_delaunay.py` o en el pipeline nuevo.

### `particle_geometry.py`

Responsabilidades:

- representación de celdas convexas;
- cálculo de medida y centroide;
- normalización robusta de caras mediante el vector de Newell;
- reducción homotética;
- diámetro equivalente final;
- contención;
- detección de solapamiento mediante SAT;
- creación de una BRep Gmsh conformante;
- una única región de matriz con huecos;
- regiones independientes por partícula;
- reutilización de las mismas curvas o caras en las interfaces.

Las tolerancias geométricas son relativas a la escala de la celda. Hay pruebas
entre factores de longitud `1e-6` y `1e6`.

### `particle_pipeline.py`

Responsabilidades:

- validación de argumentos del modo nuevo;
- generación de semillas deterministas;
- escritura de objetivos de contenedor;
- búsqueda de candidatos Neper;
- cruce de TESS contra `.stcell`;
- aceptación y selección de candidatos;
- construcción de partículas y matriz;
- ejecución opcional de Gmsh;
- reportes y resumen global.

### `particle_validation.py`

Responsabilidades:

- validación común de mallas de fases;
- triángulos en 2D y tetraedros en 3D;
- jacobianos positivos;
- elementos duplicados o degenerados;
- medida del dominio y por fase;
- fracción global;
- matriz conectada;
- una componente por partícula;
- interfaces conformantes;
- variedad topológica;
- fronteras externas completas;
- calidad mínima configurable;
- exportación VTU e INP.

### Pruebas

```text
tests/test_particle_model.py
tests/test_neper_topology.py
tests/test_particle_geometry.py
tests/test_particle_pipeline.py
tests/test_particle_validation.py
```

## 5. Entrada granulométrica

El encabezado debe ser exacto:

```csv
diameter_in,particle_volume_percent
0.0625,10
0.1250,25
0.1875,30
0.2500,20
0.3750,15
```

El archivo de referencia está en:

```text
examples/gradation_case_001.csv
```

También existe una entrada uniforme para pruebas geométricas:

```text
examples/gradation_uniform_smoke.csv
```

Validaciones del CSV:

- encabezado exacto;
- archivo no vacío;
- valores finitos;
- diámetros positivos;
- porcentajes positivos;
- diámetros no duplicados;
- suma de porcentajes igual a 100 dentro de tolerancia explícita;
- al menos una clase;
- `N` mayor o igual al número de clases;
- errores con fila y valor problemático.

## 6. Formulación matemática del plan físico

Sea `D` la dimensión, `N` el número de partículas, `p_k` la fracción solicitada
de la clase `k` y `d_k` su diámetro equivalente.

Medida de una partícula:

```text
2D: m_k = pi/4 * d_k^2
3D: m_k = pi/6 * d_k^3
```

Conteo continuo ideal:

```text
n_k* = N * (p_k / m_k) / sum_j(p_j / m_j)
```

El algoritmo entero:

1. reserva al menos una partícula por clase;
2. reparte por restos mayores hasta sumar exactamente `N`;
3. prueba intercambios de una unidad entre clases;
4. acepta mejoras lexicográficas de:

```text
E1 = max_k |p_realizada_k - p_solicitada_k|
E2 = sum_k (p_realizada_k - p_solicitada_k)^2
E3 = sum_k |n_k - n_k*|
```

Medida total de partículas:

```text
M_p = sum_k n_k * m_k
```

Para una fracción global `phi`:

```text
M_d = M_p / phi
L   = M_d^(1/D)
```

El plan entero es independiente de la semilla. La semilla solo controla la
mezcla reproducible de instancias y las candidatas de Neper.

## 7. Caso de referencia 3D/N=1000

Configuración:

```text
dimension:             3
particle_count:        1000
particle_fraction:     0.50
gradation_tolerance:   0.01
seed:                  20260824
boundary_policy:       contained
ITZ:                   disabled
```

Resultado determinista del plan:

| Diámetro | Conteo | Porcentaje volumétrico realizado |
|---:|---:|---:|
| 0.0625 in | 677 | 9.624680 % |
| 0.1250 in | 217 | 24.680125 % |
| 0.1875 in | 79 | 30.324140 % |
| 0.2500 in | 22 | 20.017060 % |
| 0.3750 in | 5 | 15.353995 % |

Valores derivados:

```text
conteos:                       [677, 217, 79, 22, 5]
error granulométrico máximo:   0.0037531987
medida total de partículas:    0.8991684052 in^3
medida del dominio:            1.7983368103 in^3
lado del cubo:                 1.2160656223 in
```

Estos valores están cubiertos por pruebas unitarias.

Comando de integración:

```bash
python neper_delaunay.py \
  --model particle-matrix \
  --spatial-dimension 3 \
  --particle-count 1000 \
  --particle-fraction 0.50 \
  --gradation-file examples/gradation_case_001.csv \
  --gradation-tolerance 0.01 \
  --seed 20260824 \
  --mesher none \
  --outdir particle_case_001_3d
```

## 8. CLI actual del modo nuevo

Opciones propias:

```text
--model {tessellation,particle-matrix}
--spatial-dimension {2,3}
--particle-count N
--particle-fraction PHI
--gradation-file PATH
--gradation-tolerance VALUE
--container-attempts N
--boundary-policy {contained}
```

Opciones compartidas relevantes:

```text
--seed VALUE
--max-volume-difference VALUE
--mesh-size VALUE
--mesher {none,neper,gmsh,both}
--quality-threshold VALUE
--outdir PATH
```

Reglas implementadas:

- `--particle-count` y `--gradation-file` son obligatorios;
- `--dimensions` se rechaza si se intenta usar en `particle-matrix`;
- las opciones históricas de inclusiones se rechazan en el modo nuevo;
- `--mesher none` y `--mesher gmsh` están soportados;
- `--mesher neper` y `--mesher both` se rechazan;
- `--max-volume-difference` debe ser finito y pertenecer a `(0,1)`;
- en 2D limita el error relativo de área por contenedor;
- en 3D limita el error relativo de volumen por contenedor;
- `--mesh-size` se ignora de forma segura en `none` y no fuerza la búsqueda de
  Gmsh.

## 9. Flujo actual de contenedores

Para cada partícula se usa actualmente el objetivo estricto:

```text
C_i* = P_i / phi
```

Con `phi=0.50`:

```text
C_i* = 2 * P_i
```

El objetivo nominal produciría un factor uniforme:

```text
3D: s = cbrt(0.5) = 0.793700526...
2D: s = sqrt(0.5) = 0.707106781...
```

Neper se ejecuta con:

- dominio `square(L,L)` o `cube(L,L,L)`;
- `size:file(...)` para objetivos por celda;
- inicialización `coo:packing`;
- pesos iniciales `radeq`;
- posiciones y pesos libres;
- IDs cargados desde archivo;
- hasta 10000 iteraciones.

La opción `general:Linf` fue eliminada. Según la documentación oficial de
Neper, `general:<norm>` combina varias propiedades morfológicas; con una única
propiedad `size:file(...)` se omite. Referencia:

```text
https://neper.info/doc/neper_t.html
```

Aceptación actual de una candidata:

- dimensión correcta;
- exactamente `N` celdas;
- IDs exactamente `1..N`;
- topología válida y cerrada;
- dimensión geométrica genuina;
- partículas geométricamente irregulares;
- cruce TESS/`.stcell` válido;
- ninguna celda menor o igual que su partícula;
- todos los factores dentro de `0<s_i<1`;
- error máximo de medida dentro de `--max-volume-difference`;
- suma de medidas consistente con el dominio.

La selección entre candidatas admisibles aplica, en este orden:

1. error relativo máximo;
2. error RMS;
3. maximización del margen homotético mínimo;
4. patologías geométricas;
5. nombre determinista de candidata.

## 10. Correspondencia entre partículas e IDs

Neper puede ordenar internamente los radios usados por `coo:packing`. Para
evitar que una partícula reciba el objetivo de otra clase se escribe:

```text
particle_container_ids.txt
```

Los IDs se cargan en el orden de tamaños que procesa la inicialización. El
parser TESS lee las etiquetas explícitas de `**cell/*id` y las usa como
`particle_id`.

Esta corrección funciona para generación directa. Para implementar warm starts
debe añadirse una distinción explícita entre:

```text
particle_id       etiqueta física y estable
neper_entity_id   posición interna de semilla/celda en el archivo
```

El archivo de objetivos de cada etapa debe escribirse en orden de entidad
Neper, no simplemente en orden de `particle_id`. Los reportes y la geometría
final deben continuar usando `particle_id`.

## 11. Homotecia y geometría final

Para una celda real de medida `C_i` y una partícula objetivo de medida `P_i`:

```text
s_i = (P_i / C_i)^(1/D)
x'  = centroide_i + s_i * (x - centroide_i)
```

Se exige estrictamente:

```text
0 < s_i < 1
```

La geometría final contiene:

```text
dominio = matriz union partículas
matriz  = dominio menos partículas
```

La BRep directa de Gmsh usa:

- un contorno exterior cuadrado o cúbico;
- un contorno cerrado por partícula;
- una única superficie o volumen de matriz con cavidades;
- una superficie o volumen independiente por partícula;
- las mismas curvas o caras para ambos lados de cada interfaz.

No se conservan las fronteras artificiales entre contenedores Laguerre.

## 12. Grupos físicos y metadatos

Grupos de fase:

```text
MATRIX
PARTICLE_CLASS_<class_id>
```

Interfaces y fronteras:

```text
PARTICLE_MATRIX_INTERFACE
X0
X1
Y0
Y1
Z0
Z1
```

`Z0` y `Z1` solo existen en 3D.

Cada partícula conserva:

- `particle_id`;
- `class_id`;
- diámetro objetivo;
- medida objetivo;
- contenedor asignado;
- centroide;
- factor homotético;
- medida y diámetro finales;
- entidad geométrica;
- entidades de interfaz.

## 13. Archivos de salida

Plan:

```text
gradation_input.csv
particle_plan.json
gradation_report.csv
particle_instances.csv
particle_container_targets.txt
particle_container_ids.txt
```

Contenedores:

```text
container_tessellation.tess
container_tessellation.geo
container_tessellation.stcell
container_tessellation.log
container_report.json
constraint_search_report.json
construction/
```

Fases:

```text
particle_matrix.geo
particle_geometry_report.json
physical_groups.json
```

Malla opcional:

```text
mesh_gmsh.msh
mesh_gmsh.vtu
mesh_gmsh.inp
mesh_gmsh.log
mesh_gmsh_report.json
```

Resumen:

```text
summary.json
```

`--mesher none` valida la topología, el cruce con `.stcell`, la homotecia, la
contención, los solapamientos y la BRep emitida sin buscar Gmsh. Solo
`--mesher gmsh` confirma además que el kernel de Gmsh abre y malla la BRep.

## 14. Resultados reales verificados

Puertas actuales:

| Caso | Resultado | Datos principales |
|---|---|---|
| 2D, N=2, sin malla | válido | Neper real, geometría final válida |
| 3D, N=2, sin malla | válido | Neper real, geometría final válida |
| 2D, N=2, Gmsh | válido | matriz e interfaces conformantes |
| 3D, N=2, Gmsh | válido | matriz e interfaces conformantes |
| 2D, N=50, multiclase | válido | 3216 nodos, 6266 triángulos |
| 3D, N=10, multiclase | válido | 7939 nodos, 39777 tetraedros |
| 3D, N=50, uniforme | válido | 10463 nodos, 56410 tetraedros |
| BRep sintética 2D, 2/10/50 huecos | válido | apertura, adyacencia y malla |
| BRep sintética 3D, 2/10/50 huecos | válido | apertura, adyacencia y malla |
| 3D, N=1000, multiclase, sin malla | no admisible | fallo de optimización Neper |

La puerta 3D/N=50 uniforme usa optimización Netgen y un umbral de calidad
explícito `0.01`; la calidad mínima observada fue `0.04248`.

Comandos de prueba:

```bash
.venv/bin/pytest -q

RUN_PARTICLE_INTEGRATION_TESTS=1 \
  .venv/bin/pytest -q tests/test_particle_pipeline.py -m integration

RUN_PARTICLE_SCALING_TESTS=1 \
  .venv/bin/pytest -q tests/test_particle_pipeline.py -m slow

RUN_GMSH_GEOMETRY_TESTS=1 \
  .venv/bin/pytest -q tests/test_particle_geometry.py -k technical_gate
```

Resultados más recientes:

```text
suite cotidiana:        148 passed, 14 skipped
integración pequeña:    4 passed, 4 skipped
escalamiento real:      3 passed, 1 skipped
puertas BRep Gmsh:      6 passed
```

La prueba marcada con `RUN_PARTICLE_1000_TEST=1` es actualmente un centinela:
está escrita con el criterio final deseado y fallará hasta resolver la
optimización de contenedores.

## 15. Fallo reproducido en 3D/N=1000

Se ejecutó el comando de referencia con las cuatro semillas predeterminadas.
Tiempo total aproximado: `130.7 s`.

Las cuatro candidatas alcanzaron `itermax=10000`. Valores finales de la función
objetivo de Neper:

```text
0.200440839
0.201191552
0.281314399
0.304124088
```

El mejor candidato tuvo:

```text
partículas imposibles:                  110
error relativo máximo por contenedor:  3.286864
error RMS por contenedor:               0.689579
margen homotético mínimo:              negativo
```

Otro candidato produjo una celda de volumen cero en `.stcell`. Los demás
presentaron entre 124 y 141 partículas imposibles y hasta ocho celdas
topológicamente inválidas.

El pipeline actuó correctamente:

- rechazó todas las candidatas;
- no generó partículas expandidas;
- no cambió diámetros;
- no cambió porcentajes;
- escribió el diagnóstico por candidata y por celda.

## 16. Diagnóstico cuantitativo del mejor candidato

La causa principal no es una permutación de IDs.

Indicadores:

```text
correlación de Pearson entre log(objetivo) y log(real):  0.6451
RMS por ID:                                               0.6896
RMS después de ordenar ambas distribuciones:              0.6691
```

Ordenar los volúmenes apenas mejora el error. Por tanto, la distribución
geométrica producida por Neper es incorrecta incluso ignorando la asociación
individual.

Desglose por clase:

| Diámetro | N | Sesgo de volumen agregado | Imposibles |
|---:|---:|---:|---:|
| 0.0625 | 677 | +33.06 % | 106 |
| 0.1250 | 217 | -6.12 % | 4 |
| 0.1875 | 79 | -1.83 % | 0 |
| 0.2500 | 22 | -3.87 % | 0 |
| 0.3750 | 5 | -2.24 % | 0 |

La clase más pequeña absorbe volumen que debería pertenecer a las demás. Al
mismo tiempo, algunas de sus semillas colapsan hasta volúmenes casi nulos. La
inicialización directa no logra resolver simultáneamente las 677 celdas
pequeñas y las cinco celdas máximas.

Conclusión:

```text
el problema dominante es disparidad de capacidades y colapso local,
no falta de intentos ni una permutación simple de etiquetas
```

## 17. Mejora prioritaria: continuación de objetivos

No se recomienda simplemente aumentar `--container-attempts`. Cada intento
repite desde cero el salto completo hacia una relación de medidas 216:1.

La estrategia recomendada es una continuación gradual:

```text
C_i(lambda) = (1-lambda) * C_i_bal + lambda * C_i_strict
```

donde:

```text
C_i_strict = P_i / phi
```

y `C_i_bal` es una distribución inicial de contenedores más fácil de optimizar.

Propiedades necesarias:

- `sum_i C_i(lambda) = M_d` para toda etapa;
- `C_i(lambda) > P_i` para toda partícula;
- `lambda=0` usa el problema balanceado;
- `lambda=1` recupera exactamente el requisito actual;
- ninguna etapa intermedia produce geometría física final;
- el resultado solo se acepta bajo el contrato estricto si alcanza
  `lambda=1`.

Secuencia recomendada por etapa:

1. cargar el TESS válido de la etapa anterior;
2. escribir objetivos en orden interno de entidad Neper;
3. optimizar solo pesos `w`;
4. inspeccionar topología, celdas nulas, imposibles y errores;
5. permitir una relajación corta y acotada de `x,y,z,w` si se estanca;
6. volver a corregir solo pesos;
7. aceptar la etapa o reducir el incremento de `lambda`;
8. conservar todos los artefactos para reanudar.

La documentación oficial de Neper permite inicializar posiciones, pesos e IDs
desde un TESS y controlar los grados de libertad mediante `-morphooptiini` y
`-morphooptidof`. Para números altos de semillas conviene usar explícitamente
`subplex`; Praxis está desaconsejado para cantidades grandes por su consumo de
memoria.

## 18. Inicialización con holgura balanceada

El objetivo estricto actual conserva la relación 216:1:

```text
C_i_strict = 2 * P_i
```

Para la etapa inicial se propone un reparto por water-filling:

```text
C_i_bal = max(gamma * P_i, tau)
```

`tau` se determina por bisección para satisfacer:

```text
sum_i C_i_bal = M_d
```

`gamma` impone una holgura mínima para partículas grandes. Si el error máximo
admitido de contenedores es `epsilon`, basta exigir:

```text
(1-epsilon) * gamma > 1
```

Si además se desea limitar el factor homotético real a `s_max`:

```text
gamma >= 1 / ((1-epsilon) * s_max^D)
```

Ejemplo 3D/N=1000 con un factor nominal máximo `0.95`:

```text
gamma = 1 / 0.95^3 = 1.16635078
tau   = 0.00124089623 in^3
```

Objetivos resultantes por clase:

| Diámetro | Objetivo estricto | Objetivo balanceado | Factor nominal balanceado |
|---:|---:|---:|---:|
| 0.0625 | 0.0002556635 | 0.0012408962 | 0.468779 |
| 0.1250 | 0.0020453077 | 0.0012408962 | 0.937557 |
| 0.1875 | 0.0069029135 | 0.0040256093 | 0.950000 |
| 0.2500 | 0.0163624617 | 0.0095421850 | 0.950000 |
| 0.3750 | 0.0552233084 | 0.0322048744 | 0.950000 |

La relación máxima/mínima baja aproximadamente de `216:1` a `26:1`, sin
cambiar partículas, dominio o fracción global.

Esta distribución debe usarse primero como punto de partida de la continuación.
Solo si la continuación no alcanza `lambda=1` podría considerarse como objetivo
permanente. Esa segunda opción cambia el requisito interno
`C_i=P_i/phi` y necesita aprobación explícita, aunque la geometría física final
mantendría diámetros, fracción global y matriz.

## 19. Algoritmo adaptativo propuesto

Estado inicial:

```text
lambda = 0
delta_lambda = 0.10
delta_lambda_min = 0.00625
```

Pseudocódigo:

```text
generar o recuperar una candidata válida para C_bal

mientras lambda < 1:
    trial = min(1, lambda + delta_lambda)
    construir C(trial)
    cargar coordenadas, pesos e IDs de la etapa aceptada
    optimizar pesos

    si hay celdas vacías, topología inválida o partículas imposibles:
        revertir
        delta_lambda /= 2
        continuar

    si el error excede el límite:
        ejecutar relajación acotada de posiciones y pesos
        ejecutar corrección final solo de pesos

    si la etapa cumple:
        aceptar trial
        lambda = trial
        delta_lambda = min(delta_lambda * 1.5, 0.20)
    de lo contrario:
        revertir
        delta_lambda /= 2

    si delta_lambda < delta_lambda_min:
        terminar con diagnóstico de bloqueo
```

Reglas adicionales:

- no avanzar con una sola celda imposible;
- no usar el valor interno de la función objetivo como único criterio;
- evaluar siempre errores físicos desde TESS y `.stcell`;
- si el optimizador se estanca, perturbar solo semillas problemáticas con una
  semilla derivada determinista;
- no borrar etapas aceptadas;
- permitir reanudar desde la última etapa válida;
- registrar tiempo, memoria, iteraciones y motivo de parada por etapa.

## 20. Cambios de código recomendados

Crear un módulo dedicado:

```text
particle_container_solver.py
```

Responsabilidades propuestas:

- objetivos balanceados;
- bisección de `tau`;
- objetivos interpolados por `lambda`;
- estado de continuación;
- escritura de objetivos en orden interno Neper;
- warm starts;
- rollback y reducción adaptativa del paso;
- extracción de métricas de los logs;
- reanudación.

Tipos sugeridos:

```python
@dataclass(frozen=True)
class ContainerTargetPlan:
    strict_targets: tuple[float, ...]
    balanced_targets: tuple[float, ...]
    gamma: float
    tau: float
    maximum_nominal_scale: float


@dataclass(frozen=True)
class ContinuationStage:
    stage_id: int
    lambda_value: float
    delta_lambda: float
    target_file: str
    source_tessellation: Optional[str]
    seed: int
    admissible: bool
    failure_reason: Optional[str]
```

Estos tipos suponen `from typing import Optional`, requerido por el Python 3.9
del entorno verificado.

Extender el modelo topológico para conservar:

```text
logical_cell_id -> neper_entity_id
neper_entity_id -> logical_cell_id
```

No romper la API actual que indexa partículas por `particle_id`.

Opciones de CLI posibles:

```text
--container-strategy {direct,continuation}
--continuation-initial-step 0.10
--continuation-min-step 0.00625
--balanced-maximum-scale 0.95
--container-stage-maxiter 10000
--resume-container-search PATH
```

Conviene mantener `direct` disponible para regresión y casos pequeños. La ruta
de continuación puede pasar a ser la predeterminada solo después de superar
las puertas N=250 y N=1000.

## 21. Reportes nuevos recomendados

Crear:

```text
container_target_plan.json
container_continuation_report.json
construction/stage_000_balanced/
construction/stage_001_lambda_.../
```

El reporte de continuación debe incluir:

- `lambda` solicitado y alcanzado;
- incremento intentado;
- TESS de origen;
- semilla;
- grados de libertad;
- algoritmo Neper;
- iteraciones;
- valor y motivo de parada;
- celdas nulas;
- partículas imposibles;
- error máximo y RMS;
- margen homotético mínimo;
- cruce TESS/`.stcell`;
- métricas agregadas por clase;
- correlación objetivo/real;
- errores de la distribución ordenada;
- tiempo de la etapa;
- decisión: aceptar, reintentar o revertir.

También debe escribirse un `summary.json` parcial cuando la búsqueda falle,
para que un comando fallido siga teniendo un resultado global legible.

## 22. Plan de pruebas para la mejora

### Unitarias

- `sum(C_bal) == M_d` dentro de tolerancia relativa;
- todos los objetivos balanceados son mayores que sus partículas;
- `tau` es determinista;
- la relación de tamaños se reduce;
- `C(lambda=0) == C_bal`;
- `C(lambda=1) == C_strict`;
- toda interpolación suma el dominio;
- toda interpolación conserva contención nominal;
- rollback reduce el paso;
- aceptación aumenta el paso dentro del máximo;
- no se cambia la mezcla de partículas al cambiar intentos;
- orden lógico e interno de Neper se convierten correctamente;
- reportes JSON no contienen `NaN` ni `Infinity`.

### Integración progresiva

1. 3D uniforme, N=50, continuación hasta `lambda=1`.
2. Multiclase, N=100, usando una tolerancia granulométrica compatible con su
   discretización entera.
3. Multiclase, N=250, `gradation_tolerance=0.02`.
4. Multiclase, N=1000, `gradation_tolerance=0.01`, `--mesher none`.
5. Reproducibilidad de la secuencia de etapas.
6. Interrupción y reanudación desde una etapa aceptada.
7. Fallo controlado cuando el paso cae por debajo del mínimo.

El caso N=1000 se considera resuelto solo si:

```text
lambda_final == 1
cell_count == 1000
impossible_particle_count == 0
invalid_cell_count == 0
all(0 < s_i < 1)
maximum_container_relative_error <= 0.05
domain_relative_error <= 1e-8
TESS/stcell cross-check válido
geometría final válida con --mesher none
```

No debe intentarse mallar N=1000 antes de superar esta puerta.

## 23. Contingencias si la continuación estricta falla

Orden recomendado:

1. disminuir adaptativamente `delta_lambda`;
2. aumentar iteraciones solo en la etapa problemática;
3. alternar pesos y posiciones acotadas;
4. perturbar localmente semillas colapsadas;
5. probar más de una candidata solo para la etapa balanceada inicial;
6. conservar el mejor warm start por error máximo y número de imposibles;
7. probar subconjuntos de clases para localizar el salto crítico;
8. considerar objetivos balanceados permanentes con aprobación explícita;
9. como proyecto separado, evaluar un solver externo de capacidades Laguerre.

Un solver externo de pesos sería más complejo, pero matemáticamente natural:
con posiciones fijas, ajustaría pesos de una teselación de potencia para que las
medidas de las celdas coincidan con capacidades prescritas. Debe considerarse
solo si Neper con continuación sigue colapsando semillas.

Una teselación multiescala por clases también es posible, pero es menos
preferible porque puede introducir segregación espacial de tamaños y exige
generalizar el parser a escalas anidadas.

## 24. Acciones que no deben realizarse

- No relajar silenciosamente `--max-volume-difference`.
- No aceptar `s_i>=1`.
- No reasignar partículas a celdas después de ver el resultado sin registrar
  una nueva regla determinista y aprobada.
- No reducir diámetros pequeños.
- No aumentar el dominio, porque cambiaría la fracción global.
- No eliminar clases para hacer converger el caso final.
- No mallar las celdas originales de Neper como si fueran las fases finales.
- No usar `--mesher neper` o `both` en `particle-matrix`.
- No reintroducir fronteras entre contenedores en la matriz.
- No crear un segundo parser TESS.
- No declarar N=1000 como válido basándose solo en que Neper terminó sin error
  de proceso.

## 25. Comandos útiles actuales

Caso rápido 3D uniforme:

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

Caso 2D multiclase verificado:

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

Regresión histórica sin malla:

```bash
python neper_delaunay.py \
  --cells 8 \
  --morphology constrained \
  --mesher none \
  --outdir historical_regression
```

## 26. Fuera del alcance actual

- propiedades constitutivas;
- parámetros mecánicos reales;
- fractura;
- elementos cohesivos;
- ITZ explícito;
- hidratación;
- partículas no convexas añadidas artificialmente;
- contacto partícula-partícula impuesto;
- periodicidad;
- partículas cortadas por la frontera;
- interpretación estadística del modelo 2D como sección de 3D.

## 27. Definición de cierre de la siguiente etapa

La mejora de contenedores queda terminada cuando:

1. existe un solver de continuación aislado y probado;
2. el mapa `particle_id`/`neper_entity_id` es explícito;
3. el caso N=250 pasa como integración intermedia;
4. el caso multiclase 3D/N=1000 alcanza `lambda=1`;
5. no hay celdas nulas ni partículas imposibles;
6. todas las desviaciones de contenedor están dentro de 5 %;
7. la geometría final pasa con `--mesher none`;
8. el comando es reproducible con la semilla aprobada;
9. un fallo deja resumen y etapas reanudables;
10. las 148 pruebas cotidianas y todas las nuevas pruebas pasan;
11. el README se actualiza con tiempos, número de etapas y límites reales.

Si la continuación no alcanza `lambda=1`, no debe ocultarse el resultado. Debe
documentarse el último `lambda` admisible y solicitar una decisión explícita
sobre aceptar o no objetivos de contenedor balanceados permanentes.

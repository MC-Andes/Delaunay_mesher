# Empaquetamiento 3D por celdas Neper encogidas

## Objetivo y alcance

Esta rama implementa una ruta experimental para construir inclusiones 3D en
el dominio rectangular `100 x 200 x 100 mm`, conservando los tamaños y la
gradación muestreados por la campaña. La ruta elimina las partículas alargadas,
exige `L/D <= 1.35`, impide solapes por construcción y exporta una matriz
explícita en los TXT.

El número de caras se mide y se informa, pero **no se garantiza ni se usa como
criterio de aceptación**. Esta es la única restricción geométrica eximida. Los
resultados de los 72 casos no forman parte del repositorio.

## Estrategia de dos etapas

### 1. Encogimiento de celdas Neper

Neper genera una teselación Laguerre con una celda contenedora por inclusión.
Para cada celda convexa:

1. se calcula `L/D` mediante los autovalores de la covarianza de sus vértices;
2. se aplica una transformación afín de determinante uno que reduce `L/D` hasta
   un máximo de `1.35` sin cambiar el volumen de la plantilla;
3. se calcula mediante los semiespacios de la celda la escala uniforme máxima
   que mantiene la plantilla transformada estrictamente dentro de su celda;
4. las inclusiones y las capacidades se ordenan de mayor a menor y se asignan;
5. cada inclusión se escala a su volumen objetivo exacto.

Como cada inclusión permanece dentro de una celda distinta de la teselación,
dos inclusiones no pueden solaparse. Las caras internas de las celdas Neper no
se exportan como particiones de matriz.

Esta etapa rechaza cualquier `.tess` 2D, degenerado, con un dominio diferente,
con un número de celdas incorrecto o cuya capacidad redondeada sea insuficiente.
No confunde una terminación exitosa de Neper con una geometría válida.

### 2. Respaldo cuboctaédrico aleatorio reproducible

Una celda muy alargada puede perder demasiado volumen al redondearse. Si el
primer método no tiene capacidad, la ruta sustituye las celdas inviables por
cuboctaedros. La guillotina 3D se usa exclusivamente para construir un estado
inicial sin solapes; ese estado no se entrega como resultado final.

El cuboctaedro usado es un cubo con sus ocho esquinas truncadas hasta el punto
medio de cada arista:

- 12 vértices;
- 8 caras triangulares y 6 cuadradas, para un total de 14;
- `L/D = 1` por simetría;
- volumen normalizado `20/3`;
- ocupación de `5/6` de su caja contenedora.

La escala
`(volumen_objetivo / (20/3))^(1/3)` reproduce el volumen solicitado sin cambiar
la forma ni la relación de aspecto.

Para impedir el ordenamiento artificial de mayor a menor observado en la
primera campaña rechazada, el respaldo realiza estas etapas:

1. distribuye cada clase y su volumen entre la partición más fina que sea
   empacable: `2x4x2`, `2x2x2`, `1x4x1` o, como último respaldo, `1x2x1`;
2. conserva el árbol canónico de capacidad y solo refleja sus cortes mediante
   la semilla independiente del caso;
3. evalúa 128 realizaciones reflejadas y selecciona la menos segregada;
4. elimina las fronteras temporales con 512 barridos Monte Carlo usando la
   prueba de Minkowski exacta del cuboctaedro;
5. ejecuta cadenas de eventos colectivas, también exactas, para atravesar
   configuraciones densas sin aceptar interpenetraciones;
6. vuelve a validar toda la geometría mediante SAT independiente.

Las cajas reportadas son únicamente las cajas del estado inicial. La geometría
final puede cruzarlas y debe cruzar todos los planos internos de la
estratificación; por ello la ausencia de solape final se demuestra con la
prueba exacta y SAT, no con las cajas iniciales.

El `.tess` fuente se conserva en `audit/source_container.tess`, junto con el
log, objetivos, IDs, estadísticas y geometría de Neper. El informe registra el
motivo exacto por el cual se activó el respaldo.

## Garantías de un caso aceptado

Un caso solo se marca válido cuando pasa todas estas comprobaciones:

- dominio 3D rectangular igual al configurado;
- una inclusión por muestra y volumen individual exacto;
- gradación y fracción realizadas iguales al muestreo determinista;
- ninguna inclusión marcada como alargada;
- `L/D <= 1.35` para todas las partículas;
- partículas convexas, cerradas y contenidas en el dominio;
- ausencia de interpenetraciones mediante validación SAT independiente;
- correlación de Spearman tamaño-posicion por eje `<= 0.15`;
- correlación radial `<= 0.30`, corregida por el efecto inevitable de paredes;
- Cramér V corregido entre cuartil de tamaño y octante `<= 0.22`;
- dispersión de volumen en una grilla `2x4x2`, normalizada por el ruido de
  tamaños, `<= 1.60`;
- cobertura de al menos `75 %` de los voxeles y nube de centros balanceada;
- al menos una inclusión cruzando cada plano temporal de estratificación;
- una sola región de matriz cuyo volumen es el dominio menos las inclusiones;
- matriz explícita y material de matriz en `input_elements.txt`;
- cuatro TXT válidos y lectura de retorno sin pérdida topológica.

La validación informa el mínimo y máximo de caras, pero no falla por este dato.

## Uso

Generar una teselación con Neper y resolver un caso aislado:

```bash
python -m external_postprocess.neper_cell_shrink_cli \
  --config examples/external_campaign_3d_w100.json \
  --case-id CA2_A2_G1_R01 \
  --generate-neper \
  --neper /ruta/absoluta/a/neper \
  --neper-maxiter 5000 \
  --neper-timeout 600 \
  --outdir /ruta/fuera/del/repositorio/CA2_A2_G1_R01
```

Procesar una copia de una teselación existente:

```bash
python -m external_postprocess.neper_cell_shrink_cli \
  --config examples/external_campaign_3d_w100.json \
  --case-id CA2_A2_G1_R01 \
  --tess /ruta/al/contenedor.tess \
  --outdir /ruta/fuera/del/repositorio/CA2_A2_G1_R01
```

Para investigar exclusivamente el encogimiento de las celdas y prohibir el
respaldo, se puede añadir `--no-cuboctahedral-fallback`.

### Campaña completa y reanudable

Cuando el servidor no tiene Neper, se puede generar una plantilla `.tess` de
una celda en otra máquina, copiarla al servidor y ejecutar los 72 casos con el
respaldo auditado:

```bash
python -m external_postprocess.neper_cell_shrink_campaign \
  --config examples/external_campaign_3d_w100.json \
  --tess /ruta/a/source_template.tess \
  --outdir /ruta/fuera/del/repositorio/external_campaign_3d_w100 \
  --workers 8
```

El orquestador realiza primero el preflight de todas las distribuciones,
incluidos los gates contra segregación espacial, escribe
cada caso en un directorio temporal y solo lo mueve a `cases/` después de una
validación completa. `campaign_summary.csv` se actualiza tras cada caso. Una
ejecución interrumpida se continúa con el mismo comando y `--resume`.

La alternativa `--neper /ruta/absoluta/a/neper` genera una teselación distinta
para cada caso. `--tess` y `--neper` son mutuamente excluyentes.

La salida incluye:

- `Input_nodos.txt`;
- `Input_aristas.txt`;
- `Input_caras.txt`;
- `input_elements.txt`;
- `summary.json`;
- informes de geometría, topología, archivos y roundtrip bajo `audit/`;
- copia del `.tess` y artefactos reproducibles de Neper bajo `audit/`.

## Preparación del servidor `100.94.81.38`

La campaña solo debe ejecutarse en `100.94.81.38`; no debe utilizarse Negishi.
El servidor necesita Python con las dependencias del proyecto y un ejecutable
Neper 5 accesible mediante una ruta absoluta. Antes de lanzar casos:

```bash
ssh useche@100.94.81.38 'command -v neper && neper --version'
```

Si Neper no existe, hay que instalarlo o copiar un binario compatible antes de
usar `--generate-neper`. La implementación no descarga dependencias ni inicia
la campaña automáticamente.

## Validación realizada

El caso antes fallido `CA2_A2_G1_R01` se ejecutó de extremo a extremo en un
directorio temporal. El encogimiento directo fue rechazado porque la inclusión
10 requería `23399.179044453678 mm3` y la mejor capacidad restante era
`16262.291186644325 mm3`. El respaldo produjo:

- 480 inclusiones;
- `L/D` máximo `1.0000000000000036`;
- geometría, topología, TXT y roundtrip válidos;
- matriz explícita;
- `.tess` fuente preservado.

La campaña original obtenida con la colocación guillotina ordenada está
rechazada: sus 72 casos no representan una dispersión aleatoria y no se deben
usar.

La implementación corregida se evaluó en memoria sobre los 72 conjuntos sin
exportar sus mallas. Los 72 pasaron el preflight y cruzaron todos los planos
temporales. Los máximos observados fueron: Spearman por eje `0.13521`,
Spearman radial `0.19596`, Cramér V corregido `0.19681`, dispersión de volumen
normalizada `1.33291` y desviación del centro medio `0.02876`; la cobertura
mínima de la grilla fue `1.0`. La selección adaptativa usó 32 veces `2x4x2`,
26 veces `2x2x2` y 14 veces `1x4x1`.

## Archivos de implementación

- `external_postprocess/neper_container_generation.py`: objetivos balanceados
  y ejecución aislada de Neper.
- `external_postprocess/neper_cell_shrink.py`: redondeo, capacidad, asignación y
  contención en celdas Neper.
- `external_postprocess/cuboctahedral_packing.py`: respaldo equiaxial sin
  solapes, estratificación adaptativa y difusión exacta.
- `external_postprocess/spatial_validation.py`: gates independientes contra
  segregación por tamaño y falta de homogeneidad espacial.
- `external_postprocess/neper_cell_shrink_cli.py`: muestreo, validación,
  exportación, matriz y auditoría.
- `external_postprocess/neper_cell_shrink_campaign.py`: preflight, paralelismo,
  resumen incremental y reanudación de la campaña.
- `tests/test_neper_container_generation.py`;
- `tests/test_neper_cell_shrink.py`;
- `tests/test_neper_cell_shrink_campaign.py`;
- `tests/test_cuboctahedral_packing.py`.

## Política de versionado

Los resultados deben escribirse fuera del repositorio o en rutas ignoradas
como `output/`, `neper_output/` o `*_output/`. Solo se versionan código,
pruebas y documentación; nunca los 72 directorios de casos ni sus mallas.

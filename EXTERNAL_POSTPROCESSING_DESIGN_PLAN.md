# Plan de diseño e implementación del generador externo de mallas partícula-matriz

## 1. Estado y propósito del documento

Este documento define una herramienta externa para generar geometrías 2D/3D de
mortero con agregados, construir su topología poligonal o poliédrica y exportar
los archivos de texto requeridos por un trabajo ajeno al flujo normal del
framework.

La herramienta será independiente de `neper_delaunay.py`:

- no agregará opciones al comando normal;
- no se ejecutará automáticamente durante el pipeline partícula-matriz;
- tendrá su propia configuración, CLI, reportes, pruebas y directorios de salida;
- podrá reutilizar funciones geométricas estables del repositorio sin cambiar
  el comportamiento de los casos existentes;
- podrá generar un caso nuevo o exportar un resultado geométrico compatible ya
  existente.

Este es un plan de implementación. Antes de cerrar el contrato de archivos se
deben resolver las decisiones enumeradas en la sección 18.

### 1.1 Enmienda geométrica aprobada el 28 de agosto de 2026

Esta enmienda reemplaza los requisitos posteriores del documento que pedían
partículas alargadas para la campaña activa:

- no se generan partículas alargadas; `A1`, `A2` y `A3` se conservan solamente
  en los identificadores históricos de los 72 casos y sus fracciones efectivas
  son cero;
- toda partícula generada debe cumplir `1.0 <= L/D <= 1.35`;
- `face_count_range: [5, 10]` controla 5-10 lados en cada polígono 2D y
  5-10 caras geométricas reales en cada poliedro 3D; no se confunden caras con
  puntos de la envolvente;
- la perturbación radial máxima configurada es `0.08`, para obtener granos
  convexos más redondeados;
- `input_elements.txt` debe describir explícitamente al menos un elemento de
  matriz mediante su ID, propiedades materiales y conectividad. En el perfil
  `single_matrix`, el elemento 1 contiene el contorno exterior y los huecos de
  todas las partículas.

Las tablas A1-A3 y sus porcentajes originales se mantienen más adelante solo
como trazabilidad de la fuente manuscrita, no como requisito de generación.

## 2. Fuente geométrica y trazabilidad

La geometría y campaña experimental se transcribieron de:

```text
Geomtria a diseñar/Bloc de notas sin título (9).pdf
```

Control de integridad de la fuente:

```text
SHA-256: 7bb4b07e1967c301b66397af41f59168a2ed1ecfd35b3045821091f7de29d95a
Tamaño: 489680 bytes
Fecha registrada: 2026-08-26 22:12:35 -0500
```

El PDF tiene una página manuscrita. La transcripción se verificó visualmente a
partir de un render de la página completa. Las inferencias realizadas para
resolver errores o ambigüedades manuscritas se identifican de forma explícita;
no se presentan como datos confirmados.

## 3. Geometría de control

### 3.1 Modelo 2D

El área de control es un rectángulo de:

```text
ancho  = 100 mm
alto   = 200 mm
área   = 20 000 mm²
origen = (0, 0)
```

Convención geométrica propuesta:

- eje `x`: dirección horizontal de 100 mm;
- eje `y`: dirección vertical de 200 mm;
- contorno exterior: `(0,0)`, `(100,0)`, `(100,200)`, `(0,200)`;
- espesor unitario únicamente cuando sea necesario interpretar el modelo 2D en
  términos de volumen; el cálculo geométrico 2D se hará siempre con áreas.

### 3.2 Modelo 3D

La fuente no especifica la tercera dimensión. El modelo 3D conservará la
sección de 100 x 200 mm y recibirá el espesor `W` como entrada obligatoria:

```text
Lx = 100 mm
Ly = 200 mm
Lz = W mm, pendiente de definición
```

No se asumirá silenciosamente `W=100 mm`, espesor unitario ni una extrusión
plana. La generación 3D quedará bloqueada si `W` no aparece en la configuración.

## 4. Materiales y sistema de unidades

La fuente define:

| Fase | E | nu |
|---|---:|---:|
| Mortero/matriz | 35 GPa | 0.16 |
| Agregado | 162 GPa | 0.17 |

El sistema recomendado para los archivos externos es `N-mm-MPa`:

| Fase | E exportado en MPa | nu |
|---|---:|---:|
| Mortero/matriz | 35000 | 0.16 |
| Agregado | 162000 | 0.17 |

La configuración guardará las unidades originales y las unidades de salida.
El manifiesto registrará la conversión. Nunca se escribirá un valor de `E` sin
indicar su unidad en el reporte auditable, aunque el archivo solicitado contenga
solo el número.

## 5. Factores de la campaña

### 5.1 Contenido total de agregado grueso

| Código | Fracción del área/volumen de control |
|---|---:|
| CA1 | 30 % |
| CA2 | 40 % |
| CA3 | 50 % |
| CA4 | 60 % |

En 2D el porcentaje se aplica al área. En 3D se aplica al volumen.

### 5.2 Partículas alargadas

Una partícula se considera alargada cuando:

```text
L/D > 3.0
```

| Código | Porcentaje de partículas alargadas |
|---|---:|
| A1 | 10 % |
| A2 | 20 % |
| A3 | 30 % |

La fuente no aclara si este porcentaje se mide por cantidad, área/volumen o
masa. La implementación propuesta lo tratará por cantidad de partículas, con
selección estratificada por intervalo granulométrico, hasta recibir una
definición diferente.

Para evitar una distribución no acotada, la configuración deberá definir el
intervalo de relación de aspecto. El valor provisional recomendado es:

```text
3.05 <= L/D <= 4.00
```

El límite superior no se considera confirmado por la fuente.

### 5.3 Granulometrías

Los tamaños se interpretarán como diámetros equivalentes en milímetros.

| Granulometría | Rango de tamaño (mm) | Porcentaje dentro del agregado |
|---|---:|---:|
| G1 | 50-63 | 5 % |
| G1 | 25-50 | 40 % |
| G1 | 12.5-25 | 35 % |
| G1 | 4.75-12.5 | 20 % |
| G2 | 37.5-50 | 5 % |
| G2 | 19-37.5 | 40 % |
| G2 | 9.5-19 | 35 % |
| G2 | 4.75-9.5 | 20 % |
| G3 | 25-37.5 | 5 % |
| G3 | 19-25 | 35 % |
| G3 | 12.5-19 | 35 % |
| G3 | 9.5-12.5 | 18 % |
| G3 | 4.75-9.5 | 7 % |
| G4 | 19-25 | 5 % |
| G4 | 12.5-19 | 55 % |
| G4 | 9.5-12.5 | 23 % |
| G4 | 4.75-9.5 | 17 % |

Cada granulometría suma exactamente 100 %.

### 5.4 Factibilidad discreta en el área de control 2D

Si los porcentajes granulométricos se interpretan como fracciones de área del
agregado y los rangos como diámetros equivalentes, varios casos no admiten ni
una sola partícula en el intervalo superior. Para el rango de 5 %, la medida
disponible es:

```text
CA1: 20 000 x 0.30 x 0.05 = 300 mm²
CA2: 20 000 x 0.40 x 0.05 = 400 mm²
CA3: 20 000 x 0.50 x 0.05 = 500 mm²
CA4: 20 000 x 0.60 x 0.05 = 600 mm²
```

Comparación con una sola partícula del diámetro mínimo del intervalo superior:

| Grupo | Diámetro mínimo superior | Área mínima de una partícula | Factibilidad exacta |
|---|---:|---:|---|
| G1 | 50 mm | 1963.50 mm² | imposible en CA1-CA4 |
| G2 | 37.5 mm | 1104.47 mm² | imposible en CA1-CA4 |
| G3 | 25 mm | 490.87 mm² | imposible en CA1-CA2; factible en CA3-CA4 |
| G4 | 19 mm | 283.53 mm² | factible en CA1-CA4 |

Por ejemplo, `CA1-G1` asigna 300 mm² al rango 50-63 mm, pero una sola
partícula circular equivalente de 50 mm ocupa 1963.50 mm². Esta incompatibilidad
no puede resolverse cambiando la semilla o mejorando el empaquetamiento.

La herramienta tendrá una puerta de factibilidad antes de generar geometría.
Se contemplan tres políticas, siempre explícitas:

1. `strict_measure`: exige los porcentajes por área/volumen y falla si el
   problema discreto es imposible;
2. `best_discrete`: busca los conteos y tamaños que minimicen el error, informa
   la fracción obtenida y exige una tolerancia suministrada por el usuario;
3. `stereological_section`: genera la granulometría en 3D y obtiene el 2D como
   sección, aceptando que la distribución observada en el plano no será igual a
   la distribución volumétrica original.

No se cambiará de política automáticamente. Para producir los 72 casos 2D con
el rectángulo 100 x 200 mm se debe confirmar `best_discrete`, adoptar el enfoque
estereológico o redefinir la interpretación de los porcentajes/tamaños.

## 6. Matriz de casos

La nota solicita generar y analizar tres realizaciones de cada configuración y
declara:

```text
6 x 4 x 3 = 72 casos
```

La interpretación consistente es:

- seis combinaciones de contenido de agregado y porcentaje alargado;
- cuatro granulometrías;
- tres realizaciones aleatorias.

Las seis combinaciones CA/A son:

| Escenario | Contenido | Alargadas |
|---|---|---|
| S1 | CA1, 30 % | A2, 20 % |
| S2 | CA2, 40 % | A2, 20 % |
| S3 | CA3, 50 % | A2, 20 % |
| S4 | CA4, 60 % | A2, 20 % |
| S5 | CA4, 60 % | A1, 10 % |
| S6 | CA4, 60 % | A3, 30 % |

Cada escenario se combina con `G1`, `G2`, `G3` y `G4`. Cada combinación se
genera con réplicas `R01`, `R02` y `R03`.

El total es de 72 casos por dimensión seleccionada. Si la campaña se ejecuta
completa e independientemente en 2D y 3D, el total será de 144 geometrías. La
fuente no aclara si los 72 casos se refieren solo al modelo 2D o al conjunto de
ambas dimensiones.

Ejemplos de identificadores:

```text
CA1_A2_G1_R01
CA3_A2_G4_R03
CA4_A1_G2_R02
CA4_A3_G4_R03
```

En el manuscrito, el cuarto renglón de las columnas `CA2-A2` y `CA3-A2` parece
repetir `G3`. Se normaliza provisionalmente a `G4` porque de otro modo no se
obtienen los cuatro grupos ni los 72 casos declarados. Esta inferencia debe ser
confirmada.

## 7. Arquitectura independiente

Se creará el siguiente paquete sin conectarlo al entrypoint normal:

```text
external_postprocess/
├── __init__.py
├── cli.py
├── config.py
├── campaign.py
├── size_sampling.py
├── shape_generation.py
├── placement.py
├── topology.py
├── boundary_conditions.py
├── export_2d.py
├── export_3d.py
├── roundtrip.py
└── validation.py
```

Responsabilidades:

- `config.py`: esquema, unidades, materiales, condiciones de borde y validación;
- `campaign.py`: expansión determinista de los 72 casos y derivación de semillas;
- `size_sampling.py`: cantidades y tamaños aleatorios dentro de cada rango;
- `shape_generation.py`: polígonos/poliedros regulares y alargados;
- `placement.py`: colocación descendente, contención y no solapamiento;
- `topology.py`: registro único de nodos, aristas, caras y elementos;
- `boundary_conditions.py`: aplicación y auditoría de condiciones nodales;
- `export_2d.py` y `export_3d.py`: escritura exacta de los archivos solicitados;
- `roundtrip.py`: lectura de los archivos escritos y reconstrucción topológica;
- `validation.py`: puertas geométricas, físicas y de formato.

El comando será explícito:

```bash
python -m external_postprocess.cli generate-campaign \
  --config examples/external_campaign.json \
  --outdir external_campaign_output
```

También se admitirá la exportación de una geometría existente compatible:

```bash
python -m external_postprocess.cli export-existing \
  --result-dir RESULT_DIR \
  --config materials_and_bc.json \
  --outdir external_export
```

## 8. Configuración propuesta

Ejemplo abreviado 2D:

```json
{
  "dimension": 2,
  "master_seed": 20260824,
  "units": {"length": "mm", "force": "N", "stress": "MPa"},
  "box": {"Lx": 100.0, "Ly": 200.0},
  "materials": {
    "matrix": {"E": 35000.0, "nu": 0.16},
    "aggregate": {"E": 162000.0, "nu": 0.17}
  },
  "coarse_aggregate": {
    "CA1": 0.30,
    "CA2": 0.40,
    "CA3": 0.50,
    "CA4": 0.60
  },
  "elongated_particles": {
    "definition": "L_over_D",
    "threshold": 3.0,
    "aspect_ratio_range": [3.05, 4.0],
    "basis": "particle_count",
    "A1": 0.10,
    "A2": 0.20,
    "A3": 0.30
  },
  "replicates": 3,
  "boundary_conditions": {
    "default": {
      "x": {"value": 0.0, "type": 2},
      "y": {"value": 0.0, "type": 2}
    },
    "regions": []
  }
}
```

El bloque de granulometrías y la matriz de escenarios se escribirá completo en
el archivo real; no se duplicará aquí para evitar dos fuentes manuales
discordantes. El validador verificará los totales contra las tablas de las
secciones 5 y 6.

Para 3D se añadirá `Lz` y la componente `z` de condiciones de borde. `Lz` será
obligatoria.

## 9. Generación aleatoria exacta de tamaños

Para un caso, la medida objetivo total de agregados será:

```text
M_agregado = fracción_CA x medida_dominio
```

Para cada intervalo granulométrico `k`:

```text
M_k = M_agregado x porcentaje_k
```

La medida de una partícula de diámetro equivalente `d` será:

```text
2D: m(d) = pi d² / 4
3D: m(d) = pi d³ / 6
```

El muestreador realizará los siguientes pasos:

1. Calcular el intervalo factible de cantidades enteras:

   ```text
   ceil(M_k / m(d_max)) <= N_k <= floor(M_k / m(d_min))
   ```

2. Aplicar la política granulométrica seleccionada si el intervalo es vacío:
   fallo controlado en `strict_measure`, optimización global en `best_discrete`
   o derivación desde el volumen en `stereological_section`.
3. Escoger una cantidad cercana al valor esperado de una distribución uniforme
   en diámetro.
4. Generar medidas aleatorias dentro de los límites.
5. Distribuir el residuo sobre todas las partículas mediante un muestreo
   acotado; no ajustar únicamente la última partícula.
6. Convertir las medidas a diámetros equivalentes.
7. Verificar que todos los diámetros estén en su rango y que la suma reproduzca
   `M_k` dentro de tolerancia.

La semilla de cada caso se derivará de forma estable a partir de:

```text
master_seed + CA + A + G + replicate
```

Se usará un hash estable, no `hash()` de Python. La misma configuración debe
producir archivos idénticos byte a byte.

Se escribirá `audit/sampled_inclusions.csv` con:

```text
particle_id,class_id,size_bin,diameter_mm,target_measure,
elongated,target_aspect_ratio,placement_order
```

## 10. Generación de forma y partículas alargadas

Cada agregado será un polígono convexo en 2D o un poliedro convexo en 3D.

### 10.1 Partículas no alargadas

1. Generar direcciones angulares o esféricas irregulares con semilla.
2. Perturbar radialmente una plantilla sin perder convexidad.
3. Construir la envolvente convexa.
4. Reescalar al área/volumen equivalente exacto.
5. Regularizar microaristas y microcaras.
6. Exigir `L/D <= 3.0`.

### 10.2 Partículas alargadas

1. Generar una plantilla convexa.
2. Seleccionar aleatoriamente una relación de aspecto dentro del intervalo
   configurado y estrictamente mayor que 3.
3. Aplicar una transformación afín con determinante uno para conservar el
   área/volumen antes del reescalado final.
4. Aplicar una orientación aleatoria.
5. Reescalar a la medida objetivo exacta.
6. Medir `L/D` sobre ejes principales o caja orientada mínima.
7. Rechazar y regenerar si no cumple la relación objetivo o los tamaños mínimos
   de rasgo.

La selección de partículas alargadas será estratificada por rango de tamaño
para que el porcentaje no se concentre accidentalmente en un único intervalo.

## 11. Colocación de agregados

La colocación respetará explícitamente el orden solicitado:

1. ordenar todos los agregados de mayor a menor diámetro equivalente;
2. para cada agregado, muestrear posición y orientación aleatorias;
3. verificar contención completa en el rectángulo/paralelepípedo;
4. detectar solapamiento exacto mediante SAT;
5. aceptar o volver a intentar;
6. usar reinicios deterministas si se agota el máximo de intentos;
7. aplicar relajación colectiva de posiciones y orientaciones para contenidos
   altos, especialmente CA4;
8. fallar con diagnóstico si no existe una colocación encontrada, sin reducir
   porcentajes ni tamaños de forma silenciosa.

La búsqueda tendrá dos niveles:

- colocación secuencial aleatoria de mayor a menor;
- optimización posterior por traslación/rotación con penalización de
  solapamiento y salida del dominio.

Los casos CA4 con partículas grandes y alargadas serán las puertas de estrés.
El algoritmo conservará todos los intentos y la razón de rechazo en un reporte
resumido, sin almacenar cantidades inmanejables de geometrías fallidas.

## 12. Construcción de la matriz

La matriz es el complemento geométrico de los agregados:

```text
MATRIX = dominio exterior - unión de agregados
```

Las interfaces no se duplicarán:

- un nodo geométrico tendrá un único ID global;
- una arista de interfaz tendrá un único ID global;
- una cara 3D de interfaz tendrá un único ID global;
- agregado y matriz referenciarán la misma entidad con orientación opuesta
  cuando el formato lo permita.

### 12.1 Perfil `single_matrix`

Mantiene una única matriz multiconexa:

- 3D: una envolvente exterior y una envolvente interior por agregado;
- 2D: un contorno exterior y un contorno interior por agregado.

Es el perfil que mejor representa la intención de tratar todos los vacíos como
una sola matriz. Requiere que el programa externo admita elementos con
cavidades.

### 12.2 Perfil `conforming_partition`

Divide la matriz en polígonos/poliedros simples, todos con `E` y `nu` del
mortero. Se utilizará únicamente si el lector externo no admite cavidades.

La selección debe quedar fijada en la configuración y en el manifiesto. No se
cambiará automáticamente de un perfil al otro.

## 13. Numeración topológica

### 13.1 Nodos y grados de libertad

El número de línea de `Input_nodos.txt` será el `node_id` usado por aristas y
elementos. Los primeros campos serán IDs globales de grados de libertad:

```text
2D: dof_x = 2 node_id - 1
    dof_y = 2 node_id

3D: dof_x = 3 node_id - 2
    dof_y = 3 node_id - 1
    dof_z = 3 node_id
```

Los nodos se deduplicarán con tolerancia relativa a la diagonal del dominio.

### 13.2 Aristas

Una arista global se identificará canónicamente mediante:

```text
(min(node_1,node_2), max(node_1,node_2))
```

La orientación local se conservará internamente como `+edge_id` o `-edge_id`.

### 13.3 Caras

Cada cara 3D conservará:

- ciclo de nodos;
- ciclo ordenado y orientado de aristas;
- normal;
- área;
- elemento agregado propietario, si es una interfaz;
- elemento matriz adyacente;
- indicador de frontera exterior o interfaz.

## 14. Archivos de salida 3D

Todos los archivos serán UTF-8, sin encabezado, separados por comas, con IDs
enteros y números reales escritos con precisión suficiente para round-trip.

### 14.1 `Input_nodos.txt`

```text
dof_x,dof_y,dof_z,x,y,z,value_x,type_x,value_y,type_y,value_z,type_z
```

Tipos:

- `1`: condición esencial;
- `2`: condición natural.

### 14.2 `input_elements.txt`

```text
element_id,E,nu,face_1,face_2,...,face_n
```

La matriz usará `E=35000 MPa`, `nu=0.16`; los agregados usarán
`E=162000 MPa`, `nu=0.17`.

### 14.3 `Input_caras.txt`

```text
face_id,edge_1,edge_2,...,edge_n
```

Las aristas se ordenarán de modo que cada una comparta un nodo con la siguiente
y la última cierre el ciclo con la primera.

### 14.4 `Input_aristas.txt`

```text
edge_id,node_1,node_2
```

## 15. Archivos de salida 2D

### 15.1 `Input_nodos.txt`

```text
dof_x,dof_y,x,y,value_x,type_x,value_y,type_y
```

### 15.2 `input_elements.txt`

Para un elemento simple:

```text
element_id,E,nu,node_1,node_2,...,node_n
```

La conectividad se escribirá en sentido antihorario, validado mediante área
firmada positiva.

Una única lista de nodos no puede representar un contorno exterior con varios
agujeros. Si se confirma `single_matrix`, el lector deberá aceptar una
convención multibucle. Propuesta provisional:

```text
matrix_id,E,nu,outer_nodes...,0,hole_1_nodes...,0,hole_2_nodes...
```

Los contornos exteriores irán antihorarios y los agujeros horarios. Si el
programa externo no admite esta convención se deberá usar
`conforming_partition`.

## 16. Condiciones de borde

Las regiones geométricas serán:

```text
2D: X0, X1, Y0, Y1
3D: X0, X1, Y0, Y1, Z0, Z1
```

La fuente geométrica no especifica apoyos, desplazamientos ni cargas. Hasta que
se suministren, la configuración usará como valor explícito provisional:

```text
valor = 0
tipo  = 2, natural
```

Reglas:

- no habrá condiciones esenciales implícitas;
- dos reglas diferentes sobre el mismo grado de libertad producirán error;
- las esquinas podrán combinar condiciones de distintas fronteras por
  componente;
- debe definirse si una condición natural representa carga nodal o tracción;
- si representa tracción, se distribuirá de forma consistente usando longitud
  tributaria en 2D y área tributaria en 3D.

## 17. Estructura de salida y auditoría

```text
external_campaign_output/
├── campaign_manifest.json
├── campaign_summary.csv
└── cases/
    └── CA1_A2_G1_R01/
        ├── Input_nodos.txt
        ├── input_elements.txt
        ├── Input_caras.txt          # solo 3D
        ├── Input_aristas.txt        # solo 3D
        ├── preview.vtm
        ├── preview.png
        └── audit/
            ├── resolved_config.json
            ├── sampled_inclusions.csv
            ├── placement_report.json
            ├── topology_report.json
            ├── validation_report.json
            └── roundtrip_report.json
```

Los archivos dentro de `audit/` no forman parte del contrato del programa
externo. Sirven para trazabilidad y depuración.

## 18. Decisiones que deben confirmarse

| ID | Decisión pendiente | Propuesta provisional | Consecuencia |
|---|---|---|---|
| D1 | Espesor `W` del modelo 3D | Entrada obligatoria | Sin `W` no se genera 3D |
| D2 | Política de partículas alargadas | Deshabilitadas | A1-A3 quedan solo como etiquetas históricas |
| D3 | Límite superior de `L/D` | 1.35 | Impone granos redondeados sin longitud dominante |
| D4 | Tamaños como diámetro equivalente o abertura de tamiz | Diámetro equivalente | Define área/volumen objetivo |
| D5 | Matriz como un elemento multiconexo o partición | `single_matrix` si el lector admite cavidades | Define conectividad de matriz |
| D6 | Convención 2D para agujeros | Separador de nodo `0` | Requiere soporte del lector |
| D7 | IDs firmados para orientación 3D | Conservar internamente; exportar según lector | Afecta caras compartidas |
| D8 | Condiciones naturales como fuerza nodal o tracción | Pendiente | Cambia valores nodales |
| D9 | Apoyos y cargas reales | Pendiente | Actualmente solo natural cero |
| D10 | Cuartos renglones CA2-A2 y CA3-A2 | Interpretarlos como G4 | Necesario para 72 casos |
| D11 | 72 casos totales o 72 por dimensión | 72 por dimensión seleccionada | Ejecutar ambas produciría 144 geometrías |
| D12 | Granulometrías discretamente imposibles en 100 x 200 mm | Seleccionar una política explícita | `strict_measure` impide gran parte de la campaña 2D |

Estas decisiones se reflejarán en `resolved_config.json`. Ninguna se resolverá
silenciosamente durante una ejecución.

## 19. Validaciones obligatorias

### 19.1 Entrada y campaña

- dimensiones finitas y positivas;
- porcentajes CA, A y G válidos;
- suma de cada granulometría igual a 100 %;
- exactamente 24 configuraciones y 72 casos;
- semillas únicas y reproducibles;
- materiales físicamente admisibles.

### 19.2 Geometría

- tamaño de cada agregado dentro de su intervalo;
- fracción total de agregado dentro de tolerancia;
- distribución granulométrica por área/volumen dentro de tolerancia;
- porcentaje de partículas alargadas dentro de la tolerancia discreta;
- `L/D > 3` para cada partícula marcada como alargada;
- `L/D <= 3` para las demás;
- colocación registrada de mayor a menor;
- contención completa;
- cero solapamientos;
- aristas y caras por encima del umbral mínimo;
- área/volumen positivo de matriz.

### 19.3 Topología 2D

- IDs únicos y consecutivos;
- polígonos simples;
- conectividad antihoraria;
- cero aristas degeneradas;
- interfaces coincidentes;
- reconstrucción exacta del área del dominio.

### 19.4 Topología 3D

- cada cara es plana, simple y no degenerada;
- aristas de cada cara forman un ciclo cerrado;
- cada agregado es una superficie cerrada y orientable;
- cada arista de un agregado cerrado incide en exactamente dos caras;
- volumen firmado positivo después de orientar;
- interfaces referenciadas por matriz y agregado;
- reconstrucción exacta del volumen del dominio.

### 19.5 Archivos

- cantidad exacta de columnas fijas antes de conectividad variable;
- ausencia de `NaN`, `Inf`, campos vacíos o IDs inexistentes;
- materiales correctos por fase;
- condiciones nodales completas y sin conflicto;
- lectura de retorno de los archivos;
- equivalencia topológica y geométrica entre modelo interno y round-trip;
- archivos idénticos para una misma semilla y configuración.

## 20. Pruebas

### 20.1 Unitarias

- esquema de configuración;
- conversión GPa a MPa;
- expansión de la matriz de 72 casos;
- derivación estable de semillas;
- intervalo factible de cantidades;
- muestreo acotado por rango;
- selección estratificada de partículas alargadas;
- medición de `L/D`;
- orden descendente de colocación;
- SAT 2D/3D;
- registro y deduplicación de nodos/aristas/caras;
- orientación CCW;
- ciclos de aristas;
- aplicación de condiciones de borde;
- escritores y lectores de retorno.

### 20.2 Integración

- caso pequeño 2D con una granulometría;
- caso pequeño 3D con `W` explícito;
- CA1-A2-G1 con tres réplicas;
- CA4-A3-G1 como estrés de empaquetamiento;
- G3 con cinco intervalos;
- matriz multiconexa;
- matriz particionada;
- campaña completa de 72 casos sin análisis mecánico;
- exportación y apertura de `preview.vtm` en ParaView.

### 20.3 Regresión

La suite normal del repositorio deberá conservar sus resultados. Ningún test
existente dependerá del paquete externo ni ejecutará la campaña de 72 casos.

## 21. Fases de implementación

### Fase 0. Cierre del contrato

- obtener ejemplo real de cada archivo consumido por el programa externo;
- confirmar D1-D12;
- revisar la geometría/malla del adjunto adicional, si existe;
- congelar unidades, orientación y representación de cavidades.

### Fase 1. Configuración y campaña

- implementar esquema;
- codificar tablas CA, A y G;
- generar los 72 identificadores;
- crear manifiesto y semillas;
- añadir pruebas unitarias.

### Fase 2. Tamaños y formas

- implementar muestreo exacto por intervalos;
- generar polígonos/poliedros convexos;
- imponer relación de aspecto;
- regularizar rasgos mínimos;
- validar medidas exactas o el error autorizado por la política granulométrica.

### Fase 3. Empaquetamiento

- colocación mayor-a-menor;
- orientación aleatoria;
- contención y SAT;
- relajación para CA3/CA4;
- diagnósticos reproducibles de fallo.

### Fase 4. Topología y matriz

- registro global de entidades;
- interfaces compartidas;
- perfil `single_matrix`;
- perfil `conforming_partition` si se confirma necesario;
- validadores topológicos.

### Fase 5. Exportadores

- archivos 2D;
- archivos 3D;
- condiciones de borde;
- lector round-trip;
- manifiestos y reportes.

### Fase 6. Visualización y aceptación

- PNG por caso;
- VTM/VTU para ParaView;
- casos pequeños de referencia;
- campaña completa;
- revisión de resultados y tiempos;
- documentación de uso.

## 22. Criterios de aceptación

La herramienta estará terminada cuando:

1. genere exactamente las 72 realizaciones por dimensión seleccionada;
2. todos los tamaños estén dentro de los rangos G1-G4;
3. cada caso cumpla su fracción CA;
4. ningún caso contenga partículas alargadas y toda partícula cumpla `L/D <= 1.35`;
5. los agregados se hayan intentado colocar en orden descendente;
6. no existan solapamientos ni salidas del dominio;
7. cada partícula tenga entre 5 y 10 caras/lados y no existan microaristas o microcaras bajo el umbral;
8. materiales y unidades sean correctos;
9. los archivos cumplan exactamente el formato acordado;
10. el round-trip reproduzca nodos, elementos, aristas, caras y medidas;
11. ParaView abra cada vista sin errores;
12. la suite externa y la regresión normal pasen;
13. una misma semilla produzca salidas idénticas;
14. todas las decisiones D1-D12 queden resueltas y registradas.

## 23. Matriz de trazabilidad resumida

| Requisito | Fuente | Componente | Evidencia |
|---|---|---|---|
| Rectángulo 100 x 200 mm | PDF | `config.py` | reporte de dominio |
| Mortero 35 GPa, 0.16 | PDF | `config.py`, exportadores | round-trip de materiales |
| Agregado 162 GPa, 0.17 | PDF | `config.py`, exportadores | round-trip de materiales |
| CA1-CA4 | PDF | `campaign.py` | resumen de fracciones |
| A1-A3 históricos; campaña sin alargadas y L/D <= 1.35 | cambio aprobado 2026-08-28 | `shape_generation.py`, `validation.py` | reporte de aspectos |
| G1-G4 | PDF | `size_sampling.py` | CSV de inclusiones |
| Factibilidad discreta | cálculo derivado de PDF | `size_sampling.py`, `validation.py` | reporte previo a generación |
| Tres réplicas | PDF | `campaign.py` | manifiesto de campaña |
| 72 casos | PDF e inferencia documentada | `campaign.py` | prueba de conteo |
| Colocación mayor-a-menor | solicitud textual | `placement.py` | historial de colocación |
| Archivos 2D | solicitud textual | `export_2d.py` | validador y round-trip |
| Archivos 3D | solicitud textual | `export_3d.py` | validador y round-trip |
| Fuera del pipeline normal | solicitud textual | paquete independiente | regresión del CLI normal |

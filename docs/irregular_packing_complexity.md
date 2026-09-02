# Diagnóstico causal del empaquetamiento irregular 3D

## Conclusión ejecutiva

El caso extremo no está fallando porque aún no se haya encontrado una
combinación adecuada de escalas, pasos o tiempos. La causa dominante confirmada
es una interacción entre la política del terminador SQP y su modelo rotacional:
una rotación finita cambia de forma no lineal las caras y aristas de soporte,
pero el QP solo conoce su linealización en la pose actual. La dirección resultante
crea cientos de contactos nuevos incluso en la fracción mínima; después, la
búsqueda lineal vuelve a evaluar toda la geometría y los guards hacen crecer el
problema sin corregir ese error de soporte.

La irregularidad sí aumenta el trabajo geométrico por pareja y hace más sensible
la linealización rotacional, pero las mediciones del checkpoint extremo
demuestran que SAT, la fase amplia y el primer QP no explican ejecuciones de
horas. En una ejecución de 108,85 s, OSQP consumió solo 12,12 s; los 96,73 s
restantes fueron trabajo exterior del SQP. La prueba causal decisiva congeló
únicamente las rotaciones durante la generación de cortes: los contactos nuevos
bajaron `636 → 387 → 167 → 53 → 18 → 4` y apareció un paso aceptable. Con
rotaciones activas, el mismo procedimiento quedó fijado en 426 contactos nuevos.

La reducción decisiva aparece un nivel antes del terminador. `/4` demostró que
una población separada por construcción permite omitir PyBullet y el worker QP,
registrar `already_separated` y ejecutar de nuevo SAT independiente. Sin
embargo, la campaña completa encontró un segundo contraejemplo: sus capas
MaxRects fallaron en `CA4_A2_G1_R01` por fragmentación aunque sobraba 16,595
veces el volumen AABB mínimo pendiente.

El backend vigente `/7` conserva primero la pasada barata y certificable
`deterministic_global_layers_maxrect`. Sólo ante su agotamiento estructural
congela todas las capas inferiores, revierte la capa terminal completa y
ejecuta una vez `deterministic_terminal_layer_exact_continuation` sobre las
partículas revertidas y todavía no colocadas. El espacio libre se reconstruye
restando los slots congelados de todas las cajas que intersectan. No se ejecuta
MEB desde cero, guillotina, reinicios, PyBullet ni SQP como rescate. Si la única
continuación se agota, el caso falla de forma cerrada con ambos reportes.

Esa corrección reveló dos problemas del primer inicializador guillotina. Primero,
puntuaba exhaustivamente seis cortes para cada terna
partícula–caja libre–orientación; la factorización exacta del score eliminó ese
costo sin alterar la elección. Segundo, CA4 no falló por falta de volumen sino
por fragmentación tridimensional: en el grano 936 quedaba 2,3046 veces el
volumen mínimo todavía solicitado, pero ninguna caja libre reunía a la vez las
tres longitudes necesarias. La coalescencia exacta de cajas adyacentes produjo
cero merges. Ese contraejemplo descartó tanto seguir optimizando el selector
guillotina como recurrir a crecimiento SAT de costo no acotado.

Esta conclusión se obtuvo sobre `CA4_A3_G4_R03`, con 1 678 partículas, sin
ejecutar PyBullet ni un solver durante el perfil causal. El reporte inmutable se
conserva en:

```text
/home/useche/delaunay_scratch/
  CA4_A3_G4_R03_contact_network_analysis_20260831TCzLCkr/
  contact_network_report.json
```

Su fingerprint es
`086e0608c9f06b717788bb299ab013886445d1d5ba008485a54ae93867e81867`.

Los perfiles QP inmutables complementarios se conservan en:

```text
/home/useche/delaunay_scratch/
  CA4_A3_G4_R03_qp_component_benchmark_20260901TUjIVla/
  CA4_A3_G4_R03_first_fullscale_qp_profile_20260901TIyix00/
```

Ninguno aplicó el vector QP ni modificó el checkpoint.

## Qué cambió al exigir partículas irregulares

En 3D, SAT necesita normales de caras y productos cruzados entre direcciones de
aristas. Las formas del caso medido tienen:

- entre 5 y 10 normales de cara, media 6,34;
- entre 9 y 24 direcciones únicas de arista, media 13,03;
- por pareja AABB, una mediana de 144 y un percentil 95 de 288 productos
  arista×arista.

La pérdida de simetrías reduce la cantidad de direcciones paralelas que pueden
colapsarse. Por eso una pareja irregular cuesta más que una esfera o un prisma
con muchas aristas paralelas. Esta dificultad geométrica es real, pero no es el
cuello principal del caso extremo.

## Perfil causal del checkpoint

La población tiene 1 407 003 pares combinatorios. La fase amplia conserva solo
14 055, el 0,999 %. La evaluación completa de contactos tarda 0,832 s y la fase
amplia 0,163 s. Por tanto, el sistema ya evita materializar un problema SAT de
todos contra todos.

| Medida | Base física 0,999 | Proxy 1,002, etapa 1 | Proxy 1,002, etapa 2 |
| --- | ---: | ---: | ---: |
| Candidatos AABB | 14 055 | 14 064 | 14 056 |
| Contactos partícula-partícula | 1 421 | 897 | 843 |
| Contactos con paredes | 427 | 384 | 371 |
| Tamaño del componente mayor | 1 039 | 547 | 485 |
| Partículas aisladas del grafo | 586 | 747 | 781 |
| Penetración máxima | 0,03708 | 1,41668 | 0,38092 |
| Suma de penetraciones² | 0,009689 | 4,30808 | 1,74607 |
| Tiempo de evaluación SAT completa | 0,832 s | 0,742 s | 0,666 s |

El proxy 1,002 fragmenta el grafo, pero no reduce los candidatos AABB. Además,
la primera etapa multiplica la penetración máxima por aproximadamente 38 y la
energía cuadrática por más de 400. Es una descarga impulsiva que desplaza el
conflicto hacia otras partículas y paredes, no una ruta limpia hacia la
factibilidad. Elegir manualmente más escalas de proxy puede encontrar una
trayectoria particular, pero no reduce la complejidad estructural ni ofrece una
regla predictiva.

## Causas confirmadas

### 1. El QP representa cuerpos que no participan, pero eso no basta para explicar las horas

En el estado base hay 1 848 restricciones de contacto, pero el QP crea 6 grados
de libertad y 6 restricciones de región de confianza para cada una de las 1 678
partículas. El resultado, antes de añadir guards, es:

- 11 916 variables;
- 13 764 filas;
- 10 068 grados de libertad rígidos;
- 10 068 filas de región de confianza;
- 1 848 filas de contacto y 1 848 de no negatividad de slack.

Los contactos y sus slacks representan solo el 26,85 % de las filas. Los 586
cuerpos aislados tienen solución rígida cero por construcción, pero siguen
formando parte de la factorización. Es desperdicio corregible, no evidencia de
que este QP concreto sea lento: el benchmark posterior resolvió el problema
global base en 0,137 s.

### 2. El QP es separable por el grafo de contactos

El grafo base tiene 609 componentes si se incluyen los aislados; solo 23 son no
triviales. Las paredes son restricciones unarias y no deben convertirse en un
supernodo que fusione componentes independientes.

Al eliminar cuerpos sin restricciones y conservar bloques independientes, el
estado base pasa de 11 916 variables globales a 9 162 variables activas. El
bloque mayor tiene 7 874 variables. En la segunda etapa medida, el bloque mayor
baja a 3 487 variables. Esta descomposición es algebraicamente exacta para el QP
linealizado: no cambia pesos, tolerancias ni el criterio geométrico posterior.

El benchmark evita una conclusión simplista:

| Estado | Global, setup+solve | Bloques, suma setup+solve | Tiempo total del worker | Resultado |
| --- | ---: | ---: | ---: | --- |
| Base física 0,999 | 0,137 s | 0,144 s | 0,193 s en bloques | No acelera; domina el componente de 1 039 cuerpos |
| Proxy etapa 2 | 0,117 s | 0,052 s | 0,125 s en bloques frente a 0,131 s global | 2,23× en solver, casi neutro extremo a extremo |

En la base, los vectores global y recompuesto difieren como máximo
`2,04e-6`, con diferencia relativa de objetivo `3,42e-6`; ambos son factibles
dentro del margen QP. En la etapa 2 fueron idénticos byte a byte. Por tanto, la
descomposición es válida, pero debe activarse solo cuando el componente mayor y
el costo previsto superen el overhead de cientos de setups.

### 3. La búsqueda lineal es el cuello dominante

La traza persistida de 12 iteraciones, iniciada desde el estado físico 0,999,
duró 108,85 s. La suma de `solve_seconds` fue 12,12 s, el 11,14 %. Los 96,73 s
restantes corresponden principalmente a reconstruir geometría y evaluar
contactos completos para cada fracción de retroceso.

| Iteración | Contactos | Fracción aceptada | Guards nuevos | Pool de guards | Iteraciones OSQP | Tiempo OSQP |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 330 | 1 | 1 114 | 1 114 | 1 275 | 0,151 s |
| 2 | 1 533 | 1 | 1 352 | 2 466 | 425 | 0,049 s |
| 3 | 2 524 | 1/2 | 691 | 3 157 | 1 750 | 0,295 s |
| 4 | 2 689 | 1/4 | 526 | 3 683 | 2 675 | 0,637 s |
| 5 | 2 701 | 1/32 | 260 | 3 943 | 1 700 | 0,582 s |
| 6 | 2 717 | 1/64 | 111 | 4 054 | 1 275 | 0,498 s |
| 7 | 2 719 | 1/128 | 53 | 4 107 | 1 250 | 0,495 s |
| 8 | 2 724 | 1/256 | 32 | 4 139 | 2 600 | 1,036 s |
| 9 | 2 723 | 1/512 | 13 | 4 152 | 4 125 | 1,724 s |
| 10 | 2 723 | 1/1024 | 13 | 4 165 | 4 850 | 2,114 s |
| 11–12 | 2 723 | rechazado | 17 | 4 182 | hasta 6 050 | hasta 2,384 s |

La energía cuadrática sí bajó de `0,009689` a `0,001591`, pero los contactos
subieron de 1 848 a 2 723. El mérito anterior ponderaba 25 % conteo, 50 %
energía y 25 % profundidad; por eso consideró progreso convertir pocos
contactos relativamente profundos en muchos contactos someros. Esa dirección
es contraria al contrato terminal, que exige cero contactos.

El umbral `trust_shrink_step_fraction=1/64` ya indicaba que una dirección había
salido de su radio útil, pero el código continuaba evaluando 1/128, 1/256, ...,
hasta 1/8192. Cada prueba cuesta aproximadamente una evaluación completa de
contactos. El intento largo de 2 390 s partió también del estado físico 0,999;
no fue causado por haber usado por accidente el checkpoint fullscale.

### 4. El primer filtro causal reduce costo, pero revela una dirección incompleta

Se comparó sobre el mismo checkpoint una primera corrección que prohibía
aumentar contactos, detenía el retroceso en 1/64 y no conservaba guards de una
búsqueda que finalmente aceptara otra fracción. No se cambió ningún parámetro
físico.

| Medida | Histórico | Primer filtro causal |
| --- | ---: | ---: |
| Tiempo `finish_sqp` | 108,85 s | 72,40 s |
| Tiempo fuera del solver | 96,73 s | 50,68 s |
| Evaluaciones de búsqueda lineal | 86 derivadas | 57 medidas |
| Contactos finales | 2 723 | 1 330 |
| Guards finales | 4 182 | 2 145 |
| Resultado | presupuesto agotado | estancado en iteración 9 |

La política evita la explosión de contactos y reduce el tiempo 33,5 %, pero no
resuelve el residual. Después del primer paso, las ocho iteraciones siguientes
fueron rechazadas y la geometría quedó fija en 1 330 contactos. El solver pasó
a consumir 21,72 s porque los guards del episodio rechazado crecieron hasta
2 145; una iteración alcanzó el límite de 50 000 pasos ADMM.

El perfil aislado de la segunda dirección explica por qué. Desde los 1 330
contactos, el QP que solo conoce los contactos activos produce:

| Fracción | Contactos | Nuevos | Perdidos | Suma de penetraciones² | Máxima penetración |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 533 | 1 372 | 1 169 | 0,004874 | 0,015500 |
| 1/2 | 2 385 | 1 189 | 134 | 0,003002 | 0,012618 |
| 1/4 | 2 365 | 1 093 | 58 | 0,004570 | 0,018931 |
| 1/8 | 2 316 | 1 012 | 26 | 0,005980 | 0,022087 |
| 1/16 | 2 218 | 903 | 15 | 0,006840 | 0,023666 |
| 1/32 | 2 073 | 751 | 8 | 0,007306 | 0,024455 |
| 1/64 | 1 900 | 572 | 2 | 0,007548 | 0,024850 |

Las 572 claves nuevas de 1/64 aparecen en todas las fracciones; los conjuntos
están perfectamente anidados. Por tanto, ni una fracción menor ni un criterio
de aceptación distinto puede volver útil esa dirección. El defecto restante es
del modelo convexo: solo linealiza penetraciones actuales y desconoce parejas
separadas que la propia región de confianza puede alcanzar.

### 5. La rotación finita, no la holgura del guard, causa el punto fijo

Se ensayaron tres correcciones dirigidas sobre exactamente la segunda dirección,
sin cambiar parámetros físicos:

| Prueba | Tamaño/costo | Contactos nuevos en la fracción 1/64 | Conclusión |
| --- | ---: | ---: | --- |
| Working set proactivo por alcance rígido | 27 837 pares, 9 172 guards, 20 570 variables, 31 072 filas, 6,66 s de OSQP | 239 | Demasiado grande y todavía incompleto |
| Los mismos guards con slack exactamente cero | Igual orden | 239 | La holgura no era la causa |
| Generación iterativa de cortes con rotación | Pool `0 → 572 → 763 → 778 → 780` | se fija en 426 | La relinealización rotacional no converge |

El working set proactivo cubría todas las claves que la dirección original iba
a crear y sus guards se satisfacían prácticamente con residuo cero. Aun así,
aparecían 239 contactos nuevos. Esto descarta tanto una selección insuficiente
de vecinos como una penalización de slack demasiado débil. El eje separador
linealizado en la pose inicial no certifica la geometría después de una rotación
finita: cambia el vértice, arista o cara que realiza el soporte.

La prueba de control conservó exactamente las traslaciones y fijó a cero las
5 034 componentes rotacionales. La generación de cortes entonces sí convergió:

```text
claves nuevas en el probe 1/64: 636 → 387 → 167 → 53 → 18 → 4
contactos:                       1 330 → 1 321
energía:                        0,0038983 → 0,0037530
penetración máxima:             0,0252441 → 0,0248495
```

La solución implementada es híbrida. El primer QP de cada episodio puede usar
rotaciones y conserva la búsqueda descendente, porque el contacto no es monótono
respecto a una fracción rotacional. Solo si todas sus fracciones se rechazan se
comprometen los contactos observados en la frontera como planos duros. Las
relinealizaciones de ese episodio permiten únicamente traslaciones y prueban la
frontera primero, donde la generación dirigida de cortes resultó convergente.
Tras aceptar una pose se limpia el pool y la rotación vuelve a estar disponible
en el siguiente estado. Así se conserva la capacidad de orientar granos sin
pedirle a una aproximación rotacional finita que actúe como certificado de no
intersección.

Reportes inmutables de estas pruebas:

```text
/home/useche/delaunay_scratch/CA4_A3_G4_R03_proximity_working_set_profile_20260901TuxhRJJ/
/home/useche/delaunay_scratch/CA4_A3_G4_R03_hard_proximity_guards_profile_20260901TIGoRrX/
/home/useche/delaunay_scratch/CA4_A3_G4_R03_constraint_generation_profile_20260901TqQaMII/
/home/useche/delaunay_scratch/CA4_A3_G4_R03_translation_only_cg_profile_20260901TFNpX3g/
```

La integración del controlador híbrido se midió después sobre 12 iteraciones
completas. Recuperó el primer paso útil `1 848 → 1 330` con fracción 1 y luego
cerró dos episodios traslacionales, terminando en 1 321 contactos:

| Medida | Histórico | Filtro causal inicial | Híbrido P0 |
| --- | ---: | ---: | ---: |
| Tiempo de `finish_sqp` | 108,85 s | 72,40 s | 36,60 s |
| Contactos terminales | 2 723 | 1 330 | 1 321 |
| Tiempo interno de solver | 12,12 s | 21,72 s | 2,89 s |
| Evaluaciones SAT de línea | 86 derivadas | 57 | 36 |
| Resultado exacto | no | no | no |

El híbrido reduce 66,4 % el tiempo del SQP histórico y evita la explosión de
contactos, pero 12 iteraciones todavía no certifican separación total. Sus dos
episodios acumularon hasta 1 239 y 1 300 guards antes de aceptar sendos pasos
`1/64`. Por ello es una corrección de costo y estabilidad, no evidencia de
Puerta A por sí sola.

Reporte P0:

```text
/home/useche/delaunay_scratch/
  CA4_A3_G4_R03_hybrid_controller_ab_sqp12_p0_20260901TUp1vEZ/
  run/ab_report.json
SHA-256: 8adcb4cb2887f9f38a89fc22249ea16ec8ee7d799553ea90a805ef870fdd16ba
```

También se falsificó una actualización agresiva del radio de confianza. Hacer
que el siguiente `trust_scale` adoptara directamente la fracción aceptada
`1/64` dejó prácticamente igual el segundo pool de guards (1 243 frente a
1 300), empeoró OSQP hasta 50 000 iteraciones y elevó el tiempo a 65,06 s. El
estado terminó con 1 326 contactos. El factor fijo `0,5` medido en P0 se conserva;
no se añade otra regla escalar.

```text
/home/useche/delaunay_scratch/
  CA4_A3_G4_R03_hybrid_trust_certified_ab_sqp12_20260901TMlFzgK/
  run/ab_report.json
SHA-256: 71aef14919723d543f15b63e03070cc0ba294983f4ba334c19b8e652f3b9fd53
```

### El alternador denso SQP/exacto amplifica el residual

La secuencia productiva se reprodujo después sobre el mismo checkpoint, con su
generador histórico verificado por fingerprint y por el baseline exacto
`1 848 = 1 421 + 427`. Nueve etapas completas consumieron 368,79 s sin producir
una pose terminal. Los cinco SQP redujeron parcial o marginalmente el residual,
pero cada proyección exacta completa volvió a aumentarlo:

| Etapa | Entrada | Salida | Cambio |
| --- | ---: | ---: | ---: |
| SQP 1 | 1 848 | 1 321 | -527 |
| Exacta 1 | 1 398 | 2 187 | +789 |
| SQP 2 | 2 187 | 1 525 | -662 |
| Exacta 2 | 1 710 | 2 305 | +595 |
| SQP 3 | 2 305 | 2 266 | -39 |
| Exacta 3 | 2 258 | 2 290 | +32 |
| SQP 4 | 2 290 | 2 266 | -24 |
| Exacta 4 | 2 256 | 2 306 | +50 |
| SQP 5 | 2 306 | 2 288 | -18 |

La entrada propia de algunas etapas exactas difiere de la salida SQP porque
`finish_exact` mueve primero cada cuerpo hacia la caja antes de volver a medir.
Después aplica separaciones por parejas secuenciales sobre una red densa: al
resolver una penetración crea otras que ese barrido todavía no controla. Este
proyector fue diseñado para un residual local de hasta 16 contactos; entregarle
miles de contactos no reduce complejidad, sino que reinicia repetidamente una
cascada de contactos.

El tiempo acumulado confirma el mismo patrón: 221,81 s en SQP y 146,98 s en las
etapas exactas. Dentro de SQP, 176,80 s fueron 192 evaluaciones de búsqueda
lineal, frente a 36,82 s de solver y 3,90 s de ensamblaje. Por tanto, alternar
más veces no constituye una estrategia de convergencia.

Reporte inmutable:

```text
/home/useche/delaunay_scratch/
  CA4_A3_G4_R03_current_sequence_legacy_shapes_20260901T0sBbTwZt/
  run/sequence_report.json
SHA-256: ddbeef4a678561ef5617e9fe0f27e07b484b5ea637c4e905821109dc0598a9c4
```

La corrección estructural es reservar `finish_exact` para el umbral local que
puede manejar y mantener la resolución global en un método con restricciones
simultáneas. La detección de meseta exacta también considera ahora, además del
conteo, la energía y la penetración máxima; una reducción continua de esas
métricas no se declara falsamente estancada.

Tampoco basta con reiniciar indefinidamente el SQP. Un control sin ninguna etapa
exacta ejecutó cuatro llamadas frescas de 12 iteraciones:

```text
contactos: 1 848 → 1 321 → 1 309 → 1 306 → 1 305
ganancia:            527      12        3        1
```

En 140,57 s, la energía bajó de `0,0048446` a `0,0032186` y la penetración
máxima de `0,0370809` a `0,0233319`, pero la topología del residual apenas
cambió después del primer ciclo. Cada reinicio volvió a reconstruir pools de
1 460–1 589 guards y consumió otras 30 evaluaciones SAT. Por tanto, repetir
SQP reduce profundidad sin abrir el atasco global y no es una ruta terminal.

```text
/home/useche/delaunay_scratch/
  CA4_A3_G4_R03_sqp_only_cycles_validated_20260901TEpu9qO5D/
  run/sqp_only_cycles_report.json
SHA-256: 170a45dd206704b1ceeb46ce4dad1ad4e00dec4d360213efbe1e0dad0db0fe0b
```

Una continuación PyBullet, aplicada sin overrides al checkpoint físico 0,999,
tampoco cerró el caso. La escala uniforme previa había reducido la salida
fullscale de `4 041 → 1 644` contactos; fue la primera dinámica a 0,999 la que
redistribuyó esas penetraciones hasta `1 848`, no el escalado. Ese checkpoint ya
tenía 399 partículas fuera según la validación SAT independiente. La nueva
continuación agotó 540 s y 6 918 pasos: redujo `1 848 → 1 488` contactos, la suma
de penetraciones² en 58,5 % y la penetración máxima en 40,6 %, pero todavía dejó
1 101 solapes y 366 partículas fuera. PyBullet corrigió parcialmente un estado
ya inválido; no expulsó una población antes contenida. La dinámica es un
precondicionador lento, no un terminador exacto, y repetirla sería otra forma de
tanteo.

```text
/home/useche/delaunay_scratch/
  CA4_A3_G4_R03_pybullet_physical0999_causal_hAHlDzaC/
  causal_report.json
SHA-256: 4973b20f27e294a1d6fb7a5e461be4f935d1a5bc2bf8d1c1da202d83550dfa6d
```

### El primer inicializador certificado tenía una búsqueda exhaustiva evitable

La ruta de slots es geométricamente simple: encierra cada poliedro en una AABB
orientada, asigna esa caja a una celda guillotina y obtiene separación por
construcción. Su primera implementación, sin embargo, examinaba para cada grano
todas las cajas libres, 24 orientaciones y los seis órdenes de corte. En CA4,
con 1 678 partículas y hasta 3 355 cajas, la cota era 405 458 496 llamadas a
`_candidate_score`. Cada llamada construía hasta tres cajas y varios arrays.

El canario diagnóstico se detuvo de forma limpia después de 781 s a 100 % de un
núcleo, sin hijos PyBullet/SQP y sin escribir poses ni salidas. El costo medido de
`_candidate_score` era 13,47 µs; continuar podía consumir decenas de minutos sin
aportar información causal nueva.

El score ya era lexicográfico:

```text
(volumen de caja, volumen de slot, sliver, prioridad, índice, orden)
```

Ningún `sliver` puede compensar un volumen de caja o de slot mayor. El selector
optimizado agrupa cajas por el primer volumen factible, conserva solo las
orientaciones con el volumen de slot mínimo y ejecuta el score original para
esos finalistas. Por ello la elección y la pose son idénticas por construcción.
Un oráculo del algoritmo exhaustivo verifica 80 estados aleatorios, empates de
volumen, tolerancias frontera y casos sin solución. En un microbenchmark de 100
cajas y 24 orientaciones la selección pasó de 0,35338 s a 0,000535 s, unas 660
veces más rápida, con resultado bit a bit igual. Esta es una reducción de
complejidad del algoritmo, no un ajuste de parámetros.

### La guillotina falla por fragmentación, no por capacidad

La optimización anterior permitió observar el punto de fallo real de CA4. La
guillotina colocó 935 de las 1 678 partículas y rechazó la de rango 936. En ese
momento quedaban 1 871 cajas libres. Su volumen total era 2,3046 veces el
volumen de la menor AABB que aún debía colocarse y, consideradas por separado,
las longitudes libres de cada eje admitían más de mil cajas. El fallo consistía
en que ninguna caja reunía simultáneamente las tres longitudes: los cortes
locales habían fragmentado el dominio en espacios incompatibles.

Fusionar de forma exacta cajas libres adyacentes no cambió el estado: produjo
cero merges y el fallo permaneció en el mismo rango. Por tanto, no era correcto
aumentar intentos, cambiar tolerancias o dejar que un fallback SAT resolviera
una fragmentación creada por el propio particionador. La reducción estructural
consiste en bajar la decisión global a una dimensión: capas disjuntas en Y. El
problema restante dentro de cada capa es bidimensional y se mantiene mediante
rectángulos libres máximos X-Z, subdivididos contra todas las colocaciones
previas de esa capa.

El prototipo determinista se ejecutó dos veces y produjo poses bit a bit iguales.
CA2 colocó 480 de 480 partículas en ocho capas. CA4 colocó 1 678 de 1 678 en 18
capas, utilizó 197,602 de los 200 mm disponibles en Y y tardó 3,206 s en la fase
de empaquetamiento. La comprobación exhaustiva de sus 1 407 003 pares encontró
cero solapes y la contención encontró cero partículas fuera. El reporte
inmutable es:

```text
/home/useche/delaunay_scratch/balanced_partition_prototype/
  balanced_partition_prototype_report.json
SHA-256: 6eed168265847df74c96ff873c5c2061498e136a90235f9b264e4087680fbd18
```

Este resultado no relaja la geometría ni la fracción objetivo. Cambia la
representación del espacio libre para evitar que decisiones guillotina 3D
destruyan combinaciones de longitudes que siguen siendo factibles globalmente.

### 6. Los guards de candidatos no aplicados globalizan el problema

La búsqueda lineal registra todo contacto nuevo observado en intentos
antes de saber si finalmente aceptará otra fracción y conserva esos planos de
corte en las iteraciones siguientes. Así, incluso las dos primeras poses
aceptadas añadieron 1 114 y 1 352 guards de otras configuraciones. El pool llegó
a 4 182; 1 579 seguían como filas no activas en el QP final. Cada guard añade
una fila y un slack, y un contacto transitorio puede mantener conectados bloques
que ya no interactúan.

Además, el límite de estancamiento no distinguía un working set inmóvil de uno
que todavía estaba descubriendo restricciones. La corrección mantiene guards
solo durante un episodio rechazado, confirma cada candidato mediante SAT y
limpia el pool después de un paso aceptado. La aceptación exacta posterior sigue
siendo la autoridad geométrica.

La comprobación no lineal rechaza además cualquier candidato que vuelva a
colisionar con una pareja protegida por el episodio. Esto hace que el residuo
numérico permitido por OSQP no pueda convertir una guarda lineal casi satisfecha
en un contacto geométrico aceptado. Solo las rondas sin guards nuevos consumen
el presupuesto de estancamiento; las rondas con un working set creciente siguen
acotadas por el presupuesto exterior de iteraciones.

Durante esta revisión también se corrigió una colisión de identidad: dos paredes
inferiores distintas del mismo cuerpo compartían la clave
`(cuerpo, None, wall_lower)`. La clave incluye ahora el eje de la pared.

### 7. El primer QP fullscale tampoco explica las horas

El primer QP del checkpoint fullscale tenía 4 041 contactos, un componente de
1 410 cuerpos, 14 109 variables, 18 150 filas y 61 134 coeficientes no nulos.
OSQP lo resolvió en 0,472 s y 1 475 iteraciones, con violación primal
`5,2e-17`. Frente al estado físico 0,999 tenía 2,187 veces más contactos y
1,905 veces más coeficientes, pero tardó solo 3,447 veces más. El estado de
entrada importa, pero no produce por sí solo una ejecución de horas.

### 8. Se pierde la coherencia temporal de OSQP, una optimización secundaria

Cada iteración externa escribe un QP, crea un proceso aislado, construye una
instancia nueva de OSQP y la destruye al terminar. El flag de warm start solo
actúa dentro de esa instancia; no reutiliza la solución primal/dual de la
iteración anterior. Tampoco se conserva la factorización cuando la estructura
permanece estable.

La documentación oficial de OSQP indica que su ventaja para problemas
paramétricos proviene precisamente del warm start y del cache de la
factorización. La interfaz Python permite actualizar valores de `P`, `A`, `q`,
`l` y `u`, además de proporcionar `x` e `y` iniciales. Sin embargo, el QP base
acondicionado tardó solo 0,137 s; la persistencia del worker no es la primera
palanca. Debe implementarse después de controlar guards y relinealizaciones, y
solo reutilizar factorización cuando el patrón disperso permanezca estable.

### 9. Las paredes son parte central del residual

Los 427 contactos de pared son el 23,1 % del total, pero aportan el 51,5 % de la
suma de penetraciones². Las paredes en los ejes cortos `x` y `z` dominan. Un
método que solo proyecte contactos entre partículas no resolverá el problema;
las restricciones de pared deben permanecer en el mismo bloque local que cada
cuerpo afectado.

### 10. Los granos grandes forman la columna vertebral del atasco

Las 320 partículas de diámetro mayor o igual que 12,5 representan el 19,1 % de
la población, pero concentran el 49,8 % de las incidencias del grafo. Inflar
uniformemente todas las colisiones transmite tensión a través de esta red y
explica la expulsión hacia las paredes. Una continuación futura debe basarse en
el residual del grafo y no en una lista fija de escalas.

## Hipótesis descartadas como causa dominante

- **Todos contra todos en el terminador:** falso. La fase amplia reduce
  1 407 003 pares a 14 055 y AABB no crea filas del QP.
- **SAT explica las horas:** falso para este caso. La evaluación completa está
  por debajo de un segundo.
- **Todo QP global es intrínsecamente lento:** falso. Dos estados acondicionados
  resolvieron globalmente en 0,117–0,137 s y el primer QP fullscale en 0,472 s.
- **El timeout se consume dentro de OSQP:** falso. En la traza medida, el solver
  fue solo el 11,14 % del tiempo total.
- **Solo faltan más pasos de PyBullet:** falso como estrategia general. Después
  de la caída inicial, el residual entra en una meseta lenta y conserva miles de
  contactos.
- **El proxy fijo reduce limpiamente la dificultad:** falso. Fragmenta el grafo
  pero aumenta severamente la penetración y la energía.
- **Basta con añadir todas las parejas alcanzables al QP:** falso. El ensayo
  añadió 9 172 guards y triplicó el tiempo del solver, pero una rotación finita
  todavía creó 239 contactos nuevos.
- **Los guards fallan porque su slack es barato:** falso. Fijar el slack a cero
  no cambió los 239 contactos nuevos.
- **La generación de cortes converge manteniendo rotaciones:** falso en el
  checkpoint medido. Se estabilizó en 426 claves nuevas; al congelar solo las
  rotaciones convergió hasta cuatro.
- **Basta con ignorar contactos pequeños:** incompatible con el contrato. La
  aceptación exige cuatro ceros exactos, SAT independiente y preservación
  geométrica.

## Correcciones implementadas

La ruta productiva resultante conserva el generador y endurece el certificado:

1. Intenta una vez capas/MaxRects y, sólo tras su agotamiento certificado, una
   vez cajas vacías máximas 3D solapantes; elimina guillotina, reinicios y
   `sat_separated_growth`.
2. Ordena partículas por volumen mínimo orientado, longitud mayor, longitud
   menor e identificador numérico; el score MEB minimiza lado residual corto,
   desperdicio de volumen y residuos medio/largo.
3. Recalcula las cuatro métricas tras inicializar y no ejecuta PyBullet ni SQP si
   ya son cero. Los informes registran explícitamente ambos workers como no
   ejecutados y no inventan versiones de procesos que no corrieron.
4. Conserva escala física 1,0 cuando el estado inicial ya es válido; 0,999 queda
   aprobado solo como relajación real y auditada, no como intento automático.
5. Reserva el acabado exacto para residuos locales de hasta 16 contactos. Un
   residual denso no vuelve a entrar en el alternador que las pruebas causales
   falsificaron.
6. Mantiene en el SQP reutilizable la aceptación monótona, los guards no lineales,
   el límite 1/64 y los episodios traslacionales, con pruebas negativas de
   regresión.
7. Exige al final SAT independiente de todos los pares, containment, identidad,
   facetas, semejanza uniforme y las cuatro métricas exactamente nulas.

GJK con warm start, CCD o un worker OSQP persistente quedan como investigación
futura, no como requisitos de la campaña: las mediciones demostraron que no son
la primera palanca.

## Evidencia histórica `/4` y segundo contraejemplo

El snapshot aislado final
`/home/useche/delaunay_scratch/certified_initializer_layers_v4_pqHwB658`
repitió CA2 y CA4 después del último cambio de código. No escribió en las rutas
oficiales ni ejecutó workers PyBullet/SQP:

| Canario | Partículas | Capas | Altura Y usada | Inicialización | Backend total | Resultado |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `CA2_A2_G1_R01_run03` | 480 | 8 | 164,105780 | 6,409 s | 7,831 s | escala 1,0; cuatro ceros |
| `CA4_A3_G4_R03_run03` | 1 678 | 18 | 198,500049 | 31,533 s | 42,006 s | escala 1,0; cuatro ceros |

Ambos aprobaron SAT independiente, containment, identidad y preservación; los
dos flags de worker son `false`. CA4 tardó 69,071 s de extremo a extremo,
incluidos generación, exportación y auditorías. Tres repeticiones produjeron
los mismos SHA-256 para nodos, aristas, caras y elementos. La configuración
exacta tiene SHA-256
`1d9f7da634aab56f5aad0cb83e54b76be43b2fb702705181b6adefd5688c0a33`.

Los fingerprints finales son:

- CA2: `placement_report.json`
  `b086fe864fe973857c0f21985d23d6a36e38aac3fbfc0aa4e5cd469ee5396dbe`;
  `completion_record.json`
  `6cd0116457e9beba90edc61ead2b95dc9e1681d660f52ff126e031c08c0d5fb0`.
- CA4: `placement_report.json`
  `10cbc2f8601af353d7bac09ef635449f4002279e95a5b1cfa78ac6e6fee99bbf`;
  `completion_record.json`
  `2cf538319f0eb0c26e8df273b37a677158dd5d831a7abf55e658936c8f1b5b9a`.

La suite final pasó con `810 passed, 18 skipped`, cobertura `79,73 %`, Ruff y
documentación estricta en verde. Esa evidencia demostró el cierre del costo
SQP, pero no autorizó `/5`.

La campaña `/4` posterior completó 36/72 casos y falló de forma segura en
`CA4_A2_G1_R01` (semilla `12898733879759098345`):

- capas/MaxRects: rango 287, 286/721 colocadas, 8 capas y solo 4,674083 mm de
  altura Y continua;
- guillotina concentrada: rango 669, 668/721 colocadas;
- volumen físico: 60,2725 %; volumen AABB orientado mínimo: 88,2032 %;
- al fallar la guillotina quedaban 247.315 mm³ libres frente a 14.903 mm³ de
  AABB pendientes, razón 16,595.

El reporte causal inmutable es
`/home/useche/delaunay_scratch/ca4_a2_g1_initializer_causal_audit/ca4_a2_g1_initializer_causal_audit_v2.json`,
SHA-256
`c2b54ad6b933127366a152de3da3ae6460e42bae4b4d04514151c71dfa563f0c`.
La separación rígida de partículas pequeñas también se descartó: requería
227,4847 mm de altura en un dominio de 200 mm.

## Evidencia estructural MEB `/5` (historia de puerta fallida)

El mismo export exacto se resolvió sin cambiar formas, escala ni tolerancias:

| Canario | Partículas | Tiempo de empaque | Cajas libres máximas | Resultado |
| --- | ---: | ---: | ---: | --- |
| `CA4_A2_G1_R01` | 721 | 5,16 s | 487 | escala 1,0; cero solapes/salidas |
| `CA4_A3_G4_R03` | 1.678 | 20,82 s | 788 | escala 1,0; cero solapes/salidas |

Las repeticiones conservaron hashes semánticos bit a bit. Se auditaron las
259.560 parejas de G1 y las 1.407.003 de G4, sin solape AABB, salida del dominio
ni contacto SAT. La prueba integrada en el controller productivo Python 3.12
dio `2 passed, 5 deselected in 88.18s` y máximo de memoria 101.712 KB. El
reporte del prototipo es
`/home/useche/delaunay_scratch/ca4_a2_g1_structural_kxecRowX/meb_output/maximal_empty_boxes_prototype_report.json`.

La ruta MEB única de `/5` cerró el contraejemplo G1, pero no pasó a ser una
campaña autorizable: imponía el costo de la representación MEB también a los
casos que capas/MaxRects ya resolvía directamente. Esa evidencia se conserva
como diagnóstico, no como puerta vigente.

## Portafolio estructural acotado `/6` (historia de campaña fallida)

La corrección productiva es un portafolio fijo, no una búsqueda de parámetros:

1. una única pasada `deterministic_global_layers_maxrect`;
2. sólo si termina con `global_layers_maxrect_exhausted`, una única pasada
   `deterministic_maximal_empty_boxes_3d`;
3. cualquier otro fallo cierra el caso, sin guillotina, reinicios, crecimiento
   SAT, PyBullet o SQP de rescate.

En los siete canarios, capas resolvió cinco casos y MEB sólo los dos G1 densos
`CA4_A1_G1_R02` y `CA4_A2_G1_R01`. Los siete aprobaron contención, cero solapes,
preservación rígida y determinismo; la ejecución guillotina fue cero. El reporte
causal `pure_layers_then_meb_seven_canaries_v1.json` tiene SHA-256
`65800168bcbf37b5ff443a122727eb640b61ed6c5c65e631eb8c4471bb82ab8f`.
La matriz final independiente 7/7, incluidas las repeticiones deterministas, es
`/home/useche/delaunay_scratch/meb_policy_matrix_20260901T_new/portfolio_matrix.json`,
SHA-256 `3290fe703f08493509d9de5a0b4eed5a4a232c8bb0ff75f5d067f3c12e4ede97`.

El certificado `/6` liga al mismo caso el orden del portafolio, la estrategia
elegida, el conteo estructural exacto (uno o dos), 24 orientaciones candidatas,
cero reinicios y, cuando gana MEB, el fallo de capas con su rango, partículas
colocadas, altura usada/restante, dominio y tolerancias.

Los siete canarios no cubrieron toda la fragmentación posible. La campaña `/6`
completó 58 casos y se detuvo de forma segura en el caso 59,
`CA4_A1_G4_R02`: capas colocó 1.559/1.678 partículas y MEB desde cero sólo
1.426/1.678. No faltaba volumen: quedaban 12,73 veces el volumen AABB mínimo
pendiente tras capas y 6,18 veces tras MEB. Cambiar el eje de capas o ampliar
orientaciones empeoró el rango. El diagnóstico causal está sellado por SHA-256
`e8de1c6b3f331745b9abcc9337cb98374cea5ddde0cb0845b4ec69944cf15bc8`.

## Continuación de capa terminal `/7`

Conservar todo el prefijo resolvió G4, pero en G1 dejó 2/721 partículas sin
colocar. La causa era la barrera geométrica creada por la capa terminal. `/7`
aplica una única relajación derivada de esa estructura:

1. ejecuta capas/MaxRects una vez;
2. ante agotamiento certificado, identifica la capa de mayor `lower`;
3. congela todas las demás colocaciones y sella sus poses con SHA-256;
4. revierte la capa terminal completa;
5. reconstruye exactamente el espacio libre restando los slots congelados;
6. coloca una vez el residual revertido/no colocado con cajas vacías máximas.

No existe un parámetro de número de capas, una secuencia de tanteos ni una ruta
MEB global. El caso degenerado sin ninguna colocación congelada se rechaza. La
política pasó los 27/27 casos de `/6` que habían agotado capas, con escala 1,0,
SAT exacto, preservación rígida, cero contactos y continuaciones de
3,53–31,55 s. Evidencia:

- investigación causal, SHA-256
  `5c2e3b02fc96232308fe2e64dc1ad6a173c8d5bd66f29df69f10c8739db3c462`;
- barrido 27/27, SHA-256
  `f30d1f40f499aad0b48c6cbc9813bd2ff09bfb94c3f1d5e1e3c8d5815990996f`;
- ocho canarios deterministas, SHA-256
  `4735f8a54b093985e0e148875a5420f67fd00da1f7c6655ece3bb517ad5ed3f8`;
- canario adicional `CA4_A3_G2_R02`, SHA-256
  `7cf06e54e1adbd08d2a0f1331855ec34197fc19bd6c1c33fb48e40acc8e754bf`.

Antes de una nueva campaña corresponde:

- ejecutar nueve puertas progresivas 3D y seis 2D, y ligar cada
  autorización al mismo bundle/configuración;
- rechazar manifiestos, canarios, workers, métricas o raíces que cambien después
  de autorizar;
- abrir las campañas completas solo cuando las dos autorizaciones sigan siendo
  válidas en lectura.

## Frontera adicional: factibilidad exacta frente a uniformidad espacial

La campaña v9 cerró el contrato geométrico: 72/72 casos 3D a escala 1,0, SAT
válido y cuatro métricas terminales iguales a cero. Una caracterización
estadística posterior identificó una propiedad distinta. El orden descendente
por tamaño y la apertura de capas desde `Y=0` asocian tamaño y posición; por eso
los artefactos pueden ser geométricamente exactos y a la vez no aprobar las
puertas opcionales de uniformidad espacial.

El diagnóstico completo no fue un barrido de parámetros. Se aislaron cuatro
familias estructurales: permutaciones rígidas de capas, particiones duras del
dominio, reubicación en AABB libres y desempate estratificado entre esquinas
geométricamente equivalentes. Las tres primeras pierden capacidad en casos
densos. La cuarta pasó dos casos representativos, pero en un tercero dejó
Cramér V en `0,23482 > 0,22`; además, hizo agotar MEB en rango 4 a un caso real
pequeño que antes era factible. La equivalencia del score inmediato no implica
equivalencia del espacio libre futuro.

Por eso el prototipo no se integró y los umbrales no se relajaron. Una solución
general necesita convertir distribución y factibilidad en un objetivo conjunto
con invariantes de no regresión, no añadir otro tanteo posterior. La evidencia
de transformación de capas se conserva en
`/home/useche/delaunay_scratch/spatial_layer_transform_20260901/` (reporte
SHA-256 `0ef875b0ffdb47add553a836ef5731fe4aaff15373f0ea801774398dd3cd951a`)
y el desempate de esquinas en
`/home/useche/delaunay_scratch/corner_stratification_v9/`. Ninguno modificó la
campaña oficial ni el repositorio principal.

## Evidencia externa

- [OSQP: documentación oficial](https://osqp.org/docs/) y
  [actualización/warm start en Python](https://osqp.org/docs/interfaces/python.html):
  factorización en setup, cache y warm start para QP paramétricos.
- [Cohen et al., I-COLLIDE (1995)](https://www.cs.princeton.edu/courses/archive/spr01/cs598b/papers/cohen95.pdf):
  fase amplia conservadora y detección exacta solo para pares seleccionados.
- [Torquato y Jiao (2009)](https://harvest.aps.org/v2/journals/articles/10.1103/PhysRevE.80.041104/fulltext):
  SAT, listas de vecinos y dificultad de optimización de empaquetamientos
  poliédricos.
- [Liu y Andrews (2022)](https://profs.etsmtl.ca/sandrews/pdf/EG22_graph_partitioning.pdf):
  partición del grafo cuerpo-restricción para resolver subsistemas rígidos.
- [Shojaaee et al. (2012)](https://arxiv.org/abs/1104.3516):
  descomposición de dominio en dinámica de contactos granulares.
- [Gilbert, Johnson y Keerthi (1988)](https://graphics.stanford.edu/courses/cs164-09-spring/Handouts/paper_GJKoriginal.pdf):
  distancia entre convexos mediante mapas de soporte.
- [Ferguson et al., Rigid-IPC (2021)](https://ipc-sim.github.io/rigid-ipc/assets/rigid_ipc_paper.pdf):
  barrera, broad phase y CCD para trayectorias rígidas sin intersección.

## Alcance y cautelas

El conteo de ejes arista×arista es una cota de trabajo: los filtros por esfera y
normales de cara pueden terminar antes. La conectividad del grafo tampoco mide
por sí sola rango ni rigidez; para eso se necesitan las normales, brazos de
palanca y profundidades del Jacobiano. Las estimaciones por tamaño de bloque no
sustituyen el benchmark del solver. Por esa razón, la implementación debe
avanzar solo después de comprobar la equivalencia y el tiempo del QP global
frente a sus bloques sobre el mismo checkpoint.

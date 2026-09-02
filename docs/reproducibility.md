# Reproducibilidad

## Contrato de campaña

Cada caso se deriva de una configuración versionada y una semilla estable. La
aceptación combina contención, ausencia de solapes, calidad geométrica,
topología, materiales explícitos y lectura de retorno de las exportaciones.

Los resultados generados no se versionan. Deben conservar junto a su
configuración resuelta, commit, entorno, semillas e informes de auditoría.

## Núcleo productivo sellado

La campaña 3D validada fija `requirements.txt`, la configuración
`external_campaign_3d_w100_pybullet_sqp_exact.json`, los módulos de
`external_postprocess` y los workers aislados. Un cambio en ese conjunto exige
una nueva autorización y no debe presentarse como compatible con evidencia
anterior.

## Tolerancias y fallback

El terminador reutilizable acepta únicamente escala lineal 1.0 o la semejanza
uniforme 0.999. Sin embargo, el backend productivo `/4` construye primero una
población certificada a escala completa. Si sus cuatro métricas ya son cero, no
la reduce ni la entrega a una dinámica de contacto: registra la omisión de
PyBullet, ejecuta solo la comprobación ligera del terminador y vuelve a validar
SAT de todos los pares.

Si el terminador reutilizable recibe desde otra herramienta una pose con
residual, la aceptación de 0.999 sigue exigiendo las cuatro métricas terminales
exactamente iguales a cero, SAT independiente y auditoría de semejanza. Esa ruta
no forma parte del cortocircuito productivo: una autorización `/4` rechaza
reducir a 0.999 una inicialización que ya estaba certificada a escala completa.
El cambio observable invalida criptográficamente autorizaciones anteriores sin
modificar sus artefactos históricos.

`full_scale_solver_attempted` registra la entrada a la comprobación a escala
completa y no finge por sí solo una invocación QP. Los campos separados
`pybullet_worker_executed` y `sqp_worker_executed` son falsos cuando la
inicialización certificada ya tiene las cuatro métricas en cero y SQP documenta
el cortocircuito `already_separated`. En esa ruta, la lista OSQP queda vacía y
las versiones de ambos workers ejecutados son `null`; el sondeo de los
intérpretes configurados permanece ligado a la autorización.

## Contrato de forma exclusivamente irregular

La generación directa no ofrece un selector regular/prismático. Cada polígono o
poliedro se construye a partir de variables aleatorias continuas y se regenera
hasta cumplir simultáneamente el número de lados/caras, la relación de aspecto,
los tamaños mínimos y las tres métricas siguientes:

- `I = hypot(CV(longitudes), CV(giros o áreas))/sqrt(2)`. Es adimensional; la
  campaña emparejada exige `I >= 0.12`.
- `theta = acos(max(abs(dot(u_i,u_j))))`. Se expresa en grados. En 2D se usan
  lados no adyacentes; en 3D se calculan por separado normales de cara y
  direcciones de todas las aristas. La campaña exige el mínimo `theta >= 4°`.
- `R = min(|r_i-r_j|)/mean(r)`, con radios de vértice respecto a su centroide.
  Es adimensional y vale cero ante pares radiales exactamente simétricos. La
  campaña exige `R >= 0.002`.

Las métricas son invariantes ante movimientos rígidos y escala uniforme. Se
evalúan al generar y se recalculan de manera independiente después de colocar.
El límite productivo es de 256 intentos deterministas por grano; un grano que no
cumple se rechaza, no se degrada a una forma regular.

Cada subsemilla se deriva de `semilla del caso + "irregular_shape" +
particle_id`, por lo que la forma no depende del orden de la muestra. La
validación poblacional calcula una huella SHA-256 invariante con distancias entre
vértices, longitudes de arista, áreas y valencias de cara. Exige al menos 99 %
de huellas únicas, multiplicidad máxima dos y diversidad de caras e
irregularidad. Antes de Puerta E se sellan 1.000 formas y un montaje PNG de 50,
seguidos de seis casos representativos.

El perfil 3D nuevo selecciona explícitamente el generador compacto
`compact_chamfered_cube`. Sus planos base se perturban y se añaden chaflanes no
adyacentes para producir 6–10 caras sin recuperar una caja regular. Además del
contrato anterior, la puerta de 1.000 limita OBB/volumen a media `<=1.55` y
máximo `<=2.0`. `random_halfspaces` permanece como valor histórico
predeterminado y no se cambia silenciosamente.

El backend no entrega a PyBullet una población penetrada ni una población ya
resuelta. Ejecuta una sola pasada `deterministic_global_layers_maxrect`; sólo su
agotamiento estructural certificado habilita
`deterministic_terminal_layer_exact_continuation`. Esta ruta congela todas las
capas inferiores, revierte exactamente la capa de mayor coordenada inferior y
reconstruye el espacio residual restando cada slot congelado de todas las cajas
libres que intersecta. Después coloca una sola vez las partículas revertidas y
no colocadas. No reinicia MEB desde el dominio vacío, no tantea escalas y no
contiene rutas productivas de guillotina, reinicio o `sat_separated_growth`.
El reporte conserva uno o dos intentos, el fallo de capas, las cotas de la capa
terminal, los conteos congelado/revertido/residual, el SHA-256 de las poses
congeladas y la reconstrucción exacta, además de las cuatro métricas iniciales
nulas y la omisión verificable de workers que ya no pueden mejorar ese estado.

Este cambio altera deliberadamente las geometrías obtenidas con semillas
anteriores en los flujos de generación directa. Para reproducir evidencia
histórica debe usarse el commit y la configuración originales; no debe mezclarse
con la autorización o la salida de la campaña irregular nueva.

## Pareja de campañas 2D/3D

Las configuraciones irregulares comparten semilla maestra, materiales,
granulometrías, escenarios, réplicas, fracciones CA1–CA4 y contrato de forma. La
expansión produce los mismos 72 identificadores y semillas en cada dimensión.
El conjunto final requiere 72 resultados 2D y 72 resultados 3D; los reportes
globales usan claves `2d:<case_id>` y `3d:<case_id>` para evitar colisiones. En
2D el backend `irregular_slot_2d` certifica una inicialización sin solapes
mediante slots orientados o colocación SAT secuencial y conserva escala `1.0`.
La evidencia 3D solo es aceptable con `pybullet_sqp_exact`, escala `1.0` o
`0.999`, y valores exactamente cero para contactos partícula-partícula,
contactos de pared, suma de penetraciones al cuadrado y penetración máxima.
Los auditores contrastan además la política, el indicador de ejecución y la
procedencia condicional del worker SQP; no convierten una etapa omitida en una
etapa supuestamente ejecutada.

La referencia `external_campaign_3d_w100_randomized_v2` se mantiene fuera de
las rutas escribibles. Su inventario SHA-256 y su caracterización se guardan,
sin modificar la campaña, bajo `output/packing_research/reference_v2/`. La
herramienta `scripts/characterize_irregular_campaign.py` exige exactamente 72
casos por dimensión; su modo `pair` cierra si no observa las 144 claves, y el
modo `compare` contrasta v3 3D contra v2 con puertas de identidad, volumen,
contactos y distribución espacial.

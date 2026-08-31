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

El backend productivo acepta únicamente escala lineal 1.0 o el fallback uniforme
0.999 después de agotar escala completa. En ambos casos las métricas terminales
de contacto y penetración deben ser exactamente cero y la validación SAT
independiente debe ser válida.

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

Este cambio altera deliberadamente las geometrías obtenidas con semillas
anteriores en los flujos de generación directa. Para reproducir evidencia
histórica debe usarse el commit y la configuración originales; no debe mezclarse
con la autorización o la salida de la campaña irregular nueva.

## Pareja de campañas 2D/3D

Las configuraciones irregulares comparten semilla maestra, materiales,
granulometrías, escenarios, réplicas, fracciones CA1–CA4 y contrato de forma. La
expansión produce los mismos 72 identificadores y semillas en cada dimensión.
La evidencia 3D solo es aceptable con `pybullet_sqp_exact`, escala `1.0` o
`0.999`, y valores exactamente cero para contactos partícula-partícula,
contactos de pared, suma de penetraciones al cuadrado y penetración máxima.

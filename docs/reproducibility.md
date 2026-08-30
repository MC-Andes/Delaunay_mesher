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

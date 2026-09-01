# Changelog

Los cambios notables se documentan aquí siguiendo
[Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/) y
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Archivos comunitarios, citación, documentación MkDocs y metadatos de paquete.
- CI para lint, pruebas con cobertura mínima de 70 % y documentación estricta.
- Plantillas de issues y Pull Requests, CODEOWNERS y Dependabot.
- Campañas emparejadas de 72 casos 2D y 72 casos 3D con idénticos IDs, semillas,
  granulometrías, fracciones objetivo y contrato de grano irregular.
- Métricas auditables de irregularidad local, separación de caras/aristas y
  ruptura radial de simetría, junto con autorización y launcher 3D aislados.

### Changed

- El README declara gobernanza, soporte, licencia y excepciones técnicas.
- Se actualiza pytest a 9.0.3 para corregir CVE-2025-71176.
- La generación directa produce exclusivamente polígonos y poliedros convexos
  irregulares de 5–10 lados/caras; las semillas históricas generan geometrías
  distintas y deben reproducirse desde su commit original.
- El backend 3D acepta directamente la inicialización certificada a escala
  `1.0` y no la degrada mediante una dinámica innecesaria. El portafolio `/7`
  ejecuta una sola pasada `deterministic_global_layers_maxrect` y sólo ante
  `global_layers_maxrect_exhausted` congela las capas inferiores, revierte la
  capa terminal completa y ejecuta una sola continuación residual exacta. El
  espacio libre se reconstruye en el orden determinista original, restando los
  slots congelados y podando cajas menores que el mínimo residual por eje;
  nunca se reinicia MEB desde cero. Registra por separado
  `pybullet_worker_executed=false`,
  `sqp_worker_executed=false`, el cortocircuito `already_separated` y versiones
  ejecutadas nulas. Sella la capa revertida, el digest y los conteos congelado,
  revertido y residual. La identidad observable pasa a `pybullet_sqp_exact/7`
  y exige autorizaciones nuevas, sin alterar evidencia histórica.
- `/6` queda como historia de campaña fallida: sus siete canarios pasaron, pero
  la campaña 3D se detuvo en el caso 59, `CA4_A1_G4_R02`, porque el reinicio MEB
  desde cero agotó 1.426/1.678 partículas. `/7` pasó los 27/27 casos observados
  que agotaban capas; la matriz está sellada por SHA-256
  `f30d1f40f499aad0b48c6cbc9813bd2ff09bfb94c3f1d5e1e3c8d5815990996f`.
- La puerta progresiva 3D incorpora `CA4_A1_G4_R02` y `CA4_A3_G2_R02`, para un
  total de nueve canarios; el launcher conserva el lock global del host.

### Removed

- Construcción prismática y plantillas angulares regulares del generador directo.

### Breaking changes

- Ya no existe una ruta de generación directa regular/prismática. Las nuevas
  campañas deben declarar y superar los umbrales de irregularidad; resultados
  anteriores no pueden reautorizarse ni mezclarse con la salida irregular.

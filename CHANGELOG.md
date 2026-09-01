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
  `1.0` y no la degrada mediante una dinámica innecesaria. La estrategia
  `deterministic_maximal_empty_boxes_3d` mantiene una representación global de
  cajas vacías solapantes, resta cada slot de todas las cajas intersectadas y
  elimina planos de corte irreversibles. La ruta productiva ya no ejecuta
  capas/MaxRects, particiones guillotina, reinicios ni crecimiento SAT como
  fallback. Registra por separado `pybullet_worker_executed=false`,
  `sqp_worker_executed=false`, el cortocircuito `already_separated` y versiones
  ejecutadas nulas. La identidad observable pasa a `pybullet_sqp_exact/5` y
  exige autorizaciones nuevas, sin alterar evidencia histórica.
- La puerta progresiva 3D incorpora `CA4_A2_G1_R01` y el launcher usa un lock
  global del host para impedir campañas duplicadas desde checkouts distintos.

### Removed

- Construcción prismática y plantillas angulares regulares del generador directo.

### Breaking changes

- Ya no existe una ruta de generación directa regular/prismática. Las nuevas
  campañas deben declarar y superar los umbrales de irregularidad; resultados
  anteriores no pueden reautorizarse ni mezclarse con la salida irregular.

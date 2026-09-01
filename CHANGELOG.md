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
  `1.0` y no la degrada mediante una dinámica innecesaria. El portafolio `/6`
  ejecuta una sola pasada `deterministic_global_layers_maxrect` y sólo ante
  `global_layers_maxrect_exhausted` una sola pasada
  `deterministic_maximal_empty_boxes_3d`. MEB mantiene cajas vacías solapantes,
  resta cada slot de todas las cajas intersectadas y evita planos de corte
  irreversibles. La ruta productiva no contiene partición guillotina, reinicios
  ni crecimiento SAT como fallback. Registra por separado
  `pybullet_worker_executed=false`,
  `sqp_worker_executed=false`, el cortocircuito `already_separated` y versiones
  ejecutadas nulas. Sella el orden, ganador, número de intentos y fallo previo
  de capas cuando corresponde. La identidad observable pasa a
  `pybullet_sqp_exact/6` y exige autorizaciones nuevas, sin alterar evidencia
  histórica. `/5` queda identificado como historia de puerta fallida: MEB único
  resolvía G1, pero aumentaba innecesariamente el costo de los casos que capas
  ya certificaba.
- El portafolio `/6` aprobó los siete canarios, incluido `CA4_A2_G1_R01`; capas
  resolvió cinco y MEB dos, sin ejecutar guillotina. La evidencia causal
  `pure_layers_then_meb_seven_canaries_v1.json` está sellada por SHA-256
  `65800168bcbf37b5ff443a122727eb640b61ed6c5c65e631eb8c4471bb82ab8f`.
- La puerta progresiva 3D incorpora `CA4_A2_G1_R01` y el launcher usa un lock
  global del host para impedir campañas duplicadas desde checkouts distintos.

### Removed

- Construcción prismática y plantillas angulares regulares del generador directo.

### Breaking changes

- Ya no existe una ruta de generación directa regular/prismática. Las nuevas
  campañas deben declarar y superar los umbrales de irregularidad; resultados
  anteriores no pueden reautorizarse ni mezclarse con la salida irregular.

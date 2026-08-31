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
- El perfil 3D irregular opta por probar la semejanza uniforme `0.999` antes del
  SQP prolongado y conserva procedencia explícita cuando el worker SQP no se
  ejecuta mediante `sqp_worker_executed`, incluido el cortocircuito histórico
  `already_separated`. El valor predeterminado histórico sigue siendo `full_scale_first`;
  la identidad observable del backend pasa a `pybullet_sqp_exact/2` y exige una
  autorización nueva, sin alterar evidencia histórica.

### Removed

- Construcción prismática y plantillas angulares regulares del generador directo.

### Breaking changes

- Ya no existe una ruta de generación directa regular/prismática. Las nuevas
  campañas deben declarar y superar los umbrales de irregularidad; resultados
  anteriores no pueden reautorizarse ni mezclarse con la salida irregular.

# Delaunay Mesher

`Delaunay_mesher` genera geometrías y mallas reproducibles de agregados
convexos dentro de una matriz continua para mecánica computacional. Incluye
flujos 2D y 3D, exportación TXT, validación geométrica independiente y campañas
paramétricas auditables.

## Componentes

- `external_postprocess`: generación, empaquetamiento, topología, exportación y
  validación de campañas.
- `neper_delaunay.py`: teselaciones, geometría Gmsh y mallado opcional.
- `particle_*.py`: modelo partícula-matriz, contenedores y validadores.
- `examples/`: configuraciones y granulometrías reproducibles.

Consulta el [README del repositorio](https://github.com/MC-Andes/Delaunay_mesher#readme)
para instalación, comandos y formatos exportados.

## Alcance

El proyecto prepara geometría y conectividad para simulación. No reemplaza un
solver constitutivo o de elementos finitos y no garantiza que una discretización
sea adecuada para un modelo mecánico particular. Las unidades, materiales,
tolerancias y criterios de aceptación deben revisarse para cada estudio.

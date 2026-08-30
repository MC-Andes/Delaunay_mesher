# Desarrollo

## Flujo

Todo cambio entra por Pull Request desde una rama corta y usa Conventional
Commits. Consulta [`CONTRIBUTING.md`](https://github.com/MC-Andes/Delaunay_mesher/blob/main/CONTRIBUTING.md) y las
[normas de MC-Andes](https://github.com/MC-Andes/standards).

## Calidad

La CI exige:

- Ruff sobre errores críticos de sintaxis y nombres;
- pruebas en Python 3.11 y 3.12;
- cobertura global mínima de 70 %;
- Markdown válido y build estricto de MkDocs.

El núcleo precede a la plantilla organizacional y contiene deuda de formato y
tipado estático. Un cambio masivo invalidaría los hashes de la campaña validada;
por ello, la excepción aprobable es incremental: cada PR nuevo mantiene los
checks actuales y puede ampliar el perfil de Ruff o el alcance de mypy sin
mezclar esa migración con cambios numéricos.

## Compatibilidad de Python

La distribución declara Python 3.11–3.12 porque es el rango cubierto por CI y
por las dependencias fijadas de campaña. Python 3.13 se añadirá únicamente tras
validar el stack científico y actualizar la evidencia mediante un PR separado.

## Dependencias externas

Neper, Gmsh, PyBullet y OSQP conservan sus propias licencias y se instalan o
ejecutan como dependencias externas. Los entornos compilados y los artefactos
generados no se incorporan al repositorio.

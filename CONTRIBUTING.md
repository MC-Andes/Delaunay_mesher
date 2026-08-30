# Contribuir

Gracias por contribuir a `Delaunay_mesher`. Este repositorio sigue la
[guía de MC-Andes](https://github.com/MC-Andes/standards/blob/main/CONTRIBUTING.md).

## Flujo de trabajo

1. Abre un issue o toma uno existente y acuerda el alcance de cambios grandes.
2. Crea una rama corta desde `main`: `feat/...`, `fix/...`, `docs/...` o
   `chore/...`.
3. Implementa el cambio con sus pruebas y documentación.
4. Usa Conventional Commits.
5. Abre un Pull Request con la plantilla, enlaza el issue y espera la revisión.

No se permite push directo a `main`. El autor no aprueba su propio cambio.

## Preparar el entorno

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev,docs]"
```

La campaña productiva conserva dependencias exactas en `requirements.txt`.
No actualices ese archivo, los workers aislados ni la configuración productiva
sin un issue, un plan de migración de evidencia y aprobación de maintainers.

## Comprobaciones locales

```bash
ruff check .
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider \
  --cov=external_postprocess \
  --cov=neper_delaunay --cov=neper_topology \
  --cov=particle_container_solver --cov=particle_geometry \
  --cov=particle_model --cov=particle_pipeline --cov=particle_validation \
  --cov-report=term --cov-fail-under=70
mkdocs build --strict
```

## Definition of Done

- [ ] Las pruebas cubren el comportamiento modificado y pasan.
- [ ] Ruff y los demás checks de CI están en verde.
- [ ] La documentación y los ejemplos están actualizados.
- [ ] `CHANGELOG.md` está actualizado si el cambio afecta usuarios.
- [ ] No se añadieron secretos, datos sensibles o artefactos generados.
- [ ] Las tolerancias, unidades y supuestos numéricos están documentados.
- [ ] El Pull Request tiene al menos una aprobación y conversaciones resueltas.

## Resultados y reproducibilidad

No edites resultados para convertir un caso fallido en válido. Los cambios al
solver deben conservar la validación independiente y acompañarse de evidencia
en salidas no versionadas. Los artefactos de campaña, entornos y dependencias
compiladas permanecen fuera de Git.

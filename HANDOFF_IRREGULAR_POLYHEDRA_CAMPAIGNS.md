# Relevo técnico: campañas emparejadas de poliedros irregulares 2D y 3D

> **Actualización 2026-09-01:** las secciones históricas inferiores describen
> evidencia anterior y no autorizan una campaña nueva. El trabajo local actual
> incorpora subsemillas por `particle_id`, diversidad por huella, validación de
> orientación/aspecto con cierre seguro, una puerta real de 1.000 formas, siete
> casos progresivos 3D y seis 2D, comparación v2–v3 e inicializadores que
> exigen cero contactos. El alcance vigente es **144 casos: 72 2D + 72 3D**.
> Las salidas oficiales son `output/external_campaign_2d_randomized_v3_irregular`
> y `output/external_campaign_3d_w100_randomized_v3_irregular`; la referencia
> `external_campaign_3d_w100_randomized_v2` tiene inventario externo SHA-256
> `25fb6d36...434e7b` y permanece intacta. Las nuevas puertas todavía deben
> ejecutarse en `solarlivinglabx` (acceso SSH `100.94.81.38`, identidad
> Tailscale efectiva y sellada `100.94.81.39`) con
> `IRREGULAR_REMOTE_EXECUTION=1 scripts/run_irregular_progressive_gates_3d.sh`
> y `IRREGULAR_2D_REMOTE_EXECUTION=1 scripts/run_irregular_progressive_gates_2d.sh`.
> Hasta que ambas geometrías, los trece canarios y las dos autorizaciones pasen,
> las puertas permanecen cerradas y no se deben iniciar las campañas completas.
>
> **Cierre causal posterior:** el costo extremo no se resolvió tanteando escalas
> ni pasos. `/4` eliminó el SQP patológico con capas/MaxRects, pero la campaña
> completa reveló un segundo contraejemplo en `CA4_A2_G1_R01`: falló en el rango
> 287 aunque las AABB mínimas pendientes sumaban solo 14.903 mm³ y quedaban
> 247.315 mm³ libres, una razón de 16,595. La causa era fragmentación, no falta
> de volumen ni costo SAT. `/5`, que usaba MEB como ruta única, queda preservado
> como historia de puerta fallida y no autoriza campañas. El backend vigente
> `pybullet_sqp_exact/6` ejecuta exactamente una pasada
> `deterministic_global_layers_maxrect` y, sólo ante su agotamiento estructural
> certificado, exactamente una pasada `deterministic_maximal_empty_boxes_3d`.
> No contiene guillotina, reinicios, PyBullet ni SQP como rescate. El prototipo
> y la integración Python 3.12
> completaron `CA4_A2_G1_R01` (721/721) y `CA4_A3_G4_R03` (1.678/1.678), con
> todas las parejas AABB/SAT válidas, escala 1,0 y cuatro métricas cero; la
> prueba integrada conjunta tardó 88,18 s y usó como máximo unos 102 MB. La
> matriz independiente de siete canarios aprobó 7/7 con repeticiones
> deterministas; artefacto
> `/home/useche/delaunay_scratch/meb_policy_matrix_20260901T_new/portfolio_matrix.json`,
> SHA-256 `3290fe703f08493509d9de5a0b4eed5a4a232c8bb0ff75f5d067f3c12e4ede97`.
> El reporte causal del portafolio es
> `/home/useche/delaunay_scratch/ca4_a2_g4_r01_meb_causal_20260901/pure_layers_then_meb_seven_canaries_v1.json`,
> SHA-256 `65800168bcbf37b5ff443a122727eb640b61ed6c5c65e631eb8c4471bb82ab8f`.
> Las evidencias `/4` y `/5` fallidas se preservan como diagnóstico; las nuevas
> puertas y autorizaciones `/6` deben emitirse antes de las 144 campañas.

**Fecha de corte:** 2026-08-31, zona horaria America/Bogota  
**Estado del trabajo:** diagnóstico e implementación cerrados; no hay campaña oficial activa  
**Repositorio local:** `/Users/nuseche/Desktop/Delaunay_mesher`  
**Repositorio remoto aislado de ejecución:** `useche@100.94.81.38:/home/useche/Delaunay_mesher_irregular_dev`
**Repositorio histórico que no debe tocarse:** `useche@100.94.81.38:/home/useche/Delaunay_mesher_3d_campaign`

## 1. Objetivo vigente y criterios no negociables

El usuario quiere generar **exclusivamente polígonos y poliedros convexos
irregulares**. No desea un modo regular, prismático ni una selección de estilos.
Las campañas 2D y 3D deben compartir los mismos identificadores de caso,
semillas, materiales, granulometrías, escenarios, réplicas y fracciones objetivo.
Cada dimensión tiene 72 casos.

El contrato geométrico actual exige:

- entre 5 y 10 lados en 2D o caras en 3D;
- `radial_jitter = 0.28`;
- índice de irregularidad mínimo `0.12`;
- separación angular mínima `4°` frente a paralelismo;
- ruptura radial de simetría mínima `0.002`;
- en 3D, la separación angular se calcula tanto entre normales de caras como
  entre direcciones de aristas y se conserva el mínimo;
- rechazo del grano si no supera el contrato después de 256 intentos; no existe
  un reemplazo regular de emergencia.

Para 3D, un resultado solo es aceptable si:

- usa el backend `pybullet_sqp_exact`;
- usa escala uniforme final exactamente `1.0` o `0.999`;
- `contact_count = 0`;
- `wall_contact_count = 0`;
- `sum_delta_squared = 0`;
- `maximum_penetration = 0`;
- aprueba la validación SAT independiente de todos los pares;
- preserva identidad, pose, facetas y semejanza uniforme de cada partícula.

El usuario relajó la exigencia de escala completa: `0.999` es suficiente, pero
**no se permite ningún contacto dentro de esa escala**. No se deben relajar las
tolerancias geométricas ni aceptar penetraciones pequeñas.

Regla operacional vigente: **no ejecutar ni reanudar los 72 casos hasta que la
Puerta A irregular haya aprobado**. Tampoco se deben regenerar, sobrescribir ni
mezclar los resultados históricos ya validados.

## 2. Estado de procesos al detener el trabajo

La última comprobación remota dio:

```text
Estado irregular: detenida o finalizada
Casos irregulares registrados: 0/72
```

No quedó un proceso de `external_postprocess`, del launcher irregular ni de los
canarios. El único PID que apareció en `pgrep` correspondía a la propia consulta
SSH. La automatización `supervisar-campa-a-3d` ya no existe en la aplicación; el
intento de pausarla devolvió que había sido eliminada previamente.

Por lo tanto, el siguiente agente no debe asumir que hay trabajo en segundo
plano. Antes de cualquier acción, debe volver a comprobar:

```bash
ssh useche@100.94.81.38 \
  'cd /home/useche/Delaunay_mesher_irregular_dev && \
   scripts/run_irregular_campaign_3d_server.sh status'
```

## 3. Estado Git y gobernanza MC-Andes

La rama de trabajo es:

```text
feat/irregular-grain-campaigns
```

Su `HEAD` confirmado, tanto local como en `origin`, es:

```text
9ed11987653f6554cddb994d9dae289debaa3d48
```

Commits funcionales ya publicados:

```text
9ed1198 feat!: enforce exclusively irregular grains
f579782 feat: generate irregular paired 2d and 3d campaigns
```

La rama está apilada sobre `chore/mc-andes-compliance`, no directamente sobre el
`main` actual. El issue de alcance es
[#4](https://github.com/MC-Andes/Delaunay_mesher/issues/4). Todavía **no existe
un Pull Request de la funcionalidad irregular**.

El PR de cumplimiento organizacional es
[#2](https://github.com/MC-Andes/Delaunay_mesher/pull/2). Al corte estaba abierto,
con lint, pruebas Python 3.11/3.12, documentación y CodeQL en verde. Aún requiere
aprobación independiente; el autor no puede aprobar su propio cambio.

Normas aplicables de `CONTRIBUTING.md`:

- no hacer push directo a `main`;
- enlazar un issue y usar una rama corta;
- usar Conventional Commits;
- incluir pruebas, documentación y `CHANGELOG.md` cuando corresponda;
- exigir CI en verde y al menos una aprobación independiente;
- no versionar artefactos generados, dependencias compiladas ni secretos;
- no editar resultados para transformar un fallo en éxito;
- no cambiar `requirements.txt`, workers o configuración productiva sin el
  correspondiente plan de migración de evidencia y aprobación.

La estrategia de integración recomendada es abrir inicialmente el PR irregular
con base `chore/mc-andes-compliance`. Cuando el PR #2 se integre, rebasar o
actualizar la rama sobre `main`, cambiar la base del PR y volver a ejecutar CI.

## 4. Implementación terminada y publicada

Los dos commits publicados incorporan lo siguiente:

1. Generación exclusivamente irregular en 2D y 3D, sin parámetro de estilo,
   modo regular ni fallback prismático.
2. Configuraciones emparejadas:
   - `examples/external_campaign_irregular_2d.json`;
   - `examples/external_campaign_irregular_3d_w100.json`;
   - `examples/external_campaign_irregular_3d_w100_pybullet_sqp_exact.json`.
3. Expansión de 72 casos por dimensión con los mismos IDs y semillas.
4. Métricas y validación de irregularidad, separación angular de caras/aristas
   y ruptura radial de simetría.
5. Auditor emparejado `scripts/audit_irregular_campaign_pair.py`.
6. Perfil de autorización separado en
   `external_postprocess/irregular_gate_e_authorization.py`.
7. Identidad inmutable de campaña en
   `external_postprocess/irregular_campaign.py`.
8. Launcher separado `scripts/run_irregular_campaign_3d_server.sh`.
9. Protección de salidas históricas y de la salida oficial irregular.
10. Validación de fracción realizada frente a la fracción CA solicitada dentro
    de `sampling_tolerance`, no frente a sí misma.
11. Auditorías reforzadas contra JSON no finito, claves duplicadas, hashes
    incoherentes, escalas no autorizadas y métricas terminales no nulas.
12. Documentación y changelog del cambio incompatible a granos exclusivamente
    irregulares.

Hashes publicados antes del parche local inconcluso:

```text
2D:       42908e2aebb9f710171cd8ea94c5d7630635ac91ca4b432b9b2f32fc97ba24ef
3D base:  dec827df319239e246e548b4444a713d7cef55608f9bc7d7e709b46ffd4aae25
3D exact: 4e8a83652271b789a6f336d810c0ff47ba4d819f45a785480ec6f262c5ac5e8e
```

El último conjunto completo de verificaciones, ejecutado antes del parche
inconcluso descrito en la sección 7, produjo:

```text
pytest sin caché: 607 passed, 18 skipped
pytest con cobertura: 606 passed, 18 skipped; cobertura 78.38 %
ruff check .: correcto
mkdocs build --strict: correcto
compileall y comprobaciones del diff: correctos
```

Estos resultados validan el commit `9ed1198`; **no validan los cambios locales
actuales**.

## 5. Evidencia de Puerta A disponible

### 5.1 Canario representativo aprobado en el commit publicado

Ruta remota:

```text
/home/useche/Delaunay_mesher_irregular_dev/output/packing_research/irregular/
gate_a/authorization_canaries/CA2_A2_G1_R01_run01
```

Resultado:

```text
case_id: CA2_A2_G1_R01
status: ok
seed: 9688007652709065912
particle_count: 480
requested_aggregate_fraction: 0.4
realized_aggregate_fraction: 0.4127249234748935
placement_backend: pybullet_sqp_exact
final_uniform_scale: 1.0
contact_count: 0
wall_contact_count: 0
sum_delta_squared: 0.0
maximum_penetration: 0.0
```

Métricas geométricas observadas:

```text
caras: 5–10
irregularidad mínima: 0.20518502824621707
separación angular mínima combinada: 4.02214694882789°
ruptura radial mínima: 0.0020288230858675643
```

Este canario es válido para `9ed1198`, pero dejará de ser evidencia autorizable
cuando cambien el código o el hash de configuración. Debe conservarse como
evidencia histórica y repetirse desde cero después de cerrar el parche nuevo.

### 5.2 Canario extremo no terminado

Caso:

```text
CA4_A3_G4_R03_run01
```

Fue detenido después de aproximadamente 2 h 14 min porque el flujo agotaba el
SQP a escala `1.0` antes de probar `0.999`. No se declaró válido ni se incorporó
a la raíz final de autorización.

Datos diagnósticos:

- 1 678 partículas;
- generación de formas: aproximadamente 2 min 40 s;
- PyBullet: aproximadamente 9 min;
- QP observados: 15 863–15 951 variables y 21 658–21 834 restricciones;
- filas de contacto: 3 503–4 195;
- restricciones guard: 1 688–2 180;
- el flujo continuaba creando subproblemas de `optimization_finish_worker.py`;
- el acabado exacto puede usar 128 barridos y hasta 10 ciclos alternados antes
  de llegar al fallback `0.999`.

La salida incompleta fue movida, no eliminada, a:

```text
/home/useche/Delaunay_mesher_irregular_dev/output/packing_research/irregular/
gate_a/CA4_A3_G4_R03_runtime_diagnostic_20260831
```

También hay canarios anteriores a los últimos endurecimientos bajo:

```text
output/packing_research/irregular/gate_a/cli_canaries
```

No deben confundirse con la lista blanca final de autorización.

## 6. Estado del servidor de ejecución

El checkout remoto de desarrollo está limpio en `9ed1198`:

```text
/home/useche/Delaunay_mesher_irregular_dev
```

Intérprete controlador empleado:

```text
/home/useche/Delaunay_mesher_3d_campaign/.venv/bin/python
```

Workers aislados configurados:

```text
PyBullet: /home/useche/.venvs/delaunay-pybullet/bin/python
SQP/OSQP: /home/useche/.venvs/delaunay-sqp/bin/python
```

La salida oficial irregular aún no existe o no contiene casos:

```text
output/external_campaign_irregular_3d_w100
0/72 casos registrados
```

El checkout histórico
`/home/useche/Delaunay_mesher_3d_campaign` contiene evidencia de otra campaña y
no debe usarse como árbol de desarrollo ni modificarse. Solo se reutilizó su
intérprete controlador.

## 7. Parche local inconcluso: no está probado ni publicado

Al detener el trabajo quedaron cinco archivos modificados y este documento
nuevo. No hay commit para el parche. El servidor remoto no contiene estos
cambios.

Archivos modificados:

```text
M examples/external_campaign_irregular_3d_w100_pybullet_sqp_exact.json
M external_postprocess/packing/pybullet_sqp_exact.py
M external_postprocess/packing/sqp_exact_finish.py
M tests/test_pybullet_sqp_exact.py
M tests/test_sqp_exact_finish.py
```

Intención del parche:

- añadir la política `terminal_scale_policy`;
- conservar como valor predeterminado histórico `full_scale_first`;
- configurar únicamente la campaña irregular con
  `prefer_relaxed_0.999`;
- después de PyBullet, aplicar una vez la semejanza uniforme `0.999`;
- si la escala obtiene métricas terminales exactamente nulas, SAT independiente
  válido y auditoría de semejanza válida, aceptarla sin ejecutar el SQP largo;
- si falla, continuar con el flujo SQP/exacto histórico completo;
- registrar `full_scale_solver_attempted`, `terminal_scale_policy` y el orden
  del intento en la evidencia;
- añadir pruebas unitarias para el éxito temprano, el fallback al flujo completo
  y el comportamiento histórico predeterminado.

Hash actual de la configuración 3D exacta después de la edición local:

```text
15352354c70f7faff7b54a968209bdd2669a325f1c399789f7a54a335c2e9519
```

Este hash **todavía no está actualizado** en
`external_postprocess/irregular_campaign.py`, que conserva
`4e8a8365...`. Por ello la autorización y el auditor deben fallar de forma
segura en el estado actual.

### Riesgos que el siguiente agente debe resolver antes de aceptar el parche

1. No se ha ejecutado ninguna prueba tras editar los cinco archivos.
2. La ruta temprana no ejecuta el worker SQP. En consecuencia, el informe actual
   deja `sqp_worker_python`, `sqp_worker_executable` y `sqp_numpy` en `None`.
   `external_postprocess/irregular_gate_e_authorization.py` actualmente compara
   siempre esos campos con el sondeo activo y rechazará el canario. Se debe
   corregir la semántica de procedencia de forma explícita, sin fingir que el
   worker SQP fue ejecutado.
3. La solución recomendada es que la autorización distinga una ruta
   `full_scale_solver_attempted = false`: exigir en ese caso que el informe SQP
   sea `None`, que la política sea `prefer_relaxed_0.999`, que la escala sea
   `0.999`, que la evidencia completa de relajación sea válida y que los campos
   de versión SQP ejecutada sean `None`. El sondeo activo de autorización debe
   seguir ligando el worker SQP configurado por si algún caso necesita el
   fallback completo.
4. Deben agregarse pruebas negativas de autorización: no aceptar una ruta
   supuestamente temprana si falta SAT, la auditoría de escala, las cuatro
   métricas cero, el indicador de no ejecución o la política exacta.
5. Revisar consumidores que asuman que `report["sqp"]` siempre es un mapeo,
   especialmente la extracción de versiones, resúmenes de Puerta C/D/E y los
   auditores de campaña.
6. Actualizar el hash sellado solo después de cerrar todos los cambios de código
   y configuración. Cada cambio posterior en la configuración vuelve a
   invalidarlo.
7. Actualizar README, `docs/reproducibility.md` y `CHANGELOG.md` para explicar
   que el orden temprano es optativo y exclusivo del perfil irregular.
8. Considerar incrementar `BACKEND_ALGORITHM_VERSION`; el orden del algoritmo
   observable cambia para el nuevo perfil, aunque el comportamiento histórico
   predeterminado se conserve.

El parche local debe inspeccionarse con:

```bash
cd /Users/nuseche/Desktop/Delaunay_mesher
git status --short --branch
git diff --check
git diff
```

No se debe descartar el parche de forma automática. Si el nuevo agente concluye
que el diseño debe cambiar, primero debe preservar o revertir selectivamente
solo estos cambios, nunca usar `git reset --hard` ni tocar trabajo ajeno.

## 8. Secuencia recomendada para retomar

### Fase 1: cerrar el parche temprano `0.999`

1. Confirmar que la campaña remota sigue detenida.
2. Inspeccionar el diff local y completar la procedencia descrita en la sección
   7.
3. Ejecutar primero las pruebas focalizadas:

   ```bash
   python -m pytest -q -p no:cacheprovider \
     tests/test_sqp_exact_finish.py \
     tests/test_pybullet_sqp_exact.py \
     tests/test_irregular_gate_e_authorization.py \
     tests/test_irregular_campaign_pair.py \
     tests/test_production_backend_config_cli.py
   ```

4. Ejecutar pruebas negativas adicionales y revisar el informe producido por
   una población pequeña real, no solo mocks.
5. Actualizar el hash final de
   `examples/external_campaign_irregular_3d_w100_pybullet_sqp_exact.json` en
   `external_postprocess/irregular_campaign.py` y en cualquier prueba que lo
   replique.
6. Actualizar documentación y changelog.
7. Ejecutar la suite de MC-Andes:

   ```bash
   ruff check .
   PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider \
     --cov=external_postprocess \
     --cov=neper_delaunay --cov=neper_topology \
     --cov=particle_container_solver --cov=particle_geometry \
     --cov=particle_model --cov=particle_pipeline --cov=particle_validation \
     --cov-report=term --cov-fail-under=70
   mkdocs build --strict
   git diff --check
   ```

8. Crear un commit Conventional Commit separado, por ejemplo
   `perf: try approved irregular scale before prolonged SQP`, y publicarlo en la
   rama de feature. No modificar `requirements.txt` ni los perfiles históricos.

### Fase 2: invalidar limpiamente evidencia antigua y repetir Puerta A

1. Sincronizar únicamente el checkout remoto de desarrollo con el nuevo commit.
2. Mover el canario representativo anterior fuera de
   `authorization_canaries`; conservarlo bajo un nombre de diagnóstico que
   indique el commit `9ed1198`. No borrarlo.
3. Verificar que la raíz final de autorización esté vacía antes de repetir.
4. Ejecutar desde cero, con el intérprete controlador indicado, exactamente:

   ```text
   CA2_A2_G1_R01_run01
   CA4_A3_G4_R03_run01
   ```

5. Para cada canario exigir:
   - `status=ok`;
   - backend `pybullet_sqp_exact`;
   - escala exacta `1.0` o `0.999`;
   - cuatro métricas terminales iguales a cero;
   - SAT independiente y preservación geométrica válidos;
   - 5–10 caras y todos los umbrales de irregularidad aprobados;
   - fracción realizada dentro de `sampling_tolerance` frente a la CA pedida;
   - hashes de `completion_record.json` íntegros.
6. Medir el tiempo del caso extremo. La política temprana solo resuelve el
   cuello de botella si `0.999` queda libre de contactos después de PyBullet. Si
   no queda libre, no se puede declarar éxito: hay que diagnosticar el fallback
   sin abrir la campaña de 72.

### Fase 3: emitir y validar la autorización irregular

Solo con los dos canarios nuevos aprobados y la raíz de autorización conteniendo
exactamente esos dos directorios:

```bash
/home/useche/Delaunay_mesher_3d_campaign/.venv/bin/python \
  -m external_postprocess.irregular_gate_e_authorization
```

La autorización debe quedar en:

```text
output/packing_research/irregular/gate_e/gate_e_authorization.json
```

Debe quedar ligada al hash de la configuración, bundle de código, launcher,
ambos canarios y sondeo de los workers aislados. Validarla de nuevo en modo de
solo lectura antes de cualquier campaña.

### Fase 4: revisión MC-Andes

1. Abrir el PR de la feature enlazando `Refs #4` o `Closes #4` según corresponda.
2. Usar inicialmente como base `chore/mc-andes-compliance` mientras #2 siga
   abierto.
3. Esperar CI completo y aprobación independiente.
4. Después de integrar #2, rebasar/actualizar contra `main`, cambiar la base y
   repetir CI.
5. No aprobar el propio PR ni hacer push directo a `main`.

### Fase 5: campañas completas, únicamente después de Puerta A y autorización

Campaña 3D:

```bash
bash scripts/run_irregular_campaign_3d_server.sh start
bash scripts/run_irregular_campaign_3d_server.sh status
```

Campaña 2D, en una salida nueva y separada:

```bash
python -m external_postprocess.cli generate-campaign \
  --config examples/external_campaign_irregular_2d.json \
  --outdir output/external_campaign_irregular_2d \
  --resume --continue-on-error --no-previews
```

No ejecutar ambas en un mismo directorio. No usar `--overwrite`. Registrar cada
incremento y detenerse ante un fallo para diagnosticarlo sin regenerar casos ya
válidos.

### Fase 6: auditoría final emparejada

Exigir exactamente 72/72 válidos y 0 fallidos en cada dimensión, luego ejecutar:

```bash
python scripts/audit_irregular_campaign_pair.py \
  --config-2d examples/external_campaign_irregular_2d.json \
  --config-3d examples/external_campaign_irregular_3d_w100_pybullet_sqp_exact.json \
  --campaign-2d output/external_campaign_irregular_2d \
  --campaign-3d output/external_campaign_irregular_3d_w100 \
  --output output/packing_research/irregular/campaign_pair_final_audit.json
```

Después repetir la suite completa, actualizar la documentación de resultados y
verificar hashes al sincronizar artefactos necesarios. Los resultados generados
no deben añadirse al repositorio Git si las normas actuales los excluyen.

## 9. Condiciones exactas de cierre

El trabajo solo puede declararse terminado cuando se cumplan simultáneamente:

- no existe ningún camino regular/prismático en el generador controlado;
- las pruebas unitarias y de integración cubren el orden temprano `0.999` y el
  fallback histórico;
- Ruff, cobertura, MkDocs y CI están en verde;
- los dos canarios 3D actuales aprueban sobre el mismo commit/configuración;
- la autorización irregular es válida y reproducible;
- existe aprobación independiente conforme a MC-Andes;
- la campaña 2D contiene exactamente 72 casos válidos y 0 fallidos;
- la campaña 3D contiene exactamente 72 casos válidos y 0 fallidos;
- todos los casos 3D tienen cero contactos y cero penetración exactos;
- el auditor emparejado final informa `valid: true`;
- las campañas históricas y sus generadores validados no fueron dañados ni
  regenerados.

Hasta entonces, el estado correcto es **trabajo en curso con Puerta A cerrada**.

# Relevo técnico: campañas emparejadas de poliedros irregulares 2D y 3D

> **Actualización final 2026-09-01:** las secciones históricas inferiores no
> autorizan ejecuciones nuevas. El alcance vigente de **144 casos: 72 2D + 72
> 3D**, exclusivamente irregulares, quedó técnicamente completado en el snapshot
> aislado `/home/useche/Delaunay_mesher_irregular_144_v9`, commit
> `b6d37179c8ff839f17113600c078067132185e32`. Ambas campañas terminaron 72/72
> válidas y el auditor emparejado informó `valid: true`. En los 72 casos 3D la
> escala fue exactamente 1,0, SAT fue válido y las cuatro métricas terminales
> fueron cero. El único criterio de cierre todavía externo al trabajo técnico es
> la aprobación independiente del PR #5.
>
> **Cierre causal:** la irregularidad aumentó el volumen de las AABB orientadas,
> pero el fallo extremo no era falta de volumen ni costo SAT. Tras capas quedaba
> 12,73 veces el volumen mínimo pendiente y tras MEB 6,18 veces. `/6` descartaba
> 1.559 colocaciones válidas y reiniciaba MEB desde cero; aun así sólo alcanzó
> 1.426/1.678. Conservar todo el prefijo resolvía G4, pero encerraba dos
> partículas en un canario G1. La causa exacta era la fragmentación creada por
> la capa terminal.
>
> El backend local vigente `pybullet_sqp_exact/7` ejecuta capas una vez y, sólo
> ante agotamiento certificado, congela todas las capas inferiores, revierte la
> capa terminal completa, reconstruye exactamente el espacio libre y ejecuta
> una sola continuación residual. No existe MEB desde cero, guillotina, barrido
> de parámetros ni reinicio. La política pasó 27/27 casos donde `/6` agotó capas,
> con escala 1,0, SAT exacto, cero contactos y tiempos de continuación de
> 3,53–31,55 s. Matriz SHA-256
> `f30d1f40f499aad0b48c6cbc9813bd2ff09bfb94c3f1d5e1e3c8d5815990996f`.
> La puerta 3D contiene nueve canarios y la 2D seis. Los cambios `/7`
> invalidaron las autorizaciones `/6`; por eso v9 se creó como snapshot remoto
> limpio y repitió ambas puertas y campañas sin mezclar resultados.
>
> Una caracterización estadística adicional encontró un límite distinto del
> contrato del issue #4: aunque los artefactos geométricos son válidos, las
> posiciones 3D de v9 no satisfacen en conjunto las puertas opcionales de
> uniformidad espacial. El orden por tamaño y el crecimiento de capas desde un
> extremo segregan tamaño y posición. No se relajaron esos umbrales y no se
> incorporó el prototipo de estratificación por esquinas porque aún falla un
> caso representativo y provoca una regresión de factibilidad. Véanse la sección
> 10 y `docs/irregular_packing_complexity.md`.

**Fecha de corte:** 2026-09-01, zona horaria America/Bogota
**Estado del trabajo:** cierre técnico `/7` verificado; pendiente aprobación independiente del PR #5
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

Las condiciones técnicas anteriores están cumplidas por v9. La aprobación
independiente continúa pendiente y no puede ser suplida por el autor ni por un
agente automatizado.

## 10. Cierre técnico `/7` y frontera estadística identificada

### 10.1 Evidencia final inmutable

El snapshot `/home/useche/Delaunay_mesher_irregular_144_v9` ejecutó desde cero
las puertas y las dos campañas sobre el commit
`b6d37179c8ff839f17113600c078067132185e32`:

| Evidencia | Resultado | SHA-256 |
| --- | --- | --- |
| Resumen 2D | 72/72 válidos, 0 fallidos | `b4d56fa5fda95a81e227b7a41161be8e7f2b17769161e14e17c24b35338e1a6e` |
| Manifiesto 2D | íntegro | `610af7005f0d4f99decc62c864e1c67d7ff7e2a96f6e93d3cc58b65bd7c51283` |
| Autorización 2D | válida | `ab5b097f69330b65f347d2d6124982678b2f2adcbb719f1146c9374f0a176fc8` |
| Bundle 2D | ligado a autorización | `0f56cc203df279534f621cba6f9804cf594b519ee9f7354d9c5bad474a860189` |
| Resumen 3D | 72/72 válidos, 0 fallidos | `7790a3159729dcd0bda6bab28ee68f0d9ee59d5a1c17114413535f8de2a9027a` |
| Manifiesto 3D | íntegro | `04ab1fe2a4dbf019f8ac1eba42edc238870e2ed63bb531215c279261790b81de` |
| Autorización 3D | válida | `9854338c1b757dcf2e8df25b74a1353d53cc32761f4db6a632f86dcd54d2d509` |
| Bundle 3D | ligado a autorización | `55de876fdaaf96aaae760e75110a2961b040d6442bec8b312afe6cbc355db517` |
| Auditoría emparejada | `valid: true`, 144 casos | `3bc4fae8c299a87e504e8082a2aca29144af5299daeeb718dcb74685beb3817a` |

Los 72 casos 3D terminaron a escala 1,0, sin contactos de partícula o pared,
sin penetración y con SAT e identidad válidos. Cuarenta y cinco casos terminaron
directamente con capas; 27 usaron la única continuación terminal. En esos 27 se
congelaron entre 184 y 1.358 partículas, se revirtieron entre 94 y 201 y el
residual tuvo entre 317 y 862 partículas. La reconstrucción exacta, la
preservación del prefijo y la poda de cajas fueron válidas en todos.

La suite local final produjo `829 passed, 27 skipped`, cobertura `80,10 %`,
Ruff y MkDocs estricto en verde. Las pruebas productivas Python 3.12 aprobaron
9/9 casos en 561,28 s y los cuatro trabajos de CI del PR #5 están en verde.
La referencia histórica v2 no fue modificada; su inventario conserva SHA-256
`25fb6d36c7ddbec186f6b733ceb9e5f25c82accedf704b9667f5aae124434e7b`.

### 10.2 Qué produjo realmente el aumento de dificultad

La forma irregular sí eleva el costo local: aumenta la inflación entre volumen
real y AABB orientada y añade normales de caras y ejes arista×arista a SAT. No
obstante, el salto de segundos a agotamientos/horas fue una propiedad del flujo,
no una explosión inevitable del problema físico. `/6` descartaba el prefijo de
capas y reconstruía desde cero; el caso 59 perdió 1.559 posiciones válidas aun
cuando quedaba 12,73 veces el volumen AABB mínimo pendiente. `/7` conserva el
trabajo certificado, elimina únicamente la barrera de la capa terminal y
reconstruye una vez el residual. Por eso los 27 casos antes agotados terminan en
3,53–31,55 s de continuación sin tantear parámetros.

### 10.3 Uniformidad espacial: diagnóstico, no corrección ficticia

El modo `pair` de `scripts/characterize_irregular_campaign.py` produjo SHA-256
`c43b62044fa1dc76341a102f721992f1b2d03822a0892ba2d289da8c5ac22e2b`.
Los 72 artefactos 3D son geométricamente válidos, pero ninguno satisface todas
las puertas estadísticas espaciales reconstruidas desde TXT. Los fallos por
métrica fueron: eje tamaño–posición 70/72, radial 28/72, Cramér V 59/72,
CV de grilla 21/72, centrado 63/72 y ocupación 0/72. La causa es determinista:
el empaquetador ordena por lado mínimo/volumen y abre capas desde `Y=0`, lo que
asocia tamaños y regiones.

Se descartaron como solución general la permutación rígida de capas, particiones
duras 2×4×2/octantes/columnas, reubicación AABB de partículas y selección
estratificada de esquinas. La última pasó dos de tres casos representativos,
pero dejó Cramér V en `0,23482 > 0,22` en el tercero y volvió infactible un test
real previamente factible. Elegir otra esquina conserva el ajuste inmediato,
pero cambia la fragmentación futura. La investigación se conserva fuera del
producto en `/home/useche/delaunay_scratch/corner_stratification_v9/` y en
`/home/useche/delaunay_scratch/spatial_layer_transform_20260901/`.

Esta propiedad estadística no forma parte de los criterios del issue #4 ni de
las autorizaciones oficiales. Si se incorpora en una campaña posterior, debe
tratarse como un nuevo contrato multiobjetivo: distribución y factibilidad se
deben optimizar conjuntamente, con regresiones exactas de empaque, sin relajar
umbrales y sin alterar v9.

### 10.4 Control científico respecto de v2

La referencia v2 usa `master_seed=20260828`, mientras v9 usa `20260831`; por
tanto, v9 cumple el emparejamiento 2D–3D solicitado, pero no es una comparación
muestra-a-muestra contra v2. Una prueba en memoria confirmó que usar 20260828
reproduce 72/72 semillas y poblaciones canónicas históricas y deja como únicas
diferencias normalizadas `shape_generation` y `placement`. Convertirlo en nuevo
contrato requiere corregir el comparador de manifiestos, regenerar ambas puertas
y repetir las 144 campañas en una salida nueva. No se hizo dentro del issue #4
porque invalidaría evidencia válida y ampliaría el alcance científico.

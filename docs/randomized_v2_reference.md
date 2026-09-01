# Referencia inmutable randomized_v2

La campaña histórica
`output/external_campaign_3d_w100_randomized_v2` se caracterizó sin escribir
dentro de su árbol. Contiene 72/72 casos válidos y 72.066 partículas. Los
artefactos locales de protección son:

- `output/packing_research/reference_v2/campaign_inventory.json`, SHA-256
  `25fb6d36c7ddbec186f6b733ceb9e5f25c82accedf704b9667f5aae124434e7b`;
- `output/packing_research/reference_v2/campaign_characterization.json`,
  SHA-256
  `4a3c3926308274212c5e1e005e23e606b7f4cdb95e6ddb7a75bc341239b3434e`.

El inventario cubre 1.008 archivos de caso, sus directorios y el resumen CSV.
La verificación estricta rechaza archivos faltantes, modificados o adicionales.

## Métricas base

| Métrica | Valor |
| --- | ---: |
| Casos válidos | 72/72 |
| Partículas totales | 72.066 |
| Partículas por caso, mínimo–máximo | 360–1.678 |
| Tiempo por caso, mínimo–media–máximo | 7,32–32,75–70,10 s |
| Error absoluto máximo de fracción | 0,015 |
| Spearman tamaño–eje, máximo | 0,13521 |
| Spearman tamaño–radio, máximo | 0,19596 |
| V de Cramér corregida, máximo | 0,19680 |
| CV volumétrico normalizado de la grilla, máximo | 1,24258 |
| Ocupación mínima de grilla | 1,0 |
| Desviación máxima del centro medio | 0,02876 |

La referencia usa una sola plantilla cuboctaédrica de 14 caras por caso: la
fracción media de huellas únicas es `0,001189`, el paralelismo mínimo es cero y
la ruptura radial mínima es cero. Estas cifras caracterizan la referencia; no
son criterios aceptables para v3 irregular.

La comparación final se ejecuta con:

```bash
python scripts/characterize_irregular_campaign.py compare \
  --baseline output/external_campaign_3d_w100_randomized_v2 \
  --candidate output/external_campaign_3d_w100_randomized_v3_irregular \
  --output output/packing_research/reference_v2/v2_v3_comparison.json
```

El comparador falla ante cambios de identidad o muestra, deriva volumétrica,
contactos no nulos, incumplimiento de las puertas espaciales absolutas o una
regresión relativa superior al margen declarado.

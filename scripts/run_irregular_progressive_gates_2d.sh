#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON_BIN="${CAMPAIGN_PYTHON:-$PROJECT_DIR/.venv/bin/python}"
CONFIG_PATH="$PROJECT_DIR/examples/external_campaign_irregular_2d.json"
GATE_ROOT="$PROJECT_DIR/output/packing_research/irregular_2d"
CANARY_ROOT="$GATE_ROOT/gate_a/authorization_canaries"
GEOMETRY_ROOT="$GATE_ROOT/gate_geometry"
AUTHORIZATION_PATH="$GATE_ROOT/gate_e/gate_e_authorization.json"
OFFICIAL_OUTPUT="$PROJECT_DIR/output/external_campaign_2d_randomized_v3_irregular"
CAMPAIGN_SERVER_IP="100.94.81.39"

CASES=(
  CA1_A2_G1_R01
  CA2_A2_G2_R01
  CA3_A2_G3_R02
  CA4_A1_G1_R02
  CA4_A2_G4_R01
  CA4_A3_G4_R03
)

if [[ "${IRREGULAR_2D_REMOTE_EXECUTION:-}" != "1" ]]; then
  echo "Puertas 2D rechazadas: defina IRREGULAR_2D_REMOTE_EXECUTION=1 solo en el servidor de campaña" >&2
  exit 2
fi
host_ips="$(hostname -I 2>/dev/null)" || {
  echo "Puertas 2D rechazadas: no se pudo verificar la IP del servidor" >&2
  exit 2
}
server_match=0
for host_ip in $host_ips; do
  if [[ "$host_ip" == "$CAMPAIGN_SERVER_IP" ]]; then
    server_match=1
    break
  fi
done
if [[ "$server_match" != "1" ]]; then
  echo "Puertas 2D rechazadas: este host no es $CAMPAIGN_SERVER_IP" >&2
  exit 2
fi
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "No existe el intérprete $PYTHON_BIN" >&2
  exit 2
fi
for path in "$PROJECT_DIR" "$GATE_ROOT" "$CANARY_ROOT" "$GEOMETRY_ROOT" "$AUTHORIZATION_PATH" "$OFFICIAL_OUTPUT"; do
  if [[ -L "$path" ]]; then
    echo "Ruta simbólica 2D rechazada: $path" >&2
    exit 2
  fi
done
if [[ -e "$CANARY_ROOT" ]]; then
  echo "La lista blanca 2D ya existe; consérvela y no la regenere: $CANARY_ROOT" >&2
  exit 2
fi
if [[ -e "$GEOMETRY_ROOT" ]]; then
  echo "La puerta geométrica 2D ya existe; consérvela y no la regenere: $GEOMETRY_ROOT" >&2
  exit 2
fi
if [[ -e "$AUTHORIZATION_PATH" ]]; then
  echo "La autorización 2D ya existe y es inmutable: $AUTHORIZATION_PATH" >&2
  exit 2
fi
if [[ -e "$OFFICIAL_OUTPUT" ]]; then
  echo "La salida oficial 2D debe estar ausente antes de autorizar: $OFFICIAL_OUTPUT" >&2
  exit 2
fi

cd "$PROJECT_DIR"
export MPLBACKEND=Agg
export PYTHONDONTWRITEBYTECODE=1

"$PYTHON_BIN" scripts/run_irregular_geometry_gate_2d.py \
  --count 1000 \
  --seed 20260831 \
  --report "$GEOMETRY_ROOT/geometry_gate_report.json" \
  --montage "$GEOMETRY_ROOT/geometry_gate_montage.png" \
  --montage-count 50

for case_id in "${CASES[@]}"; do
  "$PYTHON_BIN" -m external_postprocess.cli generate-campaign \
    --config "$CONFIG_PATH" \
    --outdir "$CANARY_ROOT/${case_id}_run01" \
    --case "$case_id" \
    --no-previews
done

"$PYTHON_BIN" -m external_postprocess.irregular_gate_2d_authorization \
  --repository-root "$PROJECT_DIR"

echo "Puerta geométrica, seis canarios y autorización irregular 2D aprobados."

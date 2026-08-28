#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON_BIN="${CAMPAIGN_PYTHON:-$PROJECT_DIR/.venv/bin/python}"
CONFIG_PATH="${CAMPAIGN_CONFIG:-$PROJECT_DIR/examples/external_campaign_3d_w100.json}"
OUTPUT_DIR="${CAMPAIGN_OUTDIR:-$PROJECT_DIR/output/external_campaign_3d_w100}"
RUNTIME_DIR="${CAMPAIGN_RUNTIME_DIR:-$PROJECT_DIR/.campaign_runtime}"
PID_FILE="$RUNTIME_DIR/external_campaign_3d.pid"
LOG_FILE="$RUNTIME_DIR/external_campaign_3d.log"

campaign_is_running() {
  [[ -f "$PID_FILE" ]] && kill -0 "$(<"$PID_FILE")" 2>/dev/null
}

run_campaign() {
  if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "No existe el intérprete $PYTHON_BIN" >&2
    echo "Cree .venv e instale requirements.txt antes de iniciar la campaña." >&2
    exit 2
  fi
  mkdir -p "$RUNTIME_DIR" "$OUTPUT_DIR"
  cd "$PROJECT_DIR"
  export MPLBACKEND=Agg
  export PYTHONDONTWRITEBYTECODE=1
  exec "$PYTHON_BIN" -m external_postprocess.cli generate-campaign \
    --config "$CONFIG_PATH" \
    --outdir "$OUTPUT_DIR" \
    --resume \
    --continue-on-error
}

start_campaign() {
  mkdir -p "$RUNTIME_DIR"
  if campaign_is_running; then
    echo "La campaña ya está activa con PID $(<"$PID_FILE")."
    exit 0
  fi
  nohup "$0" run >>"$LOG_FILE" 2>&1 &
  campaign_pid=$!
  echo "$campaign_pid" >"$PID_FILE"
  echo "Campaña iniciada con PID $campaign_pid"
  echo "Log: $LOG_FILE"
  echo "Salida: $OUTPUT_DIR"
}

show_status() {
  if campaign_is_running; then
    echo "Estado: activa (PID $(<"$PID_FILE"))"
  else
    echo "Estado: detenida o finalizada"
  fi
  if [[ -f "$OUTPUT_DIR/campaign_summary.csv" ]]; then
    "$PYTHON_BIN" - "$OUTPUT_DIR/campaign_summary.csv" <<'PY'
import csv
import sys

with open(sys.argv[1], encoding="utf-8", newline="") as handle:
    rows = list(csv.DictReader(handle))
ok = sum(row.get("status") == "ok" for row in rows)
failed = sum(row.get("status") != "ok" for row in rows)
print(f"Casos registrados: {len(rows)}/72; válidos: {ok}; fallidos: {failed}")
PY
  else
    echo "Casos registrados: 0/72"
  fi
  if [[ -f "$LOG_FILE" ]]; then
    echo "Últimas líneas del log:"
    tail -n 12 "$LOG_FILE"
  fi
}

case "${1:-status}" in
  run)
    run_campaign
    ;;
  start)
    start_campaign
    ;;
  status)
    show_status
    ;;
  *)
    echo "Uso: $0 {start|run|status}" >&2
    exit 2
    ;;
esac

#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON_BIN="${CAMPAIGN_PYTHON:-$PROJECT_DIR/.venv/bin/python}"
CONFIG_PATH="$PROJECT_DIR/examples/external_campaign_irregular_2d.json"
OUTPUT_DIR="$PROJECT_DIR/output/external_campaign_2d_randomized_v3_irregular"
AUTHORIZATION_PATH="$PROJECT_DIR/output/packing_research/irregular_2d/gate_e/gate_e_authorization.json"
RUNTIME_DIR="$PROJECT_DIR/.campaign_runtime_irregular_2d"
PID_FILE="$RUNTIME_DIR/external_campaign_irregular_2d.pid"
LOG_FILE="$RUNTIME_DIR/external_campaign_irregular_2d.log"
CAMPAIGN_SERVER_IP="100.94.81.39"

validate_runtime_paths() {
  case "$RUNTIME_DIR" in
    "$PROJECT_DIR/output"|"$PROJECT_DIR/output/"*)
      echo "Runtime irregular 2D rechazado: no puede estar dentro de output" >&2
      exit 2
      ;;
  esac
  for candidate in "$PROJECT_DIR" "$RUNTIME_DIR" "$LOG_FILE" "$PID_FILE"; do
    if [[ -L "$candidate" ]]; then
      echo "Runtime irregular 2D rechazado: enlace simbólico no permitido: $candidate" >&2
      exit 2
    fi
  done
  if [[ -e "$RUNTIME_DIR" && ! -d "$RUNTIME_DIR" ]]; then
    echo "Runtime irregular 2D rechazado: no es un directorio: $RUNTIME_DIR" >&2
    exit 2
  fi
  for candidate in "$LOG_FILE" "$PID_FILE"; do
    if [[ -e "$candidate" && ! -f "$candidate" ]]; then
      echo "Runtime irregular 2D rechazado: control no regular: $candidate" >&2
      exit 2
    fi
  done
}

prepare_runtime_directory() {
  validate_runtime_paths
  umask 077
  mkdir -p -m 700 "$RUNTIME_DIR"
  validate_runtime_paths
}

prepare_log_file() {
  validate_runtime_paths
  if [[ ! -e "$LOG_FILE" ]]; then
    if ! (set -o noclobber; : >"$LOG_FILE") 2>/dev/null; then
      echo "No se pudo crear de forma segura el log irregular 2D $LOG_FILE" >&2
      exit 2
    fi
  fi
  validate_runtime_paths
}

write_pid_file() {
  local campaign_pid="$1"
  local temporary_pid="$RUNTIME_DIR/.external_campaign_irregular_2d.pid.$$"
  if [[ -e "$temporary_pid" || -L "$temporary_pid" ]]; then
    echo "Archivo PID temporal irregular 2D inseguro: $temporary_pid" >&2
    exit 2
  fi
  (set -o noclobber; printf '%s\n' "$campaign_pid" >"$temporary_pid")
  mv -f "$temporary_pid" "$PID_FILE"
}

campaign_is_running() {
  [[ -f "$PID_FILE" ]] && kill -0 "$(<"$PID_FILE")" 2>/dev/null
}

require_campaign_server() {
  local host_ips
  local host_ip
  if ! host_ips="$(hostname -I 2>/dev/null)"; then
    echo "Campaña irregular 2D rechazada: no se pudo verificar la IP del servidor" >&2
    exit 2
  fi
  for host_ip in $host_ips; do
    if [[ "$host_ip" == "$CAMPAIGN_SERVER_IP" ]]; then
      return 0
    fi
  done
  echo "Campaña irregular 2D rechazada: este host no es $CAMPAIGN_SERVER_IP" >&2
  exit 2
}

validate_campaign_authorization() {
  if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "No existe el intérprete $PYTHON_BIN" >&2
    exit 2
  fi
  if [[ ! -f "$AUTHORIZATION_PATH" || -L "$AUTHORIZATION_PATH" ]]; then
    echo "Puerta E irregular 2D cerrada: falta $AUTHORIZATION_PATH" >&2
    exit 2
  fi
  PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON_BIN" - \
    "$PROJECT_DIR" "$CONFIG_PATH" "$OUTPUT_DIR" "$AUTHORIZATION_PATH" <<'PY'
import sys
from external_postprocess.irregular_gate_2d_authorization import (
    validate_irregular_gate_2d_authorization,
)

validate_irregular_gate_2d_authorization(
    repository_root=sys.argv[1],
    production_config=sys.argv[2],
    campaign_outdir=sys.argv[3],
    authorization_path=sys.argv[4],
    backend="irregular_slot_2d",
)
PY
}

verify_complete_campaign() {
  PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON_BIN" - \
    "$PROJECT_DIR" "$CONFIG_PATH" "$OUTPUT_DIR" "$AUTHORIZATION_PATH" <<'PY'
import sys
from external_postprocess.irregular_gate_2d_authorization import (
    validate_irregular_gate_2d_authorization,
    verify_irregular_authorized_campaign_results_2d,
)

authorization = validate_irregular_gate_2d_authorization(
    repository_root=sys.argv[1],
    production_config=sys.argv[2],
    campaign_outdir=sys.argv[3],
    authorization_path=sys.argv[4],
    backend="irregular_slot_2d",
)
authorization["mode"] = "authorized_campaign"
verify_irregular_authorized_campaign_results_2d(
    authorization=authorization,
    repository_root=sys.argv[1],
    campaign_outdir=sys.argv[3],
)
PY
}

run_campaign() {
  validate_campaign_authorization
  require_campaign_server
  prepare_runtime_directory
  cd "$PROJECT_DIR"
  export MPLBACKEND=Agg
  export PYTHONDONTWRITEBYTECODE=1
  "$PYTHON_BIN" -m external_postprocess.cli generate-campaign \
    --config "$CONFIG_PATH" \
    --outdir "$OUTPUT_DIR" \
    --authorization "$AUTHORIZATION_PATH" \
    --resume \
    --no-previews
  verify_complete_campaign
}

start_campaign() {
  validate_campaign_authorization
  require_campaign_server
  prepare_runtime_directory
  if campaign_is_running; then
    echo "La campaña irregular 2D ya está activa con PID $(<"$PID_FILE")."
    exit 0
  fi
  prepare_log_file
  nohup "$0" run >>"$LOG_FILE" 2>&1 &
  campaign_pid=$!
  write_pid_file "$campaign_pid"
  echo "Campaña irregular 2D iniciada con PID $campaign_pid"
  echo "Log: $LOG_FILE"
  echo "Salida: $OUTPUT_DIR"
}

show_status() {
  if campaign_is_running; then
    echo "Estado irregular 2D: activa (PID $(<"$PID_FILE"))"
  else
    echo "Estado irregular 2D: detenida o finalizada"
  fi
  if [[ -f "$OUTPUT_DIR/campaign_summary.csv" ]]; then
    "$PYTHON_BIN" - "$OUTPUT_DIR/campaign_summary.csv" <<'PY'
import csv
import sys

with open(sys.argv[1], encoding="utf-8", newline="") as handle:
    rows = list(csv.DictReader(handle))
ok = sum(row.get("status") == "ok" for row in rows)
failed = sum(row.get("status") != "ok" for row in rows)
print(f"Casos irregulares 2D registrados: {len(rows)}/72; válidos: {ok}; fallidos: {failed}")
PY
  else
    echo "Casos irregulares 2D registrados: 0/72"
  fi
  if [[ -f "$LOG_FILE" ]]; then
    echo "Últimas líneas del log irregular 2D:"
    tail -n 12 "$LOG_FILE"
  fi
}

validate_runtime_paths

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

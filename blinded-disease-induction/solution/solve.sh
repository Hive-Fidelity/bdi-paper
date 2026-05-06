#!/usr/bin/env bash
# Oracle solver for blinded-disease-induction.
# Wires the bdi_pipeline.py oracle into the agent-runtime expected layout.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASK_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DEFAULT_APP_DIR="/app"
if [[ ! -d "${DEFAULT_APP_DIR}" || ! -w "${DEFAULT_APP_DIR}" ]]; then
  DEFAULT_APP_DIR="${TASK_DIR}/workdir"
fi

APP_DIR="${BDI_APP_DIR:-${DEFAULT_APP_DIR}}"
PYTHON_BIN="${PYTHON:-python}"

mkdir -p \
    "${APP_DIR}/src" \
    "${APP_DIR}/artifacts" \
    "${APP_DIR}/reports" \
    "${APP_DIR}/models" \
    "${APP_DIR}/probes"

# Stage the oracle module + the probe library into agent-side locations so
# that verifier imports resolve.
cp "${SCRIPT_DIR}/oracle/bdi_pipeline.py" "${APP_DIR}/src/bdi_pipeline.py"

# Adapter shims: each agent-facing module re-exports oracle entry points
# under the names the milestone-3 verifier expects.
cat > "${APP_DIR}/src/cohort_io.py" <<'EOF'
from bdi_pipeline import load_cohort, load_all_cohorts  # noqa: F401
EOF

cat > "${APP_DIR}/src/cohort_model.py" <<'EOF'
from bdi_pipeline import build_model, run_train_per_cohort, TinyGraphModel  # noqa: F401
EOF

cat > "${APP_DIR}/src/probe_runner.py" <<'EOF'
from bdi_pipeline import run_probe_battery  # noqa: F401
EOF

cat > "${APP_DIR}/src/diagnose.py" <<'EOF'
from bdi_pipeline import run_diagnose  # noqa: F401
EOF

cat > "${APP_DIR}/run_final.py" <<'EOF'
import sys
from bdi_pipeline import run_full_evaluation
sys.exit(0 if run_full_evaluation()["passed_reference_threshold"] else 1)
EOF

# Probe library is provided as part of task spec (mirrors the docker COPY).
if [[ -d "${TASK_DIR}/environment/probes" && ! -f "${APP_DIR}/probes/__init__.py" ]]; then
  cp -R "${TASK_DIR}/environment/probes/." "${APP_DIR}/probes/"
fi

DATA_PATH="${BDI_DATA_PATH:-/app/data}"
if [[ ! -d "${DATA_PATH}" && -d "${TASK_DIR}/workdir/data" ]]; then
  DATA_PATH="${TASK_DIR}/workdir/data"
fi

BDI_APP_DIR="${APP_DIR}" \
BDI_DATA_PATH="${DATA_PATH}" \
PYTHONPATH="${APP_DIR}/src:${APP_DIR}:${APP_DIR}/probes" \
"${PYTHON_BIN}" -m bdi_pipeline --stage final \
    --data-path "${DATA_PATH}" \
    --output-dir "${APP_DIR}/artifacts"

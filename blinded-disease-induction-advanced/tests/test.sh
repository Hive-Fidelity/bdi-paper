#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON:-python}"
EVALUATOR="/tests/evaluate.py"
if [[ ! -f "${EVALUATOR}" ]]; then
  EVALUATOR="${SCRIPT_DIR}/evaluate.py"
fi

mkdir -p "${BDI_LOG_DIR:-/logs/verifier}" 2>/dev/null || true
PYTHONPATH="${SCRIPT_DIR}:${BDI_APP_DIR:-/app}/src:${BDI_APP_DIR:-/app}" \
  "${PYTHON_BIN}" "${EVALUATOR}"

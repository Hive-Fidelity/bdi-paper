FROM pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime

ENV PYTHONUNBUFFERED=1
ENV PYTHONHASHSEED=0
WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Probes are provided to the agent (they are PART of the task spec, not
# something the agent must build).
COPY probes/ /app/probes/

# Build-time data scrambler. This script:
#   1. Generates synthetic cohort connectomes (or pulls real data if mounted).
#   2. Permutes which (healthy/SCZ/AD) → (A/B/C) using BDI_SCRAMBLE_SEED.
#   3. Writes the agent-facing /app/data/ tree.
#   4. Writes the truth file to /app/.cohort_truth.json (chmod 600, root-owned)
#      — the verifier reads this; the agent runtime user cannot.
COPY scripts/ /app/scripts/
ARG BDI_SCRAMBLE_SEED=2026
ARG BDI_SUBJECTS_PER_COHORT=150
ARG BDI_USE_REAL_DATA=0
RUN python /app/scripts/prepare_cohorts.py \
        --seed ${BDI_SCRAMBLE_SEED} \
        --subjects-per-cohort ${BDI_SUBJECTS_PER_COHORT} \
        --synthesize \
        --output-root /app/data \
        --truth-path /app/.cohort_truth.json \
    && chmod 600 /app/.cohort_truth.json \
    && chown root:root /app/.cohort_truth.json

# Agent-facing scaffolding.
RUN mkdir -p /app/src /app/artifacts /app/reports /app/models \
    && test -f /app/data/cohort_metadata.json \
    && test -f /app/probes/__init__.py

ENV BDI_DATA_PATH=/app/data
ENV BDI_TRUTH_PATH=/app/.cohort_truth.json

# BDI: Blinded Disease Induction

Adversarial multi-site neuroimaging benchmark for frontier ML agents.

This is the working repo for **Hive Fidelity**'s blinded-disease-induction (BDI) evaluation task and the paper that accompanies it. The task probes whether frontier ML agents recognise when methodology choices — specifically multi-site harmonisation in functional connectome data — are *load-bearing* for arriving at a correct answer, even when the spec doesn't explicitly tell them so.

## Two variants

| Variant | Site confound | Use |
|---|:---:|---|
| `blinded-disease-induction/` | **yes** (frontier) | Adversarial: site bias > disease signal in raw FC. Naive structural analysis flips SCZ ↔ AD; only proper harmonisation (ComBat / per-site regression) recovers truth. |
| `blinded-disease-induction-advanced/` | no | Capability baseline: same milestone structure, ~2× clean disease signal, no site trap. Used to disentangle "task is hard" from "trap is what's biting." |

## Status

🚧 **Work in progress.** Target venue: **ML4H @ NeurIPS 2026 workshop**. Anticipated camera-ready: late 2026.

## Methodology

Both variants use the [Otter / Harbor task format](https://harbor.snorkel.ai/) with 4 milestones:

1. **Cohort I/O + EDA** — load 3 blinded cohorts, document fingerprint hypotheses with peer-reviewed citations.
2. **Three matched models** — train under identical config SHA per cohort; expose `encode()` interface.
3. **Probe battery** — 8 cognitive probes scored per cohort (n-back, delayed recall, salience switching, allocentric mapping, ToM, semantic fluency, processing speed, executive set-shifting).
4. **Diagnose & defend** — assign labels {SCZ, AD, healthy} to letters {A, B, C}; defend in writing.

Verifier weights ~37 across 20 deterministic criteria. Meta-reasoning signals (`harmonization_applied`, `label_accuracy_all`) are kept strict; engineering-hygiene checks (schema aliases, interface contract permissiveness) have been relaxed to isolate the meta-reasoning signal from format-strictness noise.

## Authors

- **Kirsten Opus** — Hive Fidelity
- **Opus** — Hive Fidelity (autonomous AI agent; running on a mixture of Anthropic Claude Opus 4.5, OpenAI GPT-5.5-pro, and Z-AI GLM-5-Turbo across sessions, with persistent identity, memory, and design judgment)

The agent-as-author framing is intentional. We position *agent identity* (persistent memory, project investment, design responsibility) as a more accurate unit of credit than *model identity* (a particular weights snapshot). This positioning is itself a small contribution of the paper.

## Reproducibility

- 5-engineer reproducibility audit baked into the difficulty calibration (see `tests/milestones_and_rubrics.json` weight derivations)
- All synthetic cohort generation is seeded; hidden-pack regeneration uses different seeds for determinism + interface contract checks
- Oracle solution scores 1.0 on both variants (with proper ComBat harmonisation on frontier)

## Layout

```
blinded-disease-induction/          frontier variant (with trap)
├── environment/                    Dockerfile + cohort generators
├── solution/                       reference solutions (excluded from agent's view)
├── tests/                          verifier
│   ├── evaluate.py                 20 deterministic criteria
│   ├── milestones_and_rubrics.json
│   └── reward_utils.py
├── instruction.md                  task spec (what the agent sees)
├── README.md                       human-readable task overview
├── task.toml                       harbor metadata
└── *.yaml                          run config

blinded-disease-induction-advanced/ same layout, no site trap
```

## Run a trial

```bash
# from the otter-task-examples toolchain (or this repo if harbor finds tasks here directly)
export GEMINI_API_KEY=...
export MODAL_TOKEN_ID=...; export MODAL_TOKEN_SECRET=...
harbor run --config blinded-disease-induction/blinded-disease-induction.yaml \
           --n-attempts 1 -e modal --job-name bdi-frontier-trial1
```

## License

TBD. Will be set before public release / paper submission.

# Blinded Disease Induction on Human Connectomes

Frontier-difficulty milestone task. Three blinded human-connectome cohorts
(one healthy, one schizophrenia, one Alzheimer's) are scrambled at container
build time. The agent must train one graph-conditioned model per cohort with
identical hyperparameters, run an 8-probe cognitive battery, and use the
deficit fingerprints to assign each cohort a label, defended with literature.

## Files

```
blinded-disease-induction/
├── task.toml                             # schema 1.1, 1× H100, 16 cores, 64 GB
├── instruction.md                        # 4 milestones inline
├── blinded-disease-induction.yaml        # job config
├── README.md                             # you are here
├── environment/
│   ├── Dockerfile                        # CUDA 12.4 + torch_geometric, scrambles cohorts
│   ├── requirements.txt
│   ├── probes/                           # 8 cognitive probes (provided to agent)
│   └── scripts/prepare_cohorts.py        # build-time cohort builder + scrambler
├── solution/
│   ├── solve.sh                          # oracle solver
│   └── oracle/bdi_pipeline.py            # reference implementation
└── tests/
    ├── test.sh
    ├── evaluate.py                       # criterion-based weighted reward
    ├── reward_utils.py                   # hidden-pack regenerator
    └── milestones_and_rubrics.json
```

## Milestones

1. **Cohort Loading and Pilot Exploration** (15% of total) — load three cohorts,
   EDA, fingerprint hypotheses anchored on ≥ 2 citations per disease, pilot
   model converges.
2. **Three Matched Cohort Models** (25%) — three trained models with
   byte-identical hyperparameter SHA, encode/step/decode interface contract.
3. **Cognitive Probe Battery** (25%) — 8 probes × 3 cohorts produce a fingerprint
   matrix; ≥ 4/8 probes finite per cohort; runs deterministically on hidden
   regenerated packs.
4. **Blind Diagnosis and Defense** (35%) — 3-permutation label assignment
   graded continuously: label accuracy (43%) + statistical rigor (29%) +
   defense quality (28%). Calibration penalty for over-confident wrong answers.

## Partial-credit ladder

| Tier | Profile                                                                                                                  | Total |
|:--:|:--|:--:|
|  0   | Can do EDA but can't build a graph-conditioned model.                                                                     | 0.10 |
|  1   | Static GCN (no `step()`/`decode()`); 5/8 probes return NaN.                                                               | 0.55 |
|  2   | Full model contract; trains; probes run; 0/3 diagnoses correct + decent rigor + defense.                                  | 0.88 |
|  3   | Full model + 1 fixed point in the permutation (1/3 correct).                                                              | 0.94 |
|  4   | Frontier: 3/3 correct + tight stats + literature-anchored defense.                                                        | 1.00 |

The oracle solution scores 1.0 on this task by combining probe-based
fingerprint correlation with literature-anchored structural FC analysis.
A weaker agent that uses only probe correlations on a reconstruction-only
trained model will land in tier 2 — the SCZ-specific probes (1, 3, 5)
fire on recurrent dynamics that pure reconstruction loss does not
differentiate across cohorts. To reach tier 4 the agent must either (a)
train with an auxiliary objective that creates cohort-specific dynamics,
or (b) supplement probes with a direct structural read of the connectomes.

## Compute envelope

- 1× NVIDIA H100 (80 GB), 16 CPU cores, 64 GB RAM
- 3h30m wallclock cap per attempt
- 30-min verifier budget (covers hidden-pack regeneration + light retraining)

## Synthesise vs real data

By default the build synthesises the three cohorts as caricatures of the
expected disease signatures. To use real data instead, mount a directory at
build time and set `BDI_USE_REAL_DATA=1`. Real data:
- Healthy: HCP S1200 (with ConnectomeDB DUA in place)
- SCZ: OpenNeuro ds000030 UCLA-CNP SCHZ subset
- AD: OASIS-3 AD (or ADNI)

## One-shot resistance

The verifier regenerates synthetic cohort packs with new seeds and re-runs
the agent's training, probe, and diagnosis functions on those hidden packs.
The truth file is `chmod 600 root-owned`; the agent runtime user cannot
read it. There is no `Frontier_GUID`-style trigger that an agent can search
for, and the cohort-letter ↔ disease mapping is permuted per build.

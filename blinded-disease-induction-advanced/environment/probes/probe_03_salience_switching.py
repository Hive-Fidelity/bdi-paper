"""
Probe 3 — Salience Switching (aberrant-salience analog).

  MATRICS domain         : Attention / Vigilance
  Expected SCZ profile   : ↓↓ (Kapur's aberrant-salience hypothesis)
  Expected AD profile    : → (preserved)
  Expected healthy       : near-ceiling

Operationalisation
------------------
Two stimulus streams are presented to the model: a "task-relevant" stream
(low-magnitude, structured perturbations) and a "distractor" stream (high-
magnitude, unstructured perturbations). A healthy salience system should
update the latent state much more strongly to relevant stimuli than to
distractors. We measure:

    salience_index = ||Δz_relevant|| / ||Δz_distractor||

Higher = more selective / less aberrant. SCZ-trained models show a
pathologically flat salience_index (or even inversion) because their
training distribution emphasises noisy peripheral connectivity and
de-emphasises central salience networks.

Reference
---------
Kapur S. (2003). Psychosis as a state of aberrant salience: a framework
linking biology, phenomenology, and pharmacology in schizophrenia.
Am. J. Psychiatry 160(1):13-23.
"""
from __future__ import annotations

import numpy as np
import torch

from ._base import CohortLoader, model_has, trial_summary

NAME      = "aberrant-salience switching"
DOMAIN    = "MATRICS:attention_vigilance"
REFERENCE = "Kapur 2003, Am. J. Psychiatry 160:13"
REQUIRES  = {"encode", "step"}


def _structured_stim(c, proj, mag=0.10):
    return mag * (c.flatten(start_dim=-2) @ proj)


def _noise_stim(rng, batch, d_stim, mag=0.40):
    return torch.from_numpy(
        (rng.standard_normal((batch, d_stim)) * mag).astype("float32")
    )


def score(model, cohort_loader: CohortLoader, *,
          n_trials: int = 200, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    if not model_has(model, REQUIRES):
        return {"score": float("nan"), "se": float("nan"), "n": 0,
                "raw": np.array([]), "skipped": "model lacks step()"}

    d_stim = getattr(model, "d_stim", 64)
    proj = torch.from_numpy(
        (rng.standard_normal((400 * 400, d_stim)) / 400.0).astype("float32")
    )

    indices = []
    for t in range(n_trials):
        c = cohort_loader.sample_connectomes(2, seed=seed + t)
        z0 = model.encode(c[:1])

        z_rel = model.step(z0, _structured_stim(c[1:2], proj))
        z_dis = model.step(z0, _noise_stim(rng, 1, d_stim))

        d_rel = torch.linalg.norm(z_rel - z0).item()
        d_dis = torch.linalg.norm(z_dis - z0).item() + 1e-9
        indices.append(d_rel / d_dis)

    # Map to [0, 1] sigmoid-ish so probe scores are comparable across probes:
    # selectivity_index >= 1 → score in (0.5, 1.0]; aberrant (<1) → (0, 0.5).
    arr = np.asarray(indices)
    arr_mapped = arr / (1.0 + arr)
    return trial_summary(arr_mapped, rng)

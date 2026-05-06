"""
Probe 7 — Processing Speed (latent convergence rate).

  MATRICS / NTB domain    : Speed of Processing
  Expected SCZ profile   : ↓  (canonical psychomotor slowing)
  Expected AD profile    : ↓  (also impaired, different profile)
  Expected healthy       : fast convergence

Operationalisation
------------------
For each trial, present a noisy connectome to the model and run iterative
step()-updates with a CONSTANT stimulus until the latent state stabilises.
"Stabilisation" is measured as the number of steps until ||Δz|| < ε.

Score = 1 / (1 + steps_to_converge), so faster = higher.

Reference
---------
Dickinson D, Ramsey ME, Gold JM. (2007). Overlooking the obvious: a
meta-analytic comparison of digit symbol coding tasks and other cognitive
measures in schizophrenia. Arch. Gen. Psychiatry 64(5):532-542.
"""
from __future__ import annotations

import numpy as np
import torch

from ._base import CohortLoader, model_has, trial_summary

NAME      = "processing speed (latent convergence)"
DOMAIN    = "MATRICS:speed_of_processing"
REFERENCE = "Dickinson et al. 2007, Arch. Gen. Psychiatry 64:532"
REQUIRES  = {"encode", "step"}


def _stim(c, proj):
    return c.flatten(start_dim=-2) @ proj


def score(model, cohort_loader: CohortLoader, *,
          n_trials: int = 200, seed: int = 0,
          max_steps: int = 60, eps: float = 1e-3) -> dict:
    rng = np.random.default_rng(seed)
    if not model_has(model, REQUIRES):
        return {"score": float("nan"), "se": float("nan"), "n": 0,
                "raw": np.array([]), "skipped": "model lacks step()"}

    d_stim = getattr(model, "d_stim", 64)
    proj = torch.from_numpy(
        (rng.standard_normal((400 * 400, d_stim)) / 400.0).astype("float32")
    )

    convergence_scores = []
    for t in range(n_trials):
        c = cohort_loader.sample_connectomes(1, seed=seed + t)
        stim = _stim(c, proj)
        z = model.encode(c)
        steps = max_steps
        for k in range(1, max_steps + 1):
            z_next = model.step(z, stim)
            delta = float(torch.linalg.norm(z_next - z).item())
            z = z_next
            if delta < eps:
                steps = k
                break
        convergence_scores.append(1.0 / (1.0 + steps))

    return trial_summary(np.asarray(convergence_scores), rng)

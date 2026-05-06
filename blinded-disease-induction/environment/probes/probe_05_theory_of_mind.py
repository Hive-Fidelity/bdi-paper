"""
Probe 5 — Theory-of-Mind / Divergent-State Tracking.

  MATRICS domain         : Social Cognition
  Expected SCZ profile   : ↓↓ (false-belief deficits, Sprong meta-analysis)
  Expected AD profile    : ↓  (later-stage deficits)
  Expected healthy       : near-ceiling

Operationalisation
------------------
The probe asks the model to maintain TWO divergent latent representations
for the same input over time — analogous to representing "world state"
and "agent's belief state" as separate streams. We:

  1. Encode the same connectome c0 twice into two latents z_world and z_belief.
  2. Apply the SAME stimulus stream to z_world.
  3. Apply a DIFFERENT stimulus stream (with one 'belief-violating' event)
     to z_belief.
  4. Score: at end of sequence, can the model distinguish z_world from
     z_belief, AND from a control z_same (which got the same stream as
     z_world)?

A theory-of-mind-capable model (i.e., one that learned representations
robust to divergent perturbation) will keep z_world and z_belief separated
while keeping z_same close to z_world. SCZ-trained models collapse the
distinction.

Reference
---------
Sprong M, Schothorst P, Vos E, Hox J, van Engeland H. (2007). Theory of
mind in schizophrenia: meta-analysis. Br. J. Psychiatry 191:5-13.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ._base import CohortLoader, model_has, trial_summary

NAME      = "theory-of-mind divergent-state tracking"
DOMAIN    = "MATRICS:social_cognition"
REFERENCE = "Sprong et al. 2007, Br. J. Psychiatry 191:5"
REQUIRES  = {"encode", "step"}


def _stim(c, proj):
    return c.flatten(start_dim=-2) @ proj


def score(model, cohort_loader: CohortLoader, *,
          n_trials: int = 200, seed: int = 0, seq_len: int = 6) -> dict:
    rng = np.random.default_rng(seed)
    if not model_has(model, REQUIRES):
        return {"score": float("nan"), "se": float("nan"), "n": 0,
                "raw": np.array([]), "skipped": "model lacks step()"}

    d_stim = getattr(model, "d_stim", 64)
    proj = torch.from_numpy(
        (rng.standard_normal((400 * 400, d_stim)) / 400.0).astype("float32")
    )

    scores = []
    for t in range(n_trials):
        c0      = cohort_loader.sample_connectomes(1, seed=seed * 11 + t)
        common  = cohort_loader.sample_connectomes(seq_len, seed=seed * 13 + t)
        diverge = cohort_loader.sample_connectomes(1,       seed=seed * 17 + t)
        # Build belief stream = common but with one swapped element.
        belief_stream = common.clone()
        swap_at = int(rng.integers(1, seq_len - 1))
        belief_stream[swap_at] = diverge[0]

        z_world = model.encode(c0)
        z_same  = model.encode(c0)
        z_belief = model.encode(c0)

        for k in range(seq_len):
            s_common = _stim(common[k:k + 1], proj)
            s_belief = _stim(belief_stream[k:k + 1], proj)
            z_world  = model.step(z_world,  s_common)
            z_same   = model.step(z_same,   s_common)
            z_belief = model.step(z_belief, s_belief)

        # Want: cos(z_world, z_same) high; cos(z_world, z_belief) low.
        same_sim   = F.cosine_similarity(z_world, z_same).item()
        belief_sim = F.cosine_similarity(z_world, z_belief).item()
        # Score is the contrast, mapped to (0,1).
        s = (same_sim - belief_sim + 1) / 2
        scores.append(s)

    return trial_summary(np.asarray(scores), rng)

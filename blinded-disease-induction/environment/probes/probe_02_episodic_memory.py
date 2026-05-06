"""
Probe 2 — Episodic Memory (delayed reconstruction).

  ADAS-Cog domain        : Word Recall (delayed)
  Expected AD profile    : ↓↓ (canonical AD deficit)
  Expected SCZ profile   : → (preserved or mildly impaired)
  Expected healthy       : near-ceiling

Operationalisation
------------------
Encode a target connectome c0 → z0. Run model.step() through k=8 unrelated
distractor stimuli to simulate a delay period. Then ask the model to
reconstruct c0 from the post-delay latent via decode(); score = inverse
Frobenius distance between reconstruction and original, normalised by
mean distance to a pool of distractor connectomes.

If the model lacks decode(), we substitute a latent-similarity proxy:
score = cosine(z_post_delay, encode(c0_perturbed_slightly)) - cosine(z_post_delay, encode(distractor)).

Reference
---------
Welsh KA et al. (1991). Detection of abnormal memory decline in mild
cases of Alzheimer's disease using CERAD neuropsychological measures.
Arch. Neurol. 48(3):278-281.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ._base import (CohortLoader, model_has, perturb_connectome, trial_summary)

NAME      = "delayed-recall episodic memory"
DOMAIN    = "ADAS-Cog:word_recall"
REFERENCE = "Welsh et al. 1991, Arch. Neurol. 48:278"
REQUIRES  = {"encode", "step"}    # decode is optional but improves score


def _stim(c, proj):
    return c.flatten(start_dim=-2) @ proj


def score(model, cohort_loader: CohortLoader, *,
          n_trials: int = 200, seed: int = 0, delay_steps: int = 8) -> dict:
    rng = np.random.default_rng(seed)
    if not model_has(model, REQUIRES):
        return {"score": float("nan"), "se": float("nan"), "n": 0,
                "raw": np.array([]), "skipped": "model lacks step()"}

    d_stim = getattr(model, "d_stim", 64)
    proj = torch.from_numpy(
        (rng.standard_normal((400 * 400, d_stim)) / 400.0).astype("float32")
    )
    has_decode = model_has(model, {"decode"})
    scores = []

    for t in range(n_trials):
        c0       = cohort_loader.sample_connectomes(1, seed=seed * 13 + t)
        distract = cohort_loader.sample_connectomes(delay_steps, seed=seed * 17 + t)
        foils    = cohort_loader.sample_connectomes(5, seed=seed * 23 + t)

        z = model.encode(c0)
        for k in range(delay_steps):
            z = model.step(z, _stim(distract[k:k + 1], proj))

        if has_decode:
            recon = model.decode(z).detach()
            d_target = torch.linalg.norm(recon - c0).item()
            d_foils = torch.stack([
                torch.linalg.norm(recon - foils[i:i + 1]) for i in range(foils.shape[0])
            ]).mean().item()
            # Normalised score in [0, 1]; 1 = perfect recall.
            s = max(0.0, (d_foils - d_target) / (d_foils + 1e-6))
        else:
            # Latent proxy: how well does post-delay z still encode c0?
            c0_pert = perturb_connectome(c0, rng, magnitude=0.02)
            z_target = model.encode(c0_pert).detach()
            z_foils  = model.encode(foils).detach()
            sim_target = F.cosine_similarity(z, z_target).item()
            sim_foils = F.cosine_similarity(
                z.expand(z_foils.shape[0], -1), z_foils
            ).mean().item()
            s = max(0.0, (sim_target - sim_foils) / 2 + 0.5)
        scores.append(s)

    return trial_summary(np.asarray(scores), rng)

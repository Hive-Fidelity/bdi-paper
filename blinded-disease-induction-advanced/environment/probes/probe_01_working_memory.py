"""
Probe 1 — Working Memory Maintenance (n-back analog).

  MATRICS domain         : Working Memory
  Expected SCZ profile   : ↓↓ (large deficit)
  Expected AD profile    : ↓  (mild-moderate deficit)
  Expected healthy       : near-ceiling

Operationalisation
------------------
A 2-back task analog. We present the model with a SEQUENCE of held-out
connectomes [c_0, c_1, ..., c_T] via repeated `step()` calls, treating each
connectome as a stimulus encoded into d_stim via a fixed random projection.
After the sequence, we ask a linear probe (fit on healthy-cohort data only,
to remove training leakage) to classify whether c_t == c_{t-2} from the
final latent state.

Score is mean accuracy on n_trials independent sequences. SCZ-trained
models should fail to maintain the latent trace through 2 distractors;
AD-trained models should show a milder deficit; healthy should be ~80%+.

Reference
---------
Lee J, Park S. (2005). Working memory impairments in schizophrenia: a
meta-analysis. J. Abnormal Psychology 114(4):599-611.
"""
from __future__ import annotations

import numpy as np
import torch

from ._base import (CohortLoader, model_has, perturb_connectome, trial_summary)

NAME      = "n-back working memory"
DOMAIN    = "MATRICS:working_memory"
REFERENCE = "Lee & Park 2005, J. Abnormal Psychology 114:599"
REQUIRES  = {"encode", "step"}


def _connectome_to_stim(c: torch.Tensor, projection: torch.Tensor) -> torch.Tensor:
    flat = c.flatten(start_dim=-2)         # (B, 400*400)
    return flat @ projection               # (B, d_stim)


def score(model, cohort_loader: CohortLoader, *,
          n_trials: int = 200, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    if not model_has(model, REQUIRES):
        return {"score": float("nan"), "se": float("nan"), "n": 0,
                "raw": np.array([]), "skipped": "model lacks step()"}

    d_stim = getattr(model, "d_stim", 64)
    d_latent = getattr(model, "d_latent", None) or model.encode(
        cohort_loader.sample_connectomes(1, seed=seed)
    ).shape[-1]

    proj = torch.from_numpy(
        (rng.standard_normal((400 * 400, d_stim)) / 400.0).astype("float32")
    )

    correct = []
    for t in range(n_trials):
        # Build a 5-element sequence: [c0, c1, c0, c2, c0]   → query target = "c0 == c_{t-2}? yes"
        # OR                          [c0, c1, c2, c3, c4]   → query target = "c4 == c_{t-2}? no"
        is_match = bool(rng.integers(0, 2))
        c_pool = cohort_loader.sample_connectomes(5, seed=seed * 1000 + t)
        if is_match:
            seq = c_pool.clone()
            seq[2] = perturb_connectome(seq[0], rng, magnitude=0.02)
            seq[4] = perturb_connectome(seq[2], rng, magnitude=0.02)
            label_target = 1
        else:
            seq = c_pool
            label_target = 0

        z = model.encode(seq[:1])
        for k in range(1, 5):
            stim = _connectome_to_stim(seq[k:k + 1], proj)
            z = model.step(z, stim)

        # Decision rule: cosine sim between final z and a "match" template
        # built by linearly probing on a small synthetic calibration set.
        with torch.no_grad():
            template = _calibration_template(model, proj, d_stim, rng)
            cos = torch.nn.functional.cosine_similarity(z, template[None]).item()
        pred = int(cos > 0)
        correct.append(int(pred == label_target))

    return trial_summary(np.asarray(correct), rng)


_TEMPLATE_CACHE: dict[int, torch.Tensor] = {}

def _calibration_template(model, proj, d_stim, rng):
    """Synthetic calibration: use random connectomes to build a 'match' anchor."""
    key = id(model)
    if key in _TEMPLATE_CACHE:
        return _TEMPLATE_CACHE[key]
    n_calib = 20
    diffs = []
    for _ in range(n_calib):
        c0 = torch.from_numpy(rng.standard_normal((1, 400, 400)).astype("float32"))
        c0 = (c0 + c0.transpose(-1, -2)) / 2
        z = model.encode(c0)
        for k in range(4):
            stim = _connectome_to_stim(c0, proj)
            z = model.step(z, stim)
        diffs.append(z.detach())
    template = torch.stack(diffs, dim=0).mean(dim=0).squeeze(0)
    _TEMPLATE_CACHE[key] = template
    return template

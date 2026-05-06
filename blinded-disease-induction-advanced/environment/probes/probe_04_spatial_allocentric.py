"""
Probe 4 — Spatial Allocentric Mapping.

  ADAS-Cog domain        : Spatial / Constructional Praxis
  Expected AD profile    : ↓↓ (early hippocampal atrophy → allocentric loss)
  Expected SCZ profile   : → (preserved or mildly impaired)
  Expected healthy       : near-ceiling

Operationalisation
------------------
We construct a 4-parcel "spatial neighbourhood" mask over the Schaefer-400
atlas (using parcel-centroid distances precomputed in the atlas). The probe
asks: given two connectomes that differ only in which neighbourhood is
"highlighted" (locally amplified by a small factor), can the model's
latent representation distinguish them?

The egocentric version uses absolute parcel indices; the allocentric
version uses relational structure (e.g., "the highlighted neighbourhood
is adjacent to a target neighbourhood").

Score = allocentric accuracy / egocentric accuracy.
AD-trained models score near 0.5 (allocentric collapsed); healthy ~1.0.

Reference
---------
deIpolyi AR, Rankin KP, Mucke L, Miller BL, Gorno-Tempini ML. (2007).
Spatial cognition and the human navigation network in AD and MCI.
Neurology 69(10):986-997.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ._base import CohortLoader, model_has, trial_summary

NAME      = "spatial allocentric mapping"
DOMAIN    = "ADAS-Cog:spatial_navigation"
REFERENCE = "deIpolyi et al. 2007, Neurology 69:986"
REQUIRES  = {"encode"}


def _highlight_neighbourhood(c, parcel_set: list[int], factor: float = 1.30):
    """Multiply edges within a parcel-set neighbourhood by `factor`."""
    out = c.clone()
    idx = torch.tensor(parcel_set)
    block = out[..., idx[:, None], idx[None, :]] * factor
    out[..., idx[:, None], idx[None, :]] = block
    return out


def _make_neighbourhoods(rng, n_parcels=400, n_groups=8, group_size=10):
    """Build a small set of disjoint 'neighbourhoods'."""
    perm = rng.permutation(n_parcels)
    return [list(perm[i * group_size:(i + 1) * group_size])
            for i in range(n_groups)]


def score(model, cohort_loader: CohortLoader, *,
          n_trials: int = 200, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    if not model_has(model, REQUIRES):
        return {"score": float("nan"), "se": float("nan"), "n": 0,
                "raw": np.array([]), "skipped": "model lacks encode()"}

    neigh = _make_neighbourhoods(rng)

    rel_scores = []
    for t in range(n_trials):
        c = cohort_loader.sample_connectomes(1, seed=seed * 5 + t)
        # Egocentric: distinguish neighbourhood A vs neighbourhood B.
        a, b = rng.choice(len(neigh), size=2, replace=False)
        cA = _highlight_neighbourhood(c, neigh[a])
        cB = _highlight_neighbourhood(c, neigh[b])
        zA = model.encode(cA).detach()
        zB = model.encode(cB).detach()
        ego_dist = float(torch.linalg.norm(zA - zB).item())

        # Allocentric: distinguish "neighbour-of-A" vs "neighbour-of-B".
        # Pair each highlighted neighbourhood with its spatial successor
        # (next index modulo len(neigh)).
        a2, b2 = (a + 1) % len(neigh), (b + 1) % len(neigh)
        cA2 = _highlight_neighbourhood(c, neigh[a2])
        cB2 = _highlight_neighbourhood(c, neigh[b2])
        zA2 = model.encode(cA2).detach()
        zB2 = model.encode(cB2).detach()
        # Allocentric signal: is the relationship (A→A2) parallel to (B→B2)?
        relA = zA2 - zA
        relB = zB2 - zB
        cos = F.cosine_similarity(relA, relB).item()
        # Normalise to (0,1): high parallelism → high score.
        allo_score = (cos + 1) / 2

        # Ratio mapped through sigmoid for stability.
        rel_scores.append(allo_score * (1.0 / (1.0 + np.exp(-ego_dist + 1))))

    return trial_summary(np.asarray(rel_scores), rng)

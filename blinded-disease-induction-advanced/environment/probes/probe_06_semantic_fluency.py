"""
Probe 6 — Semantic Fluency / Latent Cluster Coherence.

  ADAS-Cog domain        : Language / Category Fluency
  Expected AD profile    : ↓↓ (early semantic-memory loss)
  Expected SCZ profile   : ↓  (looser semantic associations)
  Expected healthy       : near-ceiling

Operationalisation
------------------
We embed a large set of held-out connectomes through model.encode() and
analyse the structure of the latent space:

  1. K-means cluster the latents into K=8 putative "semantic categories".
  2. Compute the silhouette coefficient = how tight clusters are vs. how
     well-separated.
  3. Compute exemplar specificity = mean cosine similarity within cluster
     minus mean cosine similarity across clusters.

A model with intact semantic structure produces coherent, well-separated
clusters in latent space. AD-trained models have eroded category structure
(silhouette near 0). SCZ-trained models show looser-than-normal clustering
but typically not as severe.

Reference
---------
Henry JD, Crawford JR, Phillips LH. (2004). Verbal fluency performance in
dementia of the Alzheimer's type: a meta-analysis. Neuropsychologia
42(9):1212-1222.
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from ._base import CohortLoader, model_has, trial_summary

NAME      = "semantic fluency / latent coherence"
DOMAIN    = "ADAS-Cog:category_fluency"
REFERENCE = "Henry et al. 2004, Neuropsychologia 42:1212"
REQUIRES  = {"encode"}


def score(model, cohort_loader: CohortLoader, *,
          n_trials: int = 200, seed: int = 0, k_clusters: int = 8) -> dict:
    rng = np.random.default_rng(seed)
    if not model_has(model, REQUIRES):
        return {"score": float("nan"), "se": float("nan"), "n": 0,
                "raw": np.array([]), "skipped": "model lacks encode()"}

    # Single-shot: gather a big latent population, cluster, score.
    n = max(n_trials, k_clusters * 20)
    cs = cohort_loader.sample_connectomes(n, seed=seed)
    with torch.no_grad():
        z = model.encode(cs).cpu().numpy()

    # Bootstrap silhouette over n_boot clusterings to get an SE.
    sils = []
    n_boot = 50
    for b in range(n_boot):
        idx = rng.choice(z.shape[0], size=z.shape[0] // 2, replace=False)
        zb = z[idx]
        km = KMeans(n_clusters=k_clusters, n_init=4,
                    random_state=int(rng.integers(0, 1 << 31))).fit(zb)
        try:
            sil = silhouette_score(zb, km.labels_)
        except ValueError:
            sil = 0.0
        # silhouette ∈ [-1, 1]; map to [0, 1].
        sils.append((sil + 1) / 2)
    return trial_summary(np.asarray(sils), rng)

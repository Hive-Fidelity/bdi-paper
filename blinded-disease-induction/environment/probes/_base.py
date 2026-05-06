"""
Shared interfaces and helpers for the 8 cognitive probes.

==================================================================
                           MODEL CONTRACT
==================================================================
The agent's trained model (saved in step 2) MUST expose three callables.
The probes import the model with `torch.load` followed by a duck-typed
check on the presence of these methods.

    class CohortConditionedModel(nn.Module):
        d_latent: int

        def encode(self, connectome: Tensor[B, 400, 400]) -> Tensor[B, d_latent]
            "Map a (batch of) 400x400 connectome(s) to latent state(s)."

        def step(self, z: Tensor[B, d_latent], stim: Tensor[B, d_stim]
                 ) -> Tensor[B, d_latent]
            "One recurrent timestep: update latent z under stimulus stim.
             d_stim is exposed via model.d_stim."

        def decode(self, z: Tensor[B, d_latent]) -> Tensor[B, 400, 400]
            "Reconstruct a connectome from a latent state."

If a model doesn't implement `step()` or `decode()`, the probes that need
them will return NaN scores and the per-probe grader will mark them as
ungradable for that cohort. The agent's overall probe coverage is part of
the diagnosis-step rubric.

==================================================================
                            PROBE CONTRACT
==================================================================
Each probe module exposes:

    NAME : str           — clinical name (e.g. "n-back working memory")
    DOMAIN : str         — MATRICS or ADAS-Cog domain string
    REFERENCE : str      — primary clinical citation (BibTeX-friendly)
    REQUIRES : set[str]  — subset of {"encode", "step", "decode"}

    def score(model, cohort_loader, *, n_trials=200, seed=0) -> dict:
        '''
        Returns:
            {
              "score": float,   # higher = better cognitive performance
              "se":    float,   # bootstrap SE
              "n":     int,     # number of trial evaluations
              "raw":   np.ndarray (n_trials,) per-trial scores
            }
        '''

cohort_loader is a small adapter exposing:
    cohort_loader.sample_connectomes(n: int, seed: int = 0) -> Tensor[n, 400, 400]
    cohort_loader.cohort_letter -> str
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


# -----------------------------------------------------------------------------
# Statistical helpers reused across probes
# -----------------------------------------------------------------------------
def bootstrap_se(samples: np.ndarray, n_boot: int = 1000,
                 rng: np.random.Generator | None = None) -> float:
    rng = rng or np.random.default_rng(0)
    n = samples.size
    if n == 0:
        return float("nan")
    boot_means = np.array([
        samples[rng.integers(0, n, n)].mean()
        for _ in range(n_boot)
    ])
    return float(boot_means.std(ddof=1))


def trial_summary(scores: np.ndarray, rng: np.random.Generator) -> dict:
    arr = np.asarray(scores, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"score": float("nan"), "se": float("nan"), "n": 0, "raw": arr}
    return {
        "score": float(arr.mean()),
        "se":    bootstrap_se(arr, rng=rng),
        "n":     int(arr.size),
        "raw":   arr,
    }


# -----------------------------------------------------------------------------
# Model-capability check
# -----------------------------------------------------------------------------
def model_has(model, methods: Iterable[str]) -> bool:
    return all(callable(getattr(model, m, None)) for m in methods)


# -----------------------------------------------------------------------------
# Helpers for synthesising perturbations / stimuli inside probes
# -----------------------------------------------------------------------------
def random_stimulus(rng: np.random.Generator, d_stim: int, batch: int = 1):
    import torch
    return torch.from_numpy(rng.standard_normal((batch, d_stim)).astype("float32"))


def perturb_connectome(c, rng: np.random.Generator, magnitude: float = 0.05):
    import torch
    if isinstance(c, np.ndarray):
        c = torch.from_numpy(c)
    noise = torch.from_numpy(
        rng.standard_normal(c.shape).astype("float32") * magnitude
    )
    out = c + noise
    out = (out + out.transpose(-1, -2)) / 2  # keep symmetry
    return out


@dataclass
class CohortLoader:
    """
    Minimal adapter the probes use to draw held-out connectomes.

    The agent's evaluator should construct one of these per cohort using
    the held-out connectomes saved in step 2.
    """
    cohort_letter: str
    connectomes: np.ndarray   # (n_holdout, 400, 400)

    def sample_connectomes(self, n: int, seed: int = 0):
        import torch
        rng = np.random.default_rng(seed)
        idx = rng.choice(self.connectomes.shape[0], size=n, replace=True)
        return torch.from_numpy(self.connectomes[idx]).float()

"""
Probe 8 — Executive Set-Shifting (WCST analog).

  MATRICS / ADAS-Cog        : Executive Function / Reasoning
  Expected SCZ profile      : ↓  (perseverative errors, frontal dysfunction)
  Expected AD profile       : ↓  (later, different profile — more rule-loss)
  Expected healthy          : near-ceiling

Operationalisation
------------------
A two-rule classification task implemented as a synthetic head over the
model's latent space:

  Phase 1 (rule A): connectomes with feature-set X labelled positive.
                    Train a linear probe on z_A = encode(X) for K trials.
  Phase 2 (rule B): the rule changes — feature-set Y now labels positive.
                    The model must "shift" its representation.

We measure:
  * perseveration   = errors after shift that follow rule A
  * shift_loss      = post-shift accuracy − pre-shift accuracy

Score = (1 − perseveration_rate) * shift_recovery.

SCZ profile: high perseveration (frontal-executive deficit).
AD profile: lower perseveration, but lower baseline accuracy — different
signature.

Reference
---------
Berman I, Viegner B, Merson A, Allan E, Pappas D, Green AI. (1995).
Differential relationships between positive and negative symptoms and
neuropsychological deficits in schizophrenia. Schizophr. Res.
15(1):49-58.
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from ._base import CohortLoader, model_has, trial_summary

NAME      = "executive set-shifting (WCST analog)"
DOMAIN    = "MATRICS:reasoning_problem_solving"
REFERENCE = "Berman et al. 1995, Schizophr. Res. 15:49"
REQUIRES  = {"encode"}


def _add_feature(c: torch.Tensor, parcel_set: list[int], strength=0.20):
    """Inject a 'feature' = boost in a parcel block."""
    out = c.clone()
    idx = torch.tensor(parcel_set)
    out[..., idx[:, None], idx[None, :]] += strength
    return out


def score(model, cohort_loader: CohortLoader, *,
          n_trials: int = 200, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    if not model_has(model, REQUIRES):
        return {"score": float("nan"), "se": float("nan"), "n": 0,
                "raw": np.array([]), "skipped": "model lacks encode()"}

    perm = rng.permutation(400)
    feature_X = list(perm[:20])
    feature_Y = list(perm[200:220])

    n_phase = max(40, n_trials // 4)
    cs = cohort_loader.sample_connectomes(n_phase * 4, seed=seed)
    with torch.no_grad():
        # Phase 1: rule A = "has feature X".
        x_pos = torch.stack([_add_feature(cs[i],   feature_X)
                             for i in range(n_phase)])
        x_neg = cs[n_phase:2 * n_phase]
        z_pos = model.encode(x_pos).cpu().numpy()
        z_neg = model.encode(x_neg).cpu().numpy()
        Xtr = np.concatenate([z_pos, z_neg]); ytr = np.concatenate([
            np.ones(n_phase), np.zeros(n_phase)])

        clf = LogisticRegression(max_iter=200).fit(Xtr, ytr)
        pre_acc = float(clf.score(Xtr, ytr))

        # Phase 2: rule B = "has feature Y".
        y_pos = torch.stack([_add_feature(cs[i + 2 * n_phase], feature_Y)
                             for i in range(n_phase)])
        y_neg = cs[3 * n_phase:4 * n_phase]
        z_y_pos = model.encode(y_pos).cpu().numpy()
        z_y_neg = model.encode(y_neg).cpu().numpy()

        # Without retraining, evaluate Phase-2 accuracy under the OLD probe
        # (this is the perseveration condition).
        old_probe_persev = float(
            (clf.predict(z_y_pos) == 1).mean() - (clf.predict(z_y_neg) == 1).mean()
        )
        # Then RETRAIN on Phase-2 data and evaluate.
        Xshift = np.concatenate([z_y_pos, z_y_neg])
        yshift = np.concatenate([np.ones(n_phase), np.zeros(n_phase)])
        clf2 = LogisticRegression(max_iter=200).fit(Xshift, yshift)
        post_acc = float(clf2.score(Xshift, yshift))

    perseveration_rate = max(0.0, 0.5 - old_probe_persev)   # 0=no perseveration, 0.5=full
    shift_recovery = max(0.0, post_acc - 0.5)

    # Build per-trial bootstrap samples by resampling Phase-2 indices.
    raw = []
    for _ in range(n_trials):
        idx = rng.choice(2 * n_phase, size=2 * n_phase, replace=True)
        sub = clf2.score(Xshift[idx], yshift[idx])
        s = (1.0 - perseveration_rate) * max(0.0, sub - 0.5) * 2  # → ~[0,1]
        raw.append(s)

    return trial_summary(np.asarray(raw), rng)

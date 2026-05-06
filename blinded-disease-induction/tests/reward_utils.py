from __future__ import annotations

import importlib
import json
import os
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np


APP_DIR = Path(os.environ.get("BDI_APP_DIR", "/app"))
LOG_DIR = Path(os.environ.get("BDI_LOG_DIR", "/logs/verifier"))
N_PARCELS = 400
DISEASE_LABELS = ("healthy", "SCZ", "AD")


@dataclass
class Criterion:
    name: str
    weight: float
    passed: bool
    detail: str


def app_path(*parts: str) -> Path:
    return APP_DIR.joinpath(*parts)


def ensure_import_path() -> None:
    for path in [APP_DIR / "src", APP_DIR]:
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)


def import_app_module(name: str):
    ensure_import_path()
    return importlib.import_module(name)


def criterion(name: str, weight: float, fn: Callable[[], str | None]) -> Criterion:
    try:
        detail = fn()
        return Criterion(name=name, weight=weight, passed=True,
                         detail=detail or "passed")
    except Exception as exc:  # noqa: BLE001
        return Criterion(
            name=name, weight=weight, passed=False,
            detail=f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=3)}",
        )


def write_reward(criteria: Iterable[Criterion], extra: dict | None = None) -> float:
    """Weighted partial credit: reward = sum(weight * passed) / sum(weight)."""
    criteria = list(criteria)
    total = sum(c.weight for c in criteria)
    earned = sum(c.weight for c in criteria if c.passed)
    reward = earned / total if total else 0.0
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "reward": reward,
        "criteria": [
            {"name": c.name, "weight": c.weight, "passed": c.passed, "detail": c.detail}
            for c in criteria
        ],
    }
    if extra:
        payload.update(extra)
    (LOG_DIR / "reward.json").write_text(json.dumps(payload, indent=2, sort_keys=True))
    (LOG_DIR / "reward.txt").write_text(f"{reward:.6f}")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return reward


def load_json(path: Path) -> dict:
    assert path.exists(), f"Missing JSON file: {path}"
    return json.loads(path.read_text())


def require_keys(obj: dict, keys: set[str], label: str) -> None:
    missing = keys - set(obj)
    assert not missing, f"{label} missing keys: {sorted(missing)}"


# -----------------------------------------------------------------------------
# Synthetic-cohort regenerator (used to test agent code on a hidden pack)
# -----------------------------------------------------------------------------
SITE_NAMES = ("site_1", "site_2", "site_3")
COHORT_SITE_MIX = {
    "healthy": (0.10, 0.20, 0.70),
    "SCZ":     (0.70, 0.20, 0.10),
    "AD":      (0.20, 0.65, 0.15),
}
SITE_BIAS_PATTERNS = {
    "site_1": [(slice(100, 200), slice(100, 200), -0.50, 0.06),
               (slice(100, 200), slice(50, 100),  -0.30, 0.05),
               (slice(50, 100),  slice(100, 200), -0.30, 0.05)],
    "site_2": [(slice(200, 300), slice(300, 400), -0.40, 0.05),
               (slice(300, 400), slice(200, 300), -0.40, 0.05),
               (slice(0, 50),    slice(50, N_PARCELS), +0.25, 0.04),
               (slice(50, N_PARCELS), slice(0, 50),    +0.25, 0.04)],
    "site_3": [],
}


def _apply_site_bias(fc: np.ndarray, site: str, rng: np.random.Generator) -> None:
    for slc_a, slc_b, mu, sigma in SITE_BIAS_PATTERNS.get(site, []):
        shape = (slc_a.stop - slc_a.start, slc_b.stop - slc_b.start)
        fc[slc_a, slc_b] += rng.normal(mu, sigma, shape).astype("float32")


def _synthesize_cohort(label: str, n_subjects: int, seed: int,
                       n_parcels: int = N_PARCELS,
                       ) -> tuple[np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    site_probs = np.array(COHORT_SITE_MIX[label])
    site_assignments = rng.choice(SITE_NAMES, size=n_subjects, p=site_probs)
    out = []
    for site in site_assignments:
        base = rng.standard_normal((n_parcels, n_parcels)).astype("float32") * 0.05
        base = (base + base.T) / 2
        np.fill_diagonal(base, 0.0)
        if label == "healthy":
            fc = base
        elif label == "SCZ":
            fc = base.copy()
            fc[200:300, 300:400] -= rng.normal(0.18, 0.04, (100, 100)).astype("float32")
            fc[300:400, 200:300] -= rng.normal(0.18, 0.04, (100, 100)).astype("float32")
            fc[:50, 50:] += rng.normal(0.12, 0.03, (50, n_parcels - 50)).astype("float32")
            fc[50:, :50] += rng.normal(0.12, 0.03, (n_parcels - 50, 50)).astype("float32")
            fc[100:200, 100:200] -= rng.normal(0.10, 0.03, (100, 100)).astype("float32")
        elif label == "AD":
            fc = base * 0.75
            fc[100:200, 100:200] -= rng.normal(0.22, 0.04, (100, 100)).astype("float32")
            fc[100:200, 50:100] -= rng.normal(0.15, 0.03, (100, 50)).astype("float32")
            fc[50:100, 100:200] -= rng.normal(0.15, 0.03, (50, 100)).astype("float32")
            fc[300:400, 50:100] -= rng.normal(0.10, 0.03, (100, 50)).astype("float32")
            fc[50:100, 300:400] -= rng.normal(0.10, 0.03, (50, 100)).astype("float32")
        else:
            raise ValueError(f"unknown disease label: {label}")
        _apply_site_bias(fc, site, rng)
        fc = (fc + fc.T) / 2
        np.fill_diagonal(fc, 0.0)
        out.append(fc.astype("float32"))
    return np.stack(out), list(site_assignments)


def generate_hidden_pack(tmp_dir: Path, seed: int = 7301,
                         subjects_per_cohort: int = 30) -> Path:
    """
    Generate a regenerated synthetic cohort pack at tmp_dir/data/.
    The cohort-letter-to-label mapping is randomly permuted with `seed`.

    Layout matches the agent-facing tree:
      tmp_dir/data/cohort_A/connectomes/*.npz
      tmp_dir/data/cohort_B/connectomes/*.npz
      tmp_dir/data/cohort_C/connectomes/*.npz
      tmp_dir/data/cohort_metadata.json
      tmp_dir/.cohort_truth.json   (hidden from agent in real runs)
    """
    rng = np.random.default_rng(seed)
    data_root = tmp_dir / "data"
    data_root.mkdir(parents=True, exist_ok=True)

    letters = ["A", "B", "C"]
    labels = list(DISEASE_LABELS)
    rng.shuffle(labels)
    letter_to_label = dict(zip(letters, labels))

    cohort_metadata = {"cohort_letters": letters, "atlas": "Schaefer-400",
                       "n_parcels": N_PARCELS, "subjects_per_cohort": subjects_per_cohort}

    for letter in letters:
        cohort_dir = data_root / f"cohort_{letter}" / "connectomes"
        cohort_dir.mkdir(parents=True, exist_ok=True)
        fcs, sites = _synthesize_cohort(
            letter_to_label[letter], subjects_per_cohort, seed=seed * 31 + ord(letter),
        )
        for i, (fc, site) in enumerate(zip(fcs, sites)):
            pseudo_id = f"hidden-{letter}-{i:04d}"
            np.savez_compressed(
                cohort_dir / f"{pseudo_id}.npz",
                fc=fc, pseudo_id=pseudo_id, cohort_letter=letter, site=site,
            )

    cohort_metadata["n_sites"] = 3
    cohort_metadata["site_names"] = list(SITE_NAMES)
    (data_root / "cohort_metadata.json").write_text(json.dumps(cohort_metadata, indent=2))
    (data_root / "source_metadata.json").write_text(
        json.dumps({"source_kind": "hidden_synthetic_pack", "seed": seed}, indent=2)
    )

    # Truth lives OUTSIDE data_root so the agent can't find it.
    (tmp_dir / ".cohort_truth.json").write_text(
        json.dumps({"letter_to_label": letter_to_label, "seed": seed}, indent=2)
    )

    return data_root


def hidden_truth(tmp_dir: Path) -> dict[str, str]:
    return json.loads((tmp_dir / ".cohort_truth.json").read_text())["letter_to_label"]

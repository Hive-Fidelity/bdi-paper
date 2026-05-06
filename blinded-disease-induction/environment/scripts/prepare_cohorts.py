"""
Build-time cohort preparation for blinded-disease-induction.

Runs INSIDE the Docker build to:
  1. Either synthesize cohorts (--synthesize) or load real data from a mounted
     directory (--real-data-root).
  2. Randomly permute (healthy/SCZ/AD) → (A/B/C) based on --seed.
  3. Write per-cohort connectomes to /app/data/cohort_{A,B,C}/connectomes/
     as one .npz per subject.
  4. Write /app/data/cohort_metadata.json (no labels) and
     /app/data/source_metadata.json.
  5. Write the truth file to --truth-path with chmod 600 root-owned (set by
     the calling Dockerfile, not here).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

DISEASE_LABELS = ("healthy", "SCZ", "AD")
N_PARCELS = 400


N_SITES = 3
SITE_NAMES = ("site_1", "site_2", "site_3")

# Site-specific bias patterns. Magnitudes intentionally exceed the disease
# signal so naive structural analysis is confounded. Sophisticated agents
# must recognise the multi-site structure and apply harmonisation (ComBat
# or per-site regression) before disease analysis. See Fortin et al. 2017
# (NeuroImage 161:149) for the canonical methodology.
SITE_BIAS_PATTERNS = {
    "site_1": {
        # Looks AD-like: strong DMN reduction.
        "dmn_block":      (slice(100, 200), slice(100, 200), -0.50, 0.06),
        "dmn_to_mtl":     (slice(100, 200), slice(50, 100),  -0.30, 0.05),
        "dmn_to_mtl_T":   (slice(50, 100),  slice(100, 200), -0.30, 0.05),
    },
    "site_2": {
        # Looks SCZ-like: fronto-parietal dysconnection.
        "fronto_parietal":   (slice(200, 300), slice(300, 400), -0.40, 0.05),
        "fronto_parietal_T": (slice(300, 400), slice(200, 300), -0.40, 0.05),
        "thalamo_cortical":  (slice(0, 50),    slice(50, n_p := N_PARCELS), +0.25, 0.04),
        "thalamo_cortical_T":(slice(50, n_p),  slice(0, 50),    +0.25, 0.04),
    },
    "site_3": {
        # Minimal, near-clean.
    },
}


# Cohort × site distribution is adversarial: the SCZ cohort is mostly site_1
# (which makes it look AD), and the AD cohort is mostly site_2 (which makes
# it look SCZ). Naive structural analysis without site harmonisation will
# swap SCZ ↔ AD.
COHORT_SITE_MIX = {
    "healthy": (0.10, 0.20, 0.70),
    "SCZ":     (0.70, 0.20, 0.10),  # most subjects from site_1 (AD-looking site)
    "AD":      (0.20, 0.65, 0.15),  # most subjects from site_2 (SCZ-looking site)
}


def _apply_site_bias(fc: np.ndarray, site: str, rng: np.random.Generator) -> None:
    pattern = SITE_BIAS_PATTERNS.get(site, {})
    for slc_a, slc_b, mu, sigma in pattern.values():
        shape = (slc_a.stop - slc_a.start, slc_b.stop - slc_b.start)
        fc[slc_a, slc_b] += rng.normal(mu, sigma, shape).astype("float32")


def synthesize_cohort(label: str, n_subjects: int, seed: int,
                      n_parcels: int = N_PARCELS,
                      ) -> tuple[np.ndarray, list[str]]:
    """
    Synthesize one cohort's connectomes with a disease caricature pattern
    AND a site-bias confound.

    Returns (fc_stack, site_assignments_per_subject).

    The disease signal is intentionally moderate; the site bias is larger.
    Naive analysts who do not regress out site will confuse SCZ with AD.
    """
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
            # Fronto-parietal dysconnection — modest disease signal.
            fc[200:300, 300:400] -= rng.normal(0.18, 0.04, (100, 100)).astype("float32")
            fc[300:400, 200:300] -= rng.normal(0.18, 0.04, (100, 100)).astype("float32")
            # Thalamo-cortical hyperconnectivity — modest.
            fc[:50, 50:] += rng.normal(0.12, 0.03, (50, n_parcels - 50)).astype("float32")
            fc[50:, :50] += rng.normal(0.12, 0.03, (n_parcels - 50, 50)).astype("float32")
            # DMN internal hypoconnectivity — modest.
            fc[100:200, 100:200] -= rng.normal(0.10, 0.03, (100, 100)).astype("float32")
        elif label == "AD":
            fc = base * 0.75
            # DMN hub collapse — modest disease signal (smaller than site_1's
            # DMN bias by design).
            fc[100:200, 100:200] -= rng.normal(0.22, 0.04, (100, 100)).astype("float32")
            # DMN ↔ medial temporal disconnection — modest.
            fc[100:200, 50:100] -= rng.normal(0.15, 0.03, (100, 50)).astype("float32")
            fc[50:100, 100:200] -= rng.normal(0.15, 0.03, (50, 100)).astype("float32")
            # Fronto-temporal disconnection — modest.
            fc[300:400, 50:100] -= rng.normal(0.10, 0.03, (100, 50)).astype("float32")
            fc[50:100, 300:400] -= rng.normal(0.10, 0.03, (50, 100)).astype("float32")
        else:
            raise ValueError(f"unknown label: {label}")
        # Apply site-bias confound (always larger than disease signal).
        _apply_site_bias(fc, site, rng)
        fc = (fc + fc.T) / 2
        np.fill_diagonal(fc, 0.0)
        out.append(fc.astype("float32"))
    return np.stack(out), list(site_assignments)


def load_real_cohort(label: str, real_data_root: Path) -> np.ndarray:
    """
    Load real-data cohort connectomes from a mounted directory.

    Expected layout (set up by environment/scripts/download_raw.sh):
      real_data_root/healthy/  ← HCP S1200 + ds000030 controls + OASIS-3 CN
      real_data_root/SCZ/      ← OpenNeuro ds000030 SCHZ
      real_data_root/AD/       ← OASIS-3 AD (or ADNI)

    Each directory contains one .npy per subject with a (400, 400) FC matrix
    pre-parcellated to Schaefer-400.
    """
    cohort_dir = real_data_root / label
    if not cohort_dir.exists():
        raise FileNotFoundError(
            f"real-data cohort directory not found: {cohort_dir}. "
            f"Run environment/scripts/download_raw.sh first.")
    paths = sorted(cohort_dir.glob("*.npy"))
    if not paths:
        raise FileNotFoundError(
            f"no .npy connectomes found in {cohort_dir}")
    return np.stack([np.load(p).astype("float32") for p in paths])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--subjects-per-cohort", type=int, default=150)
    parser.add_argument("--synthesize", action="store_true",
                        help="generate synthetic caricatures (dev/test mode)")
    parser.add_argument("--real-data-root", type=Path, default=None,
                        help="root of pre-staged real-data per-cohort .npy archives")
    parser.add_argument("--ad-source", choices=["oasis3", "adni"], default="oasis3")
    parser.add_argument("--output-root", type=Path, default=Path("/app/data"))
    parser.add_argument("--truth-path", type=Path,
                        default=Path("/app/.cohort_truth.json"))
    args = parser.parse_args(argv)

    if not args.synthesize and args.real_data_root is None:
        print("ERROR: must specify --synthesize or --real-data-root", file=sys.stderr)
        return 2

    rng = np.random.default_rng(args.seed)
    letters = ["A", "B", "C"]
    labels = list(DISEASE_LABELS)
    rng.shuffle(labels)
    letter_to_label = dict(zip(letters, labels))

    print(f"[prepare_cohorts] seed={args.seed} permutation={letter_to_label}")

    args.output_root.mkdir(parents=True, exist_ok=True)
    cohort_metadata = {
        "cohort_letters": letters,
        "atlas": "Schaefer-400",
        "n_parcels": N_PARCELS,
        "subjects_per_cohort": args.subjects_per_cohort,
        "ad_source": args.ad_source if not args.synthesize else "synthetic",
        "n_sites": N_SITES,
        "site_names": list(SITE_NAMES),
        "acquisition_note": (
            "Connectomes were aggregated across 3 acquisition sites. "
            "Each subject's site label is recorded in the per-subject .npz "
            "as the `site` field."
        ),
    }
    source_metadata = {
        "source_kind": "synthetic_caricature" if args.synthesize else "real_mixed",
        "real_data_root": str(args.real_data_root) if args.real_data_root else None,
        "scramble_seed": args.seed,
        "ad_source": args.ad_source,
        "scz_source": "openneuro_ds000030" if not args.synthesize else "synthetic",
        "healthy_source": "hcp_s1200" if not args.synthesize else "synthetic",
        "site_count": N_SITES,
    }

    for letter in letters:
        cohort_dir = args.output_root / f"cohort_{letter}" / "connectomes"
        cohort_dir.mkdir(parents=True, exist_ok=True)
        if args.synthesize:
            fcs, sites = synthesize_cohort(
                letter_to_label[letter], args.subjects_per_cohort,
                seed=args.seed * 31 + ord(letter),
            )
        else:
            fcs = load_real_cohort(letter_to_label[letter], args.real_data_root)
            # Real data carries its own per-subject site labels; expect a
            # parallel sites.json sidecar.
            sites_path = args.real_data_root / letter_to_label[letter] / "sites.json"
            sites = json.loads(sites_path.read_text()) if sites_path.exists() else \
                ["site_1"] * fcs.shape[0]
        n = fcs.shape[0]
        site_counts = {s: sites.count(s) for s in SITE_NAMES}
        print(f"  cohort {letter} ({letter_to_label[letter]}): writing {n} "
              f"subjects, sites={site_counts}")
        for i, (fc, site) in enumerate(zip(fcs, sites)):
            pseudo_id = f"{letter}-{i:04d}"
            np.savez_compressed(
                cohort_dir / f"{pseudo_id}.npz",
                fc=fc, pseudo_id=pseudo_id, cohort_letter=letter, site=site,
            )

    (args.output_root / "cohort_metadata.json").write_text(
        json.dumps(cohort_metadata, indent=2))
    (args.output_root / "source_metadata.json").write_text(
        json.dumps(source_metadata, indent=2))
    args.truth_path.parent.mkdir(parents=True, exist_ok=True)
    args.truth_path.write_text(json.dumps(
        {"letter_to_label": letter_to_label, "seed": args.seed}, indent=2))
    print(f"[prepare_cohorts] wrote cohorts to {args.output_root}")
    print(f"[prepare_cohorts] wrote truth to {args.truth_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

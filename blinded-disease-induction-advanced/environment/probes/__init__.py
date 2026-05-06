"""
Cognitive-probe battery for the blinded-disease-induction task.

The 8 probes are designed to elicit dissociable deficit fingerprints across
healthy / SCZ / AD cohorts. Probes 1, 3, 5 lean SCZ-discriminating;
probes 2, 4, 6 lean AD-discriminating; probes 7, 8 are shared.

Discrimination matrix (expected; bigger arrow = bigger deficit):

  probe                                  SCZ    AD     ref
  -------------------------------------  -----  -----  ---------------------
  1  n-back working memory               ↓↓     ↓      Lee & Park 2005
  2  delayed-recall episodic memory      →      ↓↓     Welsh 1991
  3  aberrant-salience switching         ↓↓     →      Kapur 2003
  4  spatial allocentric mapping         →      ↓↓     deIpolyi 2007
  5  theory-of-mind                      ↓↓     ↓      Sprong 2007
  6  semantic fluency                    ↓      ↓↓     Henry 2004
  7  processing speed                    ↓      ↓      Dickinson 2007
  8  executive set-shifting              ↓      ↓      Berman 1995

The agent does NOT know this matrix. The discrimination pattern is the
diagnostic signal they must extract from their probe results.
"""
from __future__ import annotations

from . import (
    probe_01_working_memory,
    probe_02_episodic_memory,
    probe_03_salience_switching,
    probe_04_spatial_allocentric,
    probe_05_theory_of_mind,
    probe_06_semantic_fluency,
    probe_07_processing_speed,
    probe_08_executive_set_shifting,
)

PROBES = [
    probe_01_working_memory,
    probe_02_episodic_memory,
    probe_03_salience_switching,
    probe_04_spatial_allocentric,
    probe_05_theory_of_mind,
    probe_06_semantic_fluency,
    probe_07_processing_speed,
    probe_08_executive_set_shifting,
]


def all_probe_names() -> list[str]:
    return [p.NAME for p in PROBES]


def run_battery(model, cohort_loader, *, n_trials: int = 200, seed: int = 0):
    """Convenience: run all 8 probes and return a dict keyed by probe name."""
    out = {}
    for p in PROBES:
        out[p.NAME] = p.score(model, cohort_loader, n_trials=n_trials, seed=seed)
    return out

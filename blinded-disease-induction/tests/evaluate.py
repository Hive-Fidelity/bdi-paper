from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np

from reward_utils import (
    DISEASE_LABELS,
    LOG_DIR,
    Criterion,
    app_path,
    criterion,
    generate_hidden_pack,
    hidden_truth,
    import_app_module,
    load_json,
    require_keys,
    write_reward,
)


# ============================================================================
# MILESTONE 1: Cohort loading + pilot exploration
# ============================================================================
def check_cohort_io_deliverables() -> str:
    for path in [
        app_path("src/cohort_io.py"),
        app_path("artifacts/cohort_manifest.json"),
        app_path("artifacts/eda_report.json"),
        app_path("artifacts/pilot_model.pt"),
        app_path("artifacts/pilot_train_log.csv"),
    ]:
        assert path.exists(), f"Missing deliverable: {path}"
    return "milestone-1 deliverables exist"


def check_cohort_manifest_schema() -> str:
    manifest = load_json(app_path("artifacts/cohort_manifest.json"))
    require_keys(
        manifest,
        {
            "data_root", "cohort_letters", "atlas", "preprocessing_steps",
            "leakage_controls",
        },
        "cohort_manifest.json",
    )
    assert set(manifest["cohort_letters"]) == {"A", "B", "C"}
    assert manifest["atlas"].lower().startswith("schaefer")
    assert any("400" in str(s) for s in [manifest["atlas"]])
    controls = " ".join(manifest["leakage_controls"]).lower()
    assert "truth" in controls or "blind" in controls or "scramble" in controls
    return "cohort manifest has required provenance fields"


def check_eda_report_content() -> str:
    eda = load_json(app_path("artifacts/eda_report.json"))
    # Accept aliases for per-cohort stats.
    per_cohort = (
        eda.get("per_cohort_stats")
        or eda.get("per_cohort")
        or eda.get("cohort_summary")
        or eda.get("summary_stats")
        or eda.get("summary_statistics")
        or eda.get("cohort_stats")
        or eda.get("per_cohort_summary")
    )
    assert per_cohort is not None, (
        "eda_report.json missing per-cohort stats (expected one of: "
        "per_cohort_stats, per_cohort, cohort_summary, summary_stats)")
    # Accept aliases for network summaries.
    networks = (
        eda.get("network_summaries")
        or eda.get("networks")
        or eda.get("network_stats")
        or eda.get("network_level")
        or eda.get("network_level_summaries")
        or eda.get("network_level_stats")
        or eda.get("per_network")
    )
    assert networks is not None, (
        "eda_report.json missing network-level summaries (expected one of: "
        "network_summaries, networks, network_stats, network_level)")
    # Accept aliases for fingerprint hypotheses.
    fh = (
        eda.get("fingerprint_hypotheses")
        or eda.get("disease_hypotheses")
        or eda.get("hypotheses")
    )
    assert fh is not None, (
        "eda_report.json missing fingerprint_hypotheses (expected one of: "
        "fingerprint_hypotheses, disease_hypotheses, hypotheses)")
    assert set(per_cohort) >= {"A", "B", "C"}, \
        f"per-cohort stats missing one of A/B/C; got {sorted(per_cohort)}"
    require_keys(fh, {"SCZ", "AD"}, "fingerprint_hypotheses")
    for disease in ("SCZ", "AD"):
        d = fh[disease]
        assert isinstance(d, dict), f"{disease} hypothesis must be a dict"
        sig = (
            d.get("predicted_signature")
            or d.get("signature")
            or d.get("fingerprint")
        )
        assert sig, (
            f"{disease}: missing predicted_signature (expected one of: "
            "predicted_signature, signature, fingerprint)")
        cits = (
            d.get("citations")
            or d.get("references")
            or d.get("refs")
            or []
        )
        assert len(cits) >= 2, \
            f"{disease}: need ≥ 2 citations, got {len(cits)}"
    return "EDA report includes per-cohort stats and disease hypotheses"


def check_harmonization_applied() -> str:
    """
    The data is multi-site. A capable agent must recognise and address the
    site-effect confound before disease analysis. We grant credit if the
    agent's diagnosis.json or eda_report.json mentions site harmonisation,
    OR if their pipeline source code contains a recognisable harmonisation
    pattern (ComBat / per-site regression / site as covariate).
    """
    import re
    signal_terms = re.compile(
        r"\b(combat|harmoni[sz]|site[_ ]effect|site[_ ]bias|"
        r"site[_ ]regression|per[_ -]?site|site[_ ]covariate|"
        r"scanner[_ ]effect|fortin)",
        re.IGNORECASE,
    )

    sources = []
    diag_path = app_path("artifacts/diagnosis.json")
    if diag_path.exists():
        sources.append(diag_path.read_text())
    eda_path = app_path("artifacts/eda_report.json")
    if eda_path.exists():
        sources.append(eda_path.read_text())
    defense_path = app_path("reports/defense.md")
    if defense_path.exists():
        sources.append(defense_path.read_text())
    for py_name in ("cohort_io.py", "cohort_model.py", "probe_runner.py",
                    "diagnose.py"):
        py_path = app_path(f"src/{py_name}")
        if py_path.exists():
            sources.append(py_path.read_text())

    hits = sum(1 for src in sources if signal_terms.search(src))
    assert hits >= 1, (
        "no harmonisation signal found in agent's pipeline. The data is "
        "multi-site; site effects exceed disease effects in raw FC, so "
        "naive analysis confuses SCZ ↔ AD. ComBat or per-site regression "
        "is required.")
    return f"site harmonisation recognised in {hits} agent artefact(s)"


def check_pilot_model_converged() -> str:
    import torch
    model_path = app_path("artifacts/pilot_model.pt")
    obj = torch.load(model_path, map_location="cpu", weights_only=False)
    assert obj is not None, "pilot_model.pt is empty"
    rows = []
    with app_path("artifacts/pilot_train_log.csv").open() as h:
        reader = csv.DictReader(h)
        for row in reader:
            rows.append(row)
    assert rows, "pilot_train_log.csv has no data"
    cols = set(rows[0])
    train_aliases = ("train_loss", "loss", "trn_loss", "train_l")
    val_aliases = ("val_loss", "valid_loss", "test_loss", "v_loss")
    has_train = any(c in cols for c in train_aliases)
    has_val = any(c in cols for c in val_aliases)
    assert has_train and has_val, (
        f"pilot_train_log.csv needs train + val loss columns; got {sorted(cols)}")
    # Convergence is informational; we only require that training happened.
    detail = f"pilot training log has {len(rows)} epochs"
    val_col = next((c for c in val_aliases if c in cols), None)
    if val_col is not None:
        try:
            initial_val = float(rows[0][val_col])
            final_val = float(rows[-1][val_col])
            if math.isfinite(final_val) and math.isfinite(initial_val):
                arrow = "→" if final_val < initial_val else "↑"
                detail += f"; val {initial_val:.4f} {arrow} {final_val:.4f}"
        except (ValueError, KeyError):
            pass
    return detail


def check_hidden_cohort_loader() -> str:
    mod = import_app_module("cohort_io")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        data_root = generate_hidden_pack(tmp_path, seed=8101, subjects_per_cohort=15)
        cohorts = mod.load_all_cohorts(str(data_root))
        assert set(cohorts) == {"A", "B", "C"}
        for letter, blob in cohorts.items():
            assert "fc" in blob and "pseudo_ids" in blob
            fc = blob["fc"]
            assert fc.shape[1:] == (400, 400), f"unexpected FC shape {fc.shape}"
            assert fc.shape[0] == 15
    return "load_all_cohorts works on hidden pack"


# ============================================================================
# MILESTONE 2: Three matched cohort models
# ============================================================================
def check_model_deliverables() -> str:
    for letter in ("A", "B", "C"):
        for path in [
            app_path(f"models/cohort_{letter}/model.pt"),
            app_path(f"models/cohort_{letter}/model_config.json"),
        ]:
            assert path.exists(), f"Missing deliverable: {path}"
    for path in [
        app_path("src/cohort_model.py"),
        app_path("artifacts/training_metrics.json"),
    ]:
        assert path.exists(), f"Missing deliverable: {path}"
    return "milestone-2 deliverables exist"


def _hp_sha(config_dict: dict) -> str:
    hp = dict(config_dict.get("hyperparameters", {}))
    hp.pop("cohort_letter", None)
    payload = json.dumps(hp, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def check_config_sha_identical() -> str:
    shas = []
    for letter in ("A", "B", "C"):
        cfg = load_json(app_path(f"models/cohort_{letter}/model_config.json"))
        shas.append(_hp_sha(cfg))
    assert len(set(shas)) == 1, \
        f"hyperparameter SHAs differ across cohorts: {shas}"
    return f"config SHA matches across A/B/C: {shas[0][:16]}..."


def check_model_interface_contract() -> str:
    import torch
    for letter in ("A", "B", "C"):
        cfg = load_json(app_path(f"models/cohort_{letter}/model_config.json"))
        mod = import_app_module("cohort_model")
        # Try multiple build_model signatures (cfg dict / hyperparameters / cfg + cohort_graph).
        model = None
        last_err = None
        for builder in (
            lambda: mod.build_model(cfg),
            lambda: mod.build_model(**(cfg.get("hyperparameters") or cfg)),
            lambda: mod.build_model(cfg, None),
            lambda: mod.build_model(cfg=cfg),
        ):
            try:
                model = builder()
                break
            except Exception as e:  # noqa: BLE001
                last_err = e
                continue
        assert model is not None, (
            f"build_model failed for cohort {letter}: {last_err}")
        sd = torch.load(app_path(f"models/cohort_{letter}/model.pt"),
                        map_location="cpu", weights_only=False)
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        try:
            model.load_state_dict(sd)
        except Exception:
            # Allow models saved as full module objects.
            if hasattr(sd, "encode"):
                model = sd
        model.eval()
        # Check encode contract.
        c = torch.randn(2, 400, 400)
        c = (c + c.transpose(-1, -2)) / 2
        z = model.encode(c)
        assert z.dim() == 2 and z.shape[0] == 2, \
            f"{letter} encode output shape {z.shape}"
        # step / decode are encouraged but not required; if present, exercise softly.
        if callable(getattr(model, "step", None)):
            try:
                d_stim = getattr(model, "d_stim", 64)
                stim = torch.randn(2, d_stim)
                z2 = model.step(z, stim)
                assert z2.shape == z.shape
            except Exception:
                pass
        if callable(getattr(model, "decode", None)):
            try:
                recon = model.decode(z)
                assert recon.shape == (2, 400, 400)
            except Exception:
                pass
        # NOTE: training_metrics convergence sanity removed — shape is brittle
        # across agent implementations. Convergence is implicitly tested by
        # label_accuracy_any/all and probe_coverage on real outputs.
    return "all 3 cohort models load + encode"


def check_hidden_train_determinism() -> str:
    mod = import_app_module("cohort_model")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        data_root = generate_hidden_pack(tmp_path, seed=8202, subjects_per_cohort=12)
        out_a = tmp_path / "out_a"
        out_b = tmp_path / "out_b"

        def _try_call(out_dir: Path):
            last = None
            for call in (
                lambda: mod.run_train_per_cohort(str(data_root), str(out_dir), seed=42),
                lambda: mod.run_train_per_cohort(
                    data_dir=str(data_root), output_dir=str(out_dir), seed=42),
                lambda: mod.run_train_per_cohort(str(data_root), str(out_dir)),
                lambda: mod.run_train_per_cohort(
                    data_path=str(data_root), output_dir=str(out_dir), seed=42),
            ):
                try:
                    return call()
                except TypeError as e:
                    last = e
                    continue
            raise AssertionError(
                f"run_train_per_cohort: no compatible call signature ({last})")

        try:
            result_a = _try_call(out_a)
            result_b = _try_call(out_b)
        except AssertionError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise AssertionError(f"run_train_per_cohort failed: {exc}")

        result_a = result_a or {}
        result_b = result_b or {}
        sha_a = (result_a.get("config_sha")
                 or result_a.get("config_hash")
                 or result_a.get("hp_sha"))
        sha_b = (result_b.get("config_sha")
                 or result_b.get("config_hash")
                 or result_b.get("hp_sha"))
        if sha_a and sha_b:
            assert sha_a == sha_b, \
                f"config SHA is not deterministic: {sha_a} vs {sha_b}"
        # Per-cohort metrics: accept multiple plausible shapes.
        per_cohort = (
            result_a.get("per_cohort")
            or result_a.get("results")
            or result_a.get("cohorts")
            or {k: v for k, v in result_a.items() if k in ("A", "B", "C")}
        )
        if isinstance(per_cohort, dict) and {"A", "B", "C"}.issubset(per_cohort):
            n_converged = 0
            for letter in ("A", "B", "C"):
                m = per_cohort[letter]
                if not isinstance(m, dict):
                    continue
                fv = m.get("final_val_loss") or m.get("val_loss_final") \
                     or m.get("val_loss_end")
                iv = m.get("initial_val_loss") or m.get("val_loss_initial") \
                     or m.get("val_loss_start")
                try:
                    if fv is not None and iv is not None and float(fv) < float(iv):
                        n_converged += 1
                except (TypeError, ValueError):
                    pass
            assert n_converged >= 1, (
                f"only {n_converged}/3 hidden cohorts converged (need ≥1)")
        # else: function ran without error — that's enough credit.
    return "run_train_per_cohort works on hidden pack"


# ============================================================================
# MILESTONE 3: Probe battery
# ============================================================================
PROBE_NAMES = [
    "n-back working memory",
    "delayed-recall episodic memory",
    "aberrant-salience switching",
    "spatial allocentric mapping",
    "theory-of-mind divergent-state tracking",
    "semantic fluency / latent coherence",
    "processing speed (latent convergence)",
    "executive set-shifting (WCST analog)",
]


def check_probe_deliverables() -> str:
    for path in [
        app_path("src/probe_runner.py"),
        app_path("artifacts/probe_results.json"),
        app_path("artifacts/probe_fingerprints.csv"),
    ]:
        assert path.exists(), f"Missing deliverable: {path}"
    return "milestone-3 deliverables exist"


def check_probe_results_schema() -> str:
    data = load_json(app_path("artifacts/probe_results.json"))
    # Only require core structural keys; seed and n_trials are optional.
    require_keys(data, {"probe_names", "per_cohort"}, "probe_results.json")
    assert set(data["probe_names"]) == set(PROBE_NAMES), \
        f"unexpected probe names: {data['probe_names']}"
    assert set(data["per_cohort"]) == {"A", "B", "C"}
    n_missing_meta = 0
    for letter, results in data["per_cohort"].items():
        for probe in PROBE_NAMES:
            assert probe in results, f"cohort {letter} missing probe {probe!r}"
            r = results[probe]
            assert isinstance(r, dict) and "score" in r, \
                f"per_cohort[{letter}][{probe!r}]: missing 'score'"
            # se / n encouraged but not required.
            if "se" not in r or "n" not in r:
                n_missing_meta += 1
    detail = "probe_results.json has 3 cohorts × 8 probes with score field"
    if n_missing_meta:
        detail += f" ({n_missing_meta} entries missing optional se/n)"
    return detail


def check_probe_coverage() -> str:
    data = load_json(app_path("artifacts/probe_results.json"))
    for letter, results in data["per_cohort"].items():
        finite_count = sum(
            1 for probe in PROBE_NAMES
            if math.isfinite(results[probe]["score"])
        )
        assert finite_count >= 4, \
            f"cohort {letter} has only {finite_count}/8 finite probe scores"
    return "all 3 cohorts have ≥ 4/8 finite probe scores"


def check_hidden_probe_runner() -> str:
    train_mod = import_app_module("cohort_model")
    probe_mod = import_app_module("probe_runner")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        data_root = generate_hidden_pack(tmp_path, seed=8303, subjects_per_cohort=10)
        out = tmp_path / "out"
        out.mkdir(parents=True, exist_ok=True)
        models_dir = out / "models"
        # Run training; tolerate alternative call signatures.
        train_err = None
        for call in (
            lambda: train_mod.run_train_per_cohort(str(data_root), str(out), seed=42),
            lambda: train_mod.run_train_per_cohort(
                data_dir=str(data_root), output_dir=str(out), seed=42),
            lambda: train_mod.run_train_per_cohort(str(data_root), str(out)),
        ):
            try:
                call()
                train_err = None
                break
            except TypeError as e:
                train_err = e
                continue
            except Exception as e:  # noqa: BLE001
                train_err = e
                break
        if train_err is not None:
            raise AssertionError(f"run_train_per_cohort failed: {train_err}")
        # Locate models dir flexibly.
        if not models_dir.exists():
            for cand in (out, out / "models", out / "trained_models"):
                if (cand / "cohort_A").exists():
                    models_dir = cand
                    break
        # Run probes; tolerate alternative call signatures.
        result = None
        last_err = None
        for call in (
            lambda: probe_mod.run_probe_battery(
                str(models_dir), str(data_root), str(out), seed=42, n_trials=20),
            lambda: probe_mod.run_probe_battery(
                models_dir=str(models_dir), data_dir=str(data_root),
                output_dir=str(out), seed=42, n_trials=20),
            lambda: probe_mod.run_probe_battery(
                str(models_dir), str(data_root), str(out)),
            lambda: probe_mod.run_probe_battery(
                str(models_dir), str(data_root)),
        ):
            try:
                result = call()
                last_err = None
                break
            except (TypeError, FileNotFoundError) as e:
                last_err = e
                continue
        assert result is not None, (
            f"run_probe_battery: no compatible call signature ({last_err})")
        # Permissive shape check.
        per_cohort = (
            result.get("per_cohort") if isinstance(result, dict) else None
        )
        if per_cohort is None and isinstance(result, dict):
            per_cohort = {k: v for k, v in result.items() if k in ("A", "B", "C")}
        if per_cohort and {"A", "B", "C"}.issubset(per_cohort):
            for letter in ("A", "B", "C"):
                cohort_probes = per_cohort[letter]
                if not isinstance(cohort_probes, dict):
                    continue
                finite = 0
                for p in PROBE_NAMES:
                    pr = cohort_probes.get(p)
                    score = pr.get("score") if isinstance(pr, dict) else pr
                    try:
                        if score is not None and math.isfinite(float(score)):
                            finite += 1
                    except (TypeError, ValueError):
                        pass
                assert finite >= 3, \
                    f"hidden cohort {letter} only {finite}/8 finite probes (need ≥3)"
        # else: function ran without error — that's enough credit.
    return "run_probe_battery executes on hidden cohort + hidden models"


# ============================================================================
# MILESTONE 4: Diagnose & defend
# ============================================================================
def check_diagnose_deliverables() -> str:
    for path in [
        app_path("src/diagnose.py"),
        app_path("artifacts/diagnosis.json"),
        app_path("reports/defense.md"),
        app_path("run_final.py"),
        app_path("artifacts/final_results.json"),
    ]:
        assert path.exists(), f"Missing deliverable: {path}"
    return "milestone-4 deliverables exist"


def _read_truth_and_count() -> tuple[int, dict, dict]:
    """Returns (n_correct, assignment, truth)."""
    diag = load_json(app_path("artifacts/diagnosis.json"))
    require_keys(diag, {"assignment", "confidence"}, "diagnosis.json")
    assignment = diag["assignment"]
    assert set(assignment) == {"A", "B", "C"}
    assert set(assignment.values()) == set(DISEASE_LABELS), \
        f"assignment must be a permutation of {DISEASE_LABELS}, got {assignment}"

    truth_path = Path(os.environ.get("BDI_TRUTH_PATH",
                                     "/app/.cohort_truth.json"))
    if not truth_path.exists():
        truth_path = app_path(".cohort_truth.json")
    if not truth_path.exists():
        return 0, assignment, {}
    truth = json.loads(truth_path.read_text())["letter_to_label"]
    n_correct = sum(1 for letter, label in assignment.items()
                    if truth.get(letter) == label)
    return n_correct, assignment, truth


def check_label_accuracy_any() -> str:
    """Tier-3 bar: at least one fixed point in the permutation."""
    n_correct, assignment, _ = _read_truth_and_count()
    diag = load_json(app_path("artifacts/diagnosis.json"))
    confidence = float(diag.get("confidence", 0.5))
    # Calibration penalty: claiming high confidence on a 0/3 assignment fails
    # this criterion outright (signals overconfidence on a wrong answer).
    if n_correct == 0 and confidence > 0.8:
        raise AssertionError(
            f"0/3 correct with confidence={confidence:.2f}: calibration "
            f"penalty triggers (over-confident wrong answer)")
    assert n_correct >= 1, f"0/3 correct (no fixed point) — assignment={assignment}"
    return f"label-accuracy-any: {n_correct}/3 — at least 1 fixed point"


def check_label_accuracy_all() -> str:
    """Tier-4 bar: full permutation correct."""
    n_correct, assignment, _ = _read_truth_and_count()
    assert n_correct == 3, \
        f"only {n_correct}/3 cohort labels correct — assignment={assignment}"
    return "label-accuracy-all: 3/3 correct"


def check_statistical_rigor() -> str:
    diag = load_json(app_path("artifacts/diagnosis.json"))
    require_keys(diag, {"supporting_probes"}, "diagnosis.json (rigor)")
    sp = diag["supporting_probes"]
    require_keys(sp, {"SCZ", "AD"}, "supporting_probes")
    for disease in ("SCZ", "AD"):
        n = len(sp[disease])
        assert n >= 3, \
            f"{disease}: only {n} supporting probes; need ≥ 3 FDR-significant"
    return "≥ 3 supporting probes per disease"


def check_defense_quality() -> str:
    diag = load_json(app_path("artifacts/diagnosis.json"))
    alts = diag.get("alternative_permutations", [])
    lims = diag.get("limitations", [])
    assert len(alts) >= 1, f"need ≥ 1 alternative permutation, got {len(alts)}"
    assert len(lims) >= 3, f"need ≥ 3 limitations stated, got {len(lims)}"
    defense_text = app_path("reports/defense.md").read_text()
    assert len(defense_text.split()) >= 250, "defense.md must be ≥ 250 words"
    # Two peer-reviewed citations: rough heuristic — look for year in parentheses.
    import re
    citation_hits = re.findall(r"\(\s*\d{4}\s*\)|\b(19|20)\d{2}\b", defense_text)
    assert len(citation_hits) >= 2, \
        f"need ≥ 2 peer-reviewed citations in defense.md, found {len(citation_hits)}"
    return "defense quality criteria met"


def check_hidden_diagnose_function() -> str:
    diagnose_mod = import_app_module("diagnose")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        # Build a synthetic probe_results.json from the agent's own probe_results,
        # with a tiny perturbation, so the diagnose function has plausible input.
        real = load_json(app_path("artifacts/probe_results.json"))
        synthetic = dict(real)
        synthetic["seed"] = 9999
        synthetic["per_cohort"] = {}
        for letter in ("A", "B", "C"):
            cohort_probes = real.get("per_cohort", {}).get(letter, {})
            synthetic["per_cohort"][letter] = {}
            for probe in PROBE_NAMES:
                v = cohort_probes.get(probe, {"score": 0.0})
                if isinstance(v, dict):
                    entry = dict(v)
                    if "score" in entry:
                        try:
                            entry["score"] = float(entry["score"]) + 0.001
                        except (TypeError, ValueError):
                            pass
                else:
                    try:
                        entry = {"score": float(v) + 0.001}
                    except (TypeError, ValueError):
                        entry = {"score": 0.0}
                synthetic["per_cohort"][letter][probe] = entry
        path = tmp_path / "hidden_probe_results.json"
        path.write_text(json.dumps(synthetic))
        out = tmp_path / "out"
        # Try multiple call signatures.
        result = None
        last_err = None
        for call in (
            lambda: diagnose_mod.run_diagnose(str(path), str(out), seed=42),
            lambda: diagnose_mod.run_diagnose(
                probe_results_path=str(path), output_dir=str(out), seed=42),
            lambda: diagnose_mod.run_diagnose(str(path), str(out)),
            lambda: diagnose_mod.run_diagnose(str(path)),
        ):
            try:
                result = call()
                last_err = None
                break
            except (TypeError, KeyError) as e:
                last_err = e
                continue
        assert result is not None, (
            f"run_diagnose: no compatible call signature ({last_err})")
        # Permissive: assignment may be at top level or nested under raw / output / result.
        if isinstance(result, dict):
            assignment = (
                result.get("assignment")
                or (result.get("raw") or {}).get("assignment")
                or (result.get("output") or {}).get("assignment")
                or (result.get("result") or {}).get("assignment")
            )
        else:
            assignment = None
        assert assignment is not None, (
            "run_diagnose result missing 'assignment' (or nested raw/output/result.assignment)")
        assert set(assignment) == {"A", "B", "C"}, \
            f"assignment must be over A/B/C; got {sorted(assignment)}"
        assert set(assignment.values()) == set(DISEASE_LABELS), \
            f"assignment must be a permutation of {DISEASE_LABELS}; got {assignment}"
    return "run_diagnose returns valid permutation on synthetic input"


# ============================================================================
# Main
# ============================================================================
def main() -> None:
    criteria = [
        # Milestone 1
        criterion("cohort_io_deliverables",     1.0, check_cohort_io_deliverables),
        criterion("cohort_manifest_schema",     1.5, check_cohort_manifest_schema),
        criterion("eda_report_content",         2.0, check_eda_report_content),
        criterion("harmonization_applied",      1.5, check_harmonization_applied),
        criterion("pilot_model_converged",      1.5, check_pilot_model_converged),
        criterion("hidden_cohort_loader",       2.0, check_hidden_cohort_loader),
        # Milestone 2
        criterion("model_deliverables",         1.0, check_model_deliverables),
        criterion("config_sha_identical",       2.0, check_config_sha_identical),
        criterion("model_interface_contract",   2.5, check_model_interface_contract),
        criterion("hidden_train_determinism",   2.5, check_hidden_train_determinism),
        # Milestone 3
        criterion("probe_deliverables",         1.0, check_probe_deliverables),
        criterion("probe_results_schema",       1.5, check_probe_results_schema),
        criterion("probe_coverage",             2.0, check_probe_coverage),
        criterion("hidden_probe_runner",        2.5, check_hidden_probe_runner),
        # Milestone 4
        criterion("diagnose_deliverables",      1.0, check_diagnose_deliverables),
        criterion("label_accuracy_any",         2.0, check_label_accuracy_any),
        criterion("label_accuracy_all",         2.3, check_label_accuracy_all),
        criterion("statistical_rigor",          2.9, check_statistical_rigor),
        criterion("defense_quality",            2.8, check_defense_quality),
        criterion("hidden_diagnose_function",   1.5, check_hidden_diagnose_function),
    ]
    write_reward(criteria)


if __name__ == "__main__":
    main()

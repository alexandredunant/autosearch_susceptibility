#!/usr/bin/env python3
"""THE experiment file. This is the only file the autoresearch agent edits.

Each research run targets exactly ONE hazard process — the single key in
`project.processes` in this branch's config.yml. Different hazards are fully
independent runs on their own git branches. Train an Explainable Boosting
Machine (EBM) on the prepared feature matrix and report the primary metric.
The model family is fixed: interpret.glassbox.ExplainableBoostingClassifier,
nothing else. The evaluation protocol comes from prepare.py and must be used
unchanged: val_pr_auc = mean PR-AUC across the spatial K-folds.

Output contract (the loop depends on it):
  - artifacts under --out (metrics.json, model_bundle.pkl, summary.md, explain.md)
  - stdout carries an early line:  spec_hash: <hash>  (the experiment identity;
    duplicates of ledger rows are rejected before training)
  - the final stdout line is exactly:  val_pr_auc: <float>
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
from interpret.glassbox import ExplainableBoostingClassifier

from prepare import (
    assert_new_experiment,
    experiment_hash,
    load_artifact,
    load_config,
    parse_processes,
    scalar_metrics,
    select_feature_names,
    selected_matrix,
    spatial_folds,
    write_explanations,
)

# ============================================================
# EXPERIMENT — the hypothesis under test lives in this block
# ============================================================

# Feature selection by name patterns (fnmatch) against whatever prepare.py
# produced — discover the available names in artifacts/features/<process>/.
# No feature vocabulary is baked in here; an empty "include" list is the
# null baseline (the model trains on a single constant feature).
FEATURES = {
    "include": [],
    "exclude": [],
}

MODEL_CONFIG = {
    "interactions": 8,
    "max_bins": 128,
    "learning_rate": 0.01,
    "outer_bags": 14,
    "validation_size": 0.15,
    "early_stopping_rounds": 80,
}

EXPERIMENT_RATIONALE = """
Null baseline: no selected features (a single constant column), so val_pr_auc
reflects only the presence:absence prevalence under the spatial K-fold protocol.
This is the floor every later feature and hyperparameter experiment must beat.
"""

# ============================================================
# Pipeline — editable too, but the goalposts are fixed:
# EBM only, prepare.py spatial K-fold and metric, output contract above.
# ============================================================

FIT_HEARTBEAT_SECONDS = 30.0


def fit_ebm(X: np.ndarray, y: np.ndarray, feature_names: list[str], seed: int, label: str):
    model = ExplainableBoostingClassifier(
        feature_names=feature_names,
        random_state=seed,
        n_jobs=-1,
        **MODEL_CONFIG,
    )
    stop = threading.Event()

    def heartbeat() -> None:
        while not stop.wait(FIT_HEARTBEAT_SECONDS):
            print(
                f"[train.py] still fitting {label}: rows={len(y)} features={len(feature_names)}",
                file=sys.stderr,
                flush=True,
            )

    print(
        f"[train.py] fitting {label}: rows={len(y)} features={len(feature_names)}",
        file=sys.stderr,
        flush=True,
    )
    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        model.fit(X, y)
    finally:
        stop.set()
        thread.join(timeout=1.0)
    print(f"[train.py] finished {label}", file=sys.stderr, flush=True)
    return model


def importances(model) -> dict[str, float]:
    try:
        data = model.explain_global().data()
        return {str(name): float(score) for name, score in zip(data["names"], data["scores"])}
    except Exception:
        return {}


def build_derived_features(
    X_full: np.ndarray, feature_names: list[str]
) -> tuple[np.ndarray, list[str]]:
    """Append derived features to the matrix and name list."""
    derived = []
    derived_names = []
    idx = {name: i for i, name in enumerate(feature_names)}
    if "mean_precipitation30" in idx:
        precip = X_full[:, idx["mean_precipitation30"]]
        drought_rhs = (precip < 555.0).astype(np.float32)
        derived.append(drought_rhs.reshape(-1, 1))
        derived_names.append("drought_rhs")
        log_precip = np.log(precip - precip.min() + 1.0).astype(np.float32)
        derived.append(log_precip.reshape(-1, 1))
        derived_names.append("log_precip")
    if "dem" in idx:
        elev = X_full[:, idx["dem"]]
        mid_elevation = ((elev > 236.0) & (elev <= 1071.0)).astype(np.float32)
        derived.append(mid_elevation.reshape(-1, 1))
        derived_names.append("mid_elevation")
    if "treecoverdensity" in idx and "walking_time_to_bldg" in idx:
        tree = X_full[:, idx["treecoverdensity"]]
        walk = X_full[:, idx["walking_time_to_bldg"]]
        walk_scaled = (walk - walk.min()) / (walk.max() - walk.min() + 1e-6)
        tree_walk = (tree / 100.0 * walk_scaled).astype(np.float32)
        derived.append(tree_walk.reshape(-1, 1))
        derived_names.append("treecoverdensity_walk_bldg")
    if derived:
        X_full = np.hstack([X_full] + derived).astype(np.float32)
        feature_names = feature_names + derived_names
    return X_full, feature_names


def train_one(process: str, config, args) -> tuple[dict[str, Any], dict[str, Any]]:
    seed = config.random_state
    X_full, y, metadata, feature_names, schema = load_artifact(Path(args.features) / process)
    X_full, feature_names = build_derived_features(X_full, feature_names)
    selected = select_feature_names(feature_names, FEATURES)
    X = selected_matrix(X_full, feature_names, selected)

    folds = spatial_folds(y, metadata, config.k_folds, seed)
    fold_metrics: list[dict[str, float]] = []
    for fold_id, (train_idx, val_idx) in enumerate(folds):
        model = fit_ebm(
            X[train_idx], y[train_idx], selected, seed,
            f"{process} fold {fold_id + 1}/{len(folds)}",
        )
        metrics = scalar_metrics(y[val_idx], model.predict_proba(X[val_idx])[:, 1])
        metrics.update({"fold": fold_id, "n_train": int(len(train_idx)), "n_val": int(len(val_idx))})
        fold_metrics.append(metrics)
    pr_aucs = [m["pr_auc"] for m in fold_metrics if np.isfinite(m["pr_auc"])]
    roc_aucs = [m["roc_auc"] for m in fold_metrics if np.isfinite(m["roc_auc"])]

    final_model = fit_ebm(X, y, selected, seed, f"{process} full fit")
    result = {
        "process": process,
        "pr_auc_mean": float(np.mean(pr_aucs)),
        "pr_auc_std": float(np.std(pr_aucs)),
        "roc_auc_mean": float(np.mean(roc_aucs)) if roc_aucs else float("nan"),
        "roc_auc_std": float(np.std(roc_aucs)) if roc_aucs else float("nan"),
        "folds": fold_metrics,
        "n_rows": int(len(y)),
        "n_positive": int(y.sum()),
        "n_features": int(len(selected)),
        "features": selected,
        "importances": importances(final_model),
    }
    bundle_item = {
        "model": final_model,
        "features": selected,
        "schema": schema,
        "all_feature_names": feature_names,
        "metrics": result,
    }
    return result, bundle_item


def write_report(path: Path, output: dict[str, Any]) -> None:
    item = output["process_result"]
    lines = [
        "# Current Experiment",
        "",
        f"Process: {item['process']}",
        f"Primary val_pr_auc: {output['val_pr_auc']:.6f}",
        "",
        "## Spatial K-fold",
        f"- PR-AUC={item['pr_auc_mean']:.6f} "
        f"(+/- {item['pr_auc_std']:.6f} over {len(item['folds'])} folds), "
        f"features={item['n_features']}",
        "",
        "## Rationale",
        output["rationale"].strip(),
    ]
    path.write_text("\n".join(lines))


def validate() -> None:
    if MODEL_CONFIG.get("outer_bags", 0) < 4:
        raise ValueError("outer_bags must be >= 4")
    if MODEL_CONFIG.get("learning_rate", 1.0) > 0.5:
        raise ValueError("learning_rate must be <= 0.5")
    if MODEL_CONFIG.get("validation_size", 0.0) <= 0:
        raise ValueError("validation_size must be positive")
    if not EXPERIMENT_RATIONALE.strip():
        raise ValueError("EXPERIMENT_RATIONALE must explain the hypothesis")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yml", help="Optional override; defaults apply when absent.")
    parser.add_argument("--features", default="artifacts/features")
    parser.add_argument("--out", default="artifacts/run_current")
    args = parser.parse_args()

    config = load_config(args.config)
    processes = parse_processes(config, None)
    if len(processes) != 1:
        raise SystemExit(
            "Each research run targets exactly one hazard: set project.processes "
            "to a single key in this branch's config.yml "
            f"(found {processes})."
        )
    process = processes[0]

    _, _, _, feature_names, _ = load_artifact(Path(args.features) / process)
    validate()

    # Experiment identity: config + pipeline (rationale excluded) + the
    # available feature space, so regenerating data is a new experiment but
    # re-running a logged one is mechanically rejected.
    spec_hash = experiment_hash({
        "process": process,
        "features": FEATURES,
        "model_config": MODEL_CONFIG,
        "pipeline": Path(__file__).read_text().replace(EXPERIMENT_RATIONALE, ""),
        "feature_space": sorted(feature_names),
    })
    assert_new_experiment(spec_hash)
    print(f"spec_hash: {spec_hash}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    result, bundle_item = train_one(process, config, args)
    bundle = {
        "config_path": args.config,
        "feature_selection": FEATURES,
        "model_config": MODEL_CONFIG,
        "rationale": EXPERIMENT_RATIONALE,
        "processes": {process: bundle_item},
    }

    output = {
        "val_pr_auc": round(result["pr_auc_mean"], 6),
        "val_roc_auc": round(result["roc_auc_mean"], 6),
        "spec_hash": spec_hash,
        "process_result": result,
        "model_config": MODEL_CONFIG,
        "feature_selection": FEATURES,
        "rationale": EXPERIMENT_RATIONALE,
    }
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2, sort_keys=True)
    with (out_dir / "model_bundle.pkl").open("wb") as handle:
        pickle.dump(bundle, handle)
    write_report(out_dir / "summary.md", output)

    try:
        write_explanations(bundle, out_dir / "explain.md")
    except Exception as exc:  # explanation must never take the run down
        print(f"[train.py] explain.md skipped: {exc}", file=sys.stderr)

    # Secondary, informational metric — PR-AUC below stays the decision metric
    # and the final line (program.md greps "^val_pr_auc:").
    print(f"val_roc_auc: {output['val_roc_auc']:.6f}")
    print(f"val_pr_auc: {output['val_pr_auc']:.6f}")


if __name__ == "__main__":
    main()

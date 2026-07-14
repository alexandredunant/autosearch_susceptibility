#!/usr/bin/env python3
"""Fixed utilities for the autoresearch loop. The agent must never edit this file.

Everything that is not the experiment lives here, mirroring
karpathy/autoresearch's prepare.py:
1. Data contract + configuration: hazard processes and predictors are
   inferred from file naming (see below); author settings come from an
   optional config.yml with code defaults.
2. Data preparation CLI: hazard-occurrence POINTS (data/points_<key>.geojson)
   plus static predictor GRIDS (data/grids/*.tif) become per-process feature
   matrices under artifacts/features/. Non-events are GENERATED following the
   absence-sampling protocol of Moreno et al. (2025): domain mask, exclusion
   buffer around known events, fixed presence:absence ratio, fixed seed.
3. Fixed evaluation protocol: spatial K-fold cross-validation (KMeans blocks
   on coordinates) and the val_pr_auc metric that train.py must use
   unchanged — these are the goalposts of the search.
4. EBM explanation: explain.md (term importances + TalkToEBM graph-to-text)
   so every experiment's model stays inspectable.
5. Deliverables: --predict-map exports susceptibility GeoTIFFs from the best
   model; --plot-progress draws the search trajectory from the ledger.

Data contract (hazard-agnostic, inferred from naming):
  data/points_<key>.geojson   one hazard process per file: event POINTS
  data/grids/*.tif            static predictor rasters; feature name = file
                              stem; 'cat_' stems are categorical (one-hot);
                              'dem.tif' (or the first grid) defines the
                              domain and the output resolution
  data/grids/mask_exclude.tif optional; nonzero cells are excluded from the
                              sampling domain (trivial terrain, unsurveyed)
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import os
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

# pip-installed rasterio wheels bundle their own PROJ database; a conda env's
# PROJ_DATA pointing at an older proj.db breaks every CRS lookup. Prefer the
# bundled data when it exists (no-op for conda-installed rasterio).
_spec = importlib.util.find_spec("rasterio")
if _spec and _spec.origin:
    _bundled_proj = Path(_spec.origin).parent / "proj_data"
    if _bundled_proj.exists():
        os.environ["PROJ_DATA"] = str(_bundled_proj)
        os.environ.pop("PROJ_LIB", None)

import geopandas as gpd  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
import yaml  # noqa: E402
from rasterio.transform import xy as transform_xy  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

log = logging.getLogger("prepare")

# ============================================================
# Configuration — code defaults, optional config.yml override
# ============================================================

REPO_ROOT = Path(__file__).resolve().parent
POINTS_PATTERN = "points_*.geojson"
EXCLUDE_MASK_NAME = "mask_exclude.tif"
LEDGER_PATH = Path("artifacts/experiments/experiments.tsv")
BEST_SCORE_PATH = Path("artifacts/experiments/best_score.txt")
LEDGER_COLUMNS = ("iteration", "commit", "val_pr_auc", "val_roc_auc", "delta", "status",
                  "process_scores", "description", "spec_hash")
NULL_FEATURE_NAME = "__null_feature__"


@dataclass(frozen=True)
class ProjectConfig:
    name: str
    data_dir: Path
    grids_dir: Path
    artifact_dir: Path
    processes: tuple[str, ...]
    random_state: int
    # Non-event (absence) generation, after Moreno et al. (2025):
    absence_ratio: float      # absences sampled per presence
    event_buffer_m: float     # exclusion radius around known events
    # Fixed evaluation protocol:
    k_folds: int              # spatial K-fold blocks
    # Search schedule (author-owned; the agent reads it, never changes it):
    phase_feature: int
    phase_hyper: int
    discard_budget: int


def _resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def infer_processes(data_dir: Path) -> tuple[str, ...]:
    """One hazard process per data/points_<key>.geojson file."""
    keys = tuple(
        path.stem[len("points_"):] for path in sorted(data_dir.glob(POINTS_PATTERN))
    )
    if not keys:
        raise FileNotFoundError(f"No {POINTS_PATTERN} event files found in {data_dir}")
    return keys


def load_config(path: str | Path = "config.yml") -> ProjectConfig:
    """Load project config; without a config file every setting falls back to defaults."""
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = REPO_ROOT / config_path
    payload: dict[str, Any] = {}
    if config_path.exists():
        payload = yaml.safe_load(config_path.read_text()) or {}
    project = payload.get("project", {})
    sampling = payload.get("sampling", {})
    search = payload.get("search", {})
    data_dir = _resolve(REPO_ROOT, project.get("data_dir", "data"))
    return ProjectConfig(
        name=str(project.get("name", "hazard_autoresearch")),
        data_dir=data_dir,
        grids_dir=_resolve(REPO_ROOT, project.get("grids_dir", "data/grids")),
        artifact_dir=_resolve(REPO_ROOT, project.get("artifact_dir", "artifacts")),
        processes=tuple(project.get("processes", ())) or infer_processes(data_dir),
        random_state=int(project.get("random_state", 42)),
        absence_ratio=float(sampling.get("absence_ratio", 5.0)),
        event_buffer_m=float(sampling.get("event_buffer_m", 150.0)),
        k_folds=int(sampling.get("k_folds", 5)),
        phase_feature=int(search.get("phase_feature", 10)),
        phase_hyper=int(search.get("phase_hyper", 20)),
        discard_budget=int(search.get("discard_budget", 30)),
    )


def parse_processes(config: ProjectConfig, value: str | None) -> list[str]:
    keys = config.processes if not value or value == "all" else tuple(
        item.strip() for item in value.split(",") if item.strip()
    )
    missing = [key for key in keys if key not in config.processes]
    if missing:
        raise KeyError(f"Unknown process key(s): {missing}. Available: {sorted(config.processes)}")
    return list(keys)


# ============================================================
# Fixed evaluation protocol — the goalposts of the search
# ============================================================


def scalar_metrics(y_true: np.ndarray, prob: np.ndarray) -> dict[str, float]:
    out = {"pr_auc": float("nan"), "roc_auc": float("nan"), "prevalence": float(np.mean(y_true))}
    if len(np.unique(y_true)) == 2:
        out["pr_auc"] = float(average_precision_score(y_true, prob))
        out["roc_auc"] = float(roc_auc_score(y_true, prob))
    return out


def spatial_folds(
    y: np.ndarray, metadata: pd.DataFrame, k: int, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Spatial K-fold: KMeans blocks on coordinates, each block once as validation.

    Generalization to unseen terrain is the primary goalpost, so the model is
    always validated on locations spatially disjoint from its training data.
    Blocks whose validation part is single-class are skipped.
    """
    xy = metadata[["x", "y"]].to_numpy(dtype=np.float64)
    labels = KMeans(n_clusters=k, random_state=seed, n_init=10).fit_predict(xy)
    folds = []
    for block in range(k):
        val_idx = np.flatnonzero(labels == block)
        train_idx = np.flatnonzero(labels != block)
        if len(np.unique(y[val_idx])) == 2 and len(np.unique(y[train_idx])) == 2:
            folds.append((train_idx, val_idx))
    if len(folds) < 2:
        raise ValueError("Fewer than 2 usable spatial folds; check the sample")
    return folds


# ============================================================
# Experiment identity — mechanical duplicate rejection
# ============================================================


def experiment_hash(spec: dict[str, Any]) -> str:
    """Deterministic identity of an experiment specification."""
    payload = json.dumps(spec, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def assert_new_experiment(spec_hash: str, ledger_path: str | Path = LEDGER_PATH) -> None:
    """Refuse to run an experiment whose spec_hash is already in the ledger.

    Two identical experiments must never exist: this is the mechanical guard
    against repeat/infinite loops, independent of the agent's own memory.
    """
    ledger = Path(ledger_path)
    if not ledger.exists():
        return
    lines = ledger.read_text().strip().splitlines()
    if not lines:
        return
    header = lines[0].split("\t")
    if "spec_hash" not in header:
        return
    col = header.index("spec_hash")
    for line in lines[1:]:
        parts = line.split("\t")
        if len(parts) > col and parts[col] == spec_hash:
            raise RuntimeError(
                f"Duplicate experiment: spec_hash {spec_hash} already logged in "
                f"{ledger} (iteration {parts[0]}). Design a different experiment."
            )


def _looks_hex(value: str, min_len: int, max_len: int) -> bool:
    return (min_len <= len(value) <= max_len
            and all(c in "0123456789abcdef" for c in value))


def log_experiment(
    process: str,
    commit: str,
    score: float,
    status: str,
    description: str,
    spec_hash: str,
    roc_auc: float = float("nan"),
    ledger_path: Path = LEDGER_PATH,
    best_score_path: Path = BEST_SCORE_PATH,
) -> str:
    """Append one mechanically formatted row to the experiment ledger.

    The agent supplies the values; this function owns the bytes. Iteration
    numbering, delta arithmetic, tab separators, and best-score bookkeeping
    are computed here so no session can hand-mangle the TSV. Returns the row.
    """
    if status not in ("baseline", "keep", "discard", "crash"):
        raise SystemExit(f"status must be baseline|keep|discard|crash, got '{status}'")
    if not _looks_hex(commit, 7, 40):
        raise SystemExit(f"--commit '{commit}' does not look like a git hash")
    if not _looks_hex(spec_hash, 12, 12):
        raise SystemExit(f"--spec-hash '{spec_hash}' must be the 12-char hash from run.log")
    description = " ".join(description.split())
    if not description:
        raise SystemExit("--description must not be empty")

    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    if not ledger_path.exists() or not ledger_path.read_text().strip():
        ledger_path.write_text("\t".join(LEDGER_COLUMNS) + "\n")
    iteration = len(ledger_path.read_text().strip().splitlines()) - 1

    best = float(best_score_path.read_text()) if best_score_path.exists() else None
    delta = 0.0 if best is None else score - best
    if status == "keep" and best is not None and delta < 0.001:
        raise SystemExit(
            f"status 'keep' requires score >= best + 0.001 (score {score:.6f}, "
            f"best {best:.6f}); log this as 'discard'"
        )
    if status in ("baseline", "keep"):
        best_score_path.write_text(f"{score:.6f}\n")

    row = "\t".join((
        str(iteration), commit, f"{score:.6f}", f"{roc_auc:.6f}", f"{delta:+.6f}", status,
        f"{process}={score:.6f}", description, spec_hash,
    ))
    with ledger_path.open("a") as handle:
        handle.write(row + "\n")
    return row


# ============================================================
# Feature matrices — persistence and name-pattern selection
# ============================================================


def save_artifact(
    out_dir: Path,
    *,
    X: np.ndarray,
    y: np.ndarray,
    metadata: pd.DataFrame,
    feature_names: list[str],
    schema: dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "matrix.npz", X=X, y=y, feature_names=np.array(feature_names, dtype=object))
    metadata.to_csv(out_dir / "metadata.csv", index=False)
    (out_dir / "schema.json").write_text(json.dumps(schema, indent=2, sort_keys=True))


def load_artifact(process_dir: Path) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, list[str], dict[str, Any]]:
    matrix_path = process_dir / "matrix.npz"
    if not matrix_path.exists():
        raise FileNotFoundError(f"Missing prepared matrix: {matrix_path}. Run prepare.py first.")
    data = np.load(matrix_path, allow_pickle=True)
    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.int8)
    feature_names = data["feature_names"].tolist()
    metadata = pd.read_csv(process_dir / "metadata.csv")
    schema = json.loads((process_dir / "schema.json").read_text())
    return X, y, metadata, feature_names, schema


def select_feature_names(feature_names: list[str], selection: dict[str, Any]) -> list[str]:
    """Select features by fnmatch name patterns — no built-in vocabulary.

    A name is selected when it matches any 'include' pattern and no 'exclude'
    pattern. An empty 'include' list is the intentional null baseline and
    yields the single constant null feature.
    """
    include = list(selection.get("include", []))
    exclude = list(selection.get("exclude", []))
    # An exclude pattern that removes nothing is a no-op: it perturbs the spec
    # text (and thus spec_hash) without changing the model the experiment
    # trains, letting an identical experiment masquerade as new. Reject dead
    # patterns so every logged experiment is a genuine change of the feature set.
    dead = [p for p in exclude if not any(fnmatch(name, p) for name in feature_names)]
    if dead:
        raise ValueError(
            f"exclude patterns match no available feature: {dead}. Every exclude "
            "must remove at least one real feature — drop the no-op pattern or "
            "choose a different experiment axis (see program.md)."
        )
    selected = [
        name
        for name in feature_names
        if any(fnmatch(name, pattern) for pattern in include)
        and not any(fnmatch(name, pattern) for pattern in exclude)
    ]
    if include and not selected:
        raise ValueError(
            "FEATURES matched zero available features; an empty 'include' list "
            "is the explicit null baseline"
        )
    return selected or [NULL_FEATURE_NAME]


def selected_matrix(
    X: np.ndarray,
    feature_names: list[str],
    selected: list[str],
    *,
    strict: bool = True,
) -> np.ndarray:
    """Column-subset X to the selected names; the null feature is a zero column.

    With strict=False, selected names absent from feature_names also become
    zero columns (one-hot levels can be missing from a prediction block).
    """
    index = {name: i for i, name in enumerate(feature_names)}
    missing = [name for name in selected if name != NULL_FEATURE_NAME and name not in index]
    if missing and strict:
        raise KeyError(f"Selected features not present in matrix: {missing[:10]}")
    columns = []
    for name in selected:
        if name in index:
            columns.append(X[:, [index[name]]].astype(np.float32))
        else:
            columns.append(np.zeros((X.shape[0], 1), dtype=np.float32))
    return np.hstack(columns).astype(np.float32)


# ============================================================
# Static predictor grids
# ============================================================


def discover_grids(grids_dir: Path) -> dict[str, Path]:
    """Predictor rasters by feature name (file stem); the exclusion mask is not a feature."""
    grids = {
        path.stem: path
        for path in sorted(grids_dir.glob("*.tif"))
        if path.name != EXCLUDE_MASK_NAME
    }
    if not grids:
        raise FileNotFoundError(
            f"No predictor rasters (*.tif) in {grids_dir}. The static pipeline "
            "needs at least one grid (e.g. dem.tif)."
        )
    return grids


def is_categorical(name: str) -> bool:
    return name.startswith("cat_")


def reference_grid(grids: dict[str, Path]) -> Path:
    """The grid that defines the sampling domain and the prediction resolution:
    'dem' when present, else the first grid alphabetically."""
    return grids.get("dem", grids[sorted(grids)[0]])


def valid_domain(grids: dict[str, Path], grids_dir: Path) -> tuple[np.ndarray, Any, Any]:
    """Boolean mask of sampleable cells on the reference grid, its transform and CRS.

    Valid = reference grid has data, minus optional mask_exclude.tif nonzero cells.
    """
    ref = reference_grid(grids)
    with rasterio.open(ref) as src:
        band = src.read(1, masked=True)
        mask = ~np.ma.getmaskarray(band)
        if src.nodata is None and np.issubdtype(band.dtype, np.floating):
            mask &= np.isfinite(band.filled(np.nan))
        transform, crs = src.transform, src.crs
    exclude_path = grids_dir / EXCLUDE_MASK_NAME
    if exclude_path.exists():
        with rasterio.open(exclude_path) as src:
            exclude = src.read(1, masked=True).filled(0)
        if exclude.shape != mask.shape:
            raise ValueError(f"{EXCLUDE_MASK_NAME} shape differs from the reference grid")
        mask &= exclude == 0
    if not mask.any():
        raise ValueError("Sampling domain is empty (reference grid all nodata/excluded)")
    return mask, transform, crs


def random_points_in_domain(
    n: int, mask: np.ndarray, transform, crs, rng: np.random.Generator
) -> gpd.GeoSeries:
    """Uniform random points within valid cells (jittered inside each cell)."""
    rows, cols = np.nonzero(mask)
    pick = rng.choice(len(rows), size=n, replace=True)
    xs, ys = transform_xy(transform, rows[pick], cols[pick], offset="center")
    xs = np.asarray(xs) + (rng.random(n) - 0.5) * transform.a
    ys = np.asarray(ys) + (rng.random(n) - 0.5) * transform.e
    return gpd.GeoSeries(gpd.points_from_xy(xs, ys), crs=crs)


def sample_grids(points: gpd.GeoSeries, grids: dict[str, Path]) -> pd.DataFrame:
    """Sample every predictor raster at the given points (reprojected per raster).

    Numeric grids give one float column; categorical grids ('cat_' stems) give
    codes to be one-hot encoded downstream. Nodata becomes NaN.
    """
    out: dict[str, np.ndarray] = {}
    for name, path in grids.items():
        with rasterio.open(path) as src:
            pts = points.to_crs(src.crs)
            coords = [(geom.x, geom.y) for geom in pts]
            values = np.array([v[0] for v in src.sample(coords)], dtype=np.float64)
            if src.nodata is not None:
                values[values == src.nodata] = np.nan
        out[name] = values
    return pd.DataFrame(out, index=points.index)


def encode_features(sampled: pd.DataFrame) -> pd.DataFrame:
    """Numeric columns as float32; categorical ('cat_') columns one-hot encoded."""
    parts: list[pd.DataFrame] = []
    for name in sampled.columns:
        if is_categorical(name):
            codes = sampled[name].map(
                lambda v: "__MISSING__" if pd.isna(v) else str(int(v))
            )
            onehot = pd.get_dummies(codes, prefix=f"{name}_", prefix_sep="", dtype=np.float32)
            parts.append(onehot)
        else:
            parts.append(sampled[[name]].astype(np.float32))
    return pd.concat(parts, axis=1)


# ============================================================
# Non-event sampling — the Moreno et al. (2025) protocol, static form
# ============================================================


def load_points(config: ProjectConfig, key: str) -> gpd.GeoDataFrame:
    path = config.data_dir / f"points_{key}.geojson"
    points = gpd.read_file(path)
    if not (points.geometry.geom_type == "Point").all():
        raise ValueError(f"{path}: expected Point geometries only")
    return points


def sample_absences(
    presences: gpd.GeoSeries,
    n_absences: int,
    *,
    domain_mask: np.ndarray,
    transform,
    crs,
    buffer_m: float,
    rng: np.random.Generator,
    max_tries: int = 50,
) -> gpd.GeoSeries:
    """Random absence locations in the domain, >= buffer_m from any presence.

    Non-events are generated, not observed: random locations in the valid
    domain (reference grid minus exclusion mask), kept away from every known
    event, at a fixed presence:absence ratio, fully seeded.
    """
    presence_xy = np.column_stack([presences.to_crs(crs).x, presences.to_crs(crs).y])
    tree = cKDTree(presence_xy)
    kept: list = []
    for _ in range(max_tries):
        need = n_absences - len(kept)
        if need <= 0:
            break
        candidates = random_points_in_domain(
            int(np.ceil(need * 1.5)), domain_mask, transform, crs, rng
        )
        distances, _ = tree.query(np.column_stack([candidates.x, candidates.y]))
        kept.extend(candidates[distances >= buffer_m][:need])
    if len(kept) < n_absences:
        raise ValueError(
            f"Could only place {len(kept)}/{n_absences} absences with a "
            f"{buffer_m} m event buffer; domain too small or buffer too large"
        )
    return gpd.GeoSeries(kept, crs=crs)


def build_sample(
    points: gpd.GeoDataFrame,
    config: ProjectConfig,
    *,
    domain_mask: np.ndarray,
    transform,
    crs,
    grids: dict[str, Path],
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Presences + generated absences -> (encoded features, labels, metadata).

    Presences falling on nodata cells of any grid are dropped (outside the
    mapped domain).
    """
    rng = np.random.default_rng(config.random_state)
    presences = points.geometry.to_crs(crs)

    n_absences = int(round(len(presences) * config.absence_ratio))
    absences = sample_absences(
        presences, n_absences,
        domain_mask=domain_mask, transform=transform, crs=crs,
        buffer_m=config.event_buffer_m, rng=rng,
    )

    geometry = gpd.GeoSeries(
        pd.concat([presences, absences], ignore_index=True), crs=crs
    )
    y = np.concatenate([
        np.ones(len(presences), dtype=np.int8),
        np.zeros(len(absences), dtype=np.int8),
    ])
    sampled = sample_grids(geometry, grids)

    # Drop rows with any nodata predictor (presences off-map, edge absences).
    valid = ~sampled.isna().any(axis=1).to_numpy()
    sampled, geometry, y = sampled[valid], geometry[valid].reset_index(drop=True), y[valid]
    if y.sum() == 0 or y.sum() == len(y):
        raise ValueError("Sample degenerated to a single class after nodata filtering")

    encoded = encode_features(sampled)
    metadata = pd.DataFrame({"x": geometry.x, "y": geometry.y, "label": y.astype(int)})
    return encoded, y, metadata


def prepare_one(config: ProjectConfig, key: str, out: Path) -> dict:
    grids = discover_grids(config.grids_dir)
    domain_mask, transform, crs = valid_domain(grids, config.grids_dir)
    points = load_points(config, key)
    encoded, y, metadata = build_sample(
        points, config,
        domain_mask=domain_mask, transform=transform, crs=crs, grids=grids,
    )
    schema = {
        "process": key,
        "grids": sorted(grids),
        "crs": str(crs),
        "rows": int(len(y)),
        "positives": int(y.sum()),
        "absence_ratio": config.absence_ratio,
        "event_buffer_m": config.event_buffer_m,
        "k_folds": config.k_folds,
    }
    out_dir = out / key
    save_artifact(
        out_dir,
        X=encoded.to_numpy(dtype=np.float32), y=y, metadata=metadata,
        feature_names=encoded.columns.tolist(), schema=schema,
    )
    return {
        "process": key,
        "rows": int(len(y)),
        "positives": int(y.sum()),
        "n_features": int(encoded.shape[1]),
        "out_dir": str(out_dir),
    }


# ============================================================
# EBM explanation — feature importances + TalkToEBM text
# ============================================================


def _t2ebm_graphs():
    # t2ebm instantiates an OpenAI client at import time; the offline
    # graph-to-text API works fine with a placeholder key.
    os.environ.setdefault("OPENAI_API_KEY", "sk-placeholder-t2ebm-offline")
    from t2ebm import graphs

    return graphs


def term_importance_table(model, top_n: int = 20) -> list[tuple[str, float]]:
    names = list(model.term_names_)
    scores = [float(v) for v in model.term_importances()]
    ranked = sorted(zip(names, scores), key=lambda kv: kv[1], reverse=True)
    return ranked[:top_n]


def graph_texts(model, top_n: int = 6, max_tokens: int = 1500) -> list[tuple[str, str]]:
    """TalkToEBM text renderings of the highest-importance univariate shape functions."""
    graphs = _t2ebm_graphs()
    scores = model.term_importances()
    # Zero-importance terms have constant/degenerate graphs that can hang the
    # t2ebm simplifier (e.g. the null-baseline constant feature) — skip them.
    univariate = [
        i for i, term in enumerate(model.term_features_)
        if len(term) == 1 and float(scores[i]) > 1e-12
    ]
    ranked = sorted(univariate, key=lambda i: float(scores[i]), reverse=True)[:top_n]
    out: list[tuple[str, str]] = []
    for index in ranked:
        name = str(model.term_names_[index])
        try:
            graph = graphs.extract_graph(model, index)
            graph = graphs.simplify_graph(graph, min_variation_per_cent=0.04)
            out.append((name, graphs.graph_to_text(graph, max_tokens=max_tokens)))
        except Exception as exc:
            out.append((name, f"(graph-to-text failed: {exc})"))
    return out


def write_explanations(bundle: dict[str, Any], out_path: Path, *, top_terms: int = 20, top_graphs: int = 6) -> None:
    """Write explain.md for a train.py model bundle."""
    lines = ["# Model Explanation", ""]
    for process_key, item in bundle["processes"].items():
        model = item["model"]
        lines += [f"## {process_key}", "", "### Term importances (mean absolute score)", ""]
        for name, score in term_importance_table(model, top_terms):
            lines.append(f"- {name}: {score:.5f}")
        lines.append("")
        try:
            texts = graph_texts(model, top_graphs)
        except Exception as exc:
            texts = []
            lines += [f"(TalkToEBM unavailable: {exc})", ""]
        for name, text in texts:
            lines += [f"### Shape of `{name}`", "", "```", text.strip(), "```", ""]
    out_path.write_text("\n".join(lines))
    log.info("Wrote %s", out_path)


# ============================================================
# Deliverables — susceptibility GeoTIFFs and the progress figure
# ============================================================


def predict_grid(
    model,
    selected_features: list[str],
    grids: dict[str, Path],
    grids_dir: Path,
    out_path: Path,
    *,
    block_rows: int = 256,
) -> None:
    """Predict susceptibility over the reference grid and write a GeoTIFF."""
    mask, transform, crs = valid_domain(grids, grids_dir)
    ref = reference_grid(grids)
    with rasterio.open(ref) as src:
        height, width = src.height, src.width
    result = np.full((height, width), np.nan, dtype=np.float32)

    readers = {name: rasterio.open(path) for name, path in grids.items()}
    try:
        for row0 in range(0, height, block_rows):
            rows = slice(row0, min(row0 + block_rows, height))
            block_mask = mask[rows]
            if not block_mask.any():
                continue
            r_idx, c_idx = np.nonzero(block_mask)
            xs, ys = transform_xy(transform, r_idx + row0, c_idx, offset="center")
            sampled: dict[str, np.ndarray] = {}
            for name, reader in readers.items():
                pts = gpd.GeoSeries(gpd.points_from_xy(xs, ys), crs=crs).to_crs(reader.crs)
                values = np.array(
                    [v[0] for v in reader.sample([(g.x, g.y) for g in pts])], dtype=np.float64
                )
                if reader.nodata is not None:
                    values[values == reader.nodata] = np.nan
                sampled[name] = values
            encoded = encode_features(pd.DataFrame(sampled))
            # strict=False: one-hot levels absent from this block become zero
            # columns, keeping the column order the model was trained on.
            X = selected_matrix(
                np.nan_to_num(encoded.to_numpy(dtype=np.float32)),
                encoded.columns.tolist(),
                selected_features,
                strict=False,
            )
            prob = model.predict_proba(X)[:, 1].astype(np.float32)
            block = result[rows]
            block[r_idx, c_idx] = prob
            result[rows] = block
    finally:
        for reader in readers.values():
            reader.close()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff", "height": height, "width": width, "count": 1,
        "dtype": "float32", "crs": crs, "transform": transform,
        "nodata": np.nan, "compress": "deflate",
    }
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(result, 1)


def predict_maps(config: ProjectConfig, model_path: Path, out_dir: Path) -> None:
    """Export susceptibility_<key>.tif for every process in the model bundle."""
    import pickle

    grids = discover_grids(config.grids_dir)
    with model_path.open("rb") as handle:
        bundle = pickle.load(handle)
    for process, item in bundle["processes"].items():
        out_path = out_dir / f"susceptibility_{process}.tif"
        predict_grid(item["model"], item["features"], grids, config.grids_dir, out_path)
        print(f"Wrote {out_path}")


def plot_progress(tsv: Path, out: Path) -> None:
    """Search trajectory from the experiment ledger (karpathy-style progress.png)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = pd.read_csv(tsv, sep="\t")
    if rows.empty:
        raise SystemExit(f"No experiments logged yet in {tsv}")
    rows["iteration"] = rows["iteration"].astype(int)
    rows = rows.sort_values("iteration")

    best_iter, best_val = [], []
    best = float("-inf")
    for _, row in rows.iterrows():
        if row["status"] in ("keep", "baseline") and row["val_pr_auc"] > best:
            best = float(row["val_pr_auc"])
            best_iter.append(int(row["iteration"]))
            best_val.append(best)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.step([*best_iter, rows["iteration"].max()], [*best_val, best_val[-1]],
            where="post", color="#0072B2", lw=2, label="best so far", zorder=2)
    for status, marker, color, label in [
        ("keep", "o", "#009E73", "kept"),
        ("discard", "x", "#D55E00", "discarded"),
        ("crash", "x", "#999999", "crashed"),
        ("baseline", "s", "#999999", "null baseline"),
    ]:
        sub = rows[rows["status"] == status]
        if len(sub):
            ax.scatter(sub["iteration"], sub["val_pr_auc"], marker=marker,
                       color=color, s=45, label=label, zorder=3)
    ax.set_xlabel("experiment iteration")
    ax.set_ylabel("val_pr_auc")
    ax.set_title(f"autoresearch progress — best {best_val[-1]:.4f} "
                 f"({int((rows['status'] == 'keep').sum())} kept / {len(rows)} logged)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    print(f"Wrote {out}")


# ============================================================
# CLI
# ============================================================


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="config.yml", help="Optional override; defaults apply when absent.")
    parser.add_argument("--process", default=None, help="Comma-separated process keys or 'all'.")
    parser.add_argument("--out", default="artifacts/features")
    parser.add_argument("--explain-bundle", default=None, help="Write explain.md for a model bundle and exit.")
    parser.add_argument("--predict-map", action="store_true",
                        help="Export susceptibility GeoTIFFs from --model and exit.")
    parser.add_argument("--model", default="artifacts/models/best_model.pkl")
    parser.add_argument("--maps-out", default="artifacts/maps")
    parser.add_argument("--plot-progress", action="store_true",
                        help="Draw progress.png from the experiment ledger and exit.")
    parser.add_argument("--log-experiment", action="store_true",
                        help="Append one row to the experiment ledger and exit "
                             "(requires --commit, --score, --status, --description, --spec-hash).")
    parser.add_argument("--commit", default=None, help="Candidate commit hash for --log-experiment.")
    parser.add_argument("--score", type=float, default=None, help="val_pr_auc (decision metric) for --log-experiment.")
    parser.add_argument("--roc-auc", type=float, default=float("nan"), help="val_roc_auc (secondary, informational) for --log-experiment.")
    parser.add_argument("--status", default=None, help="baseline|keep|discard|crash for --log-experiment.")
    parser.add_argument("--description", default=None, help="One-line experiment summary for --log-experiment.")
    parser.add_argument("--spec-hash", default=None, help="12-char spec_hash from run.log for --log-experiment.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    if args.log_experiment:
        missing = [name for name in ("commit", "score", "status", "description", "spec_hash")
                   if getattr(args, name) is None]
        if missing:
            raise SystemExit("--log-experiment requires --" + ", --".join(m.replace("_", "-") for m in missing))
        config = load_config(args.config)
        if len(config.processes) != 1:
            raise SystemExit("--log-experiment requires the branch config to pin exactly one process")
        row = log_experiment(config.processes[0], args.commit, args.score,
                             args.status, args.description, args.spec_hash,
                             roc_auc=args.roc_auc)
        print(row)
        return

    if args.explain_bundle:
        import pickle

        bundle_path = Path(args.explain_bundle)
        with bundle_path.open("rb") as handle:
            bundle = pickle.load(handle)
        write_explanations(bundle, bundle_path.parent / "explain.md")
        return
    if args.predict_map:
        predict_maps(load_config(args.config), Path(args.model), Path(args.maps_out))
        return
    if args.plot_progress:
        plot_progress(LEDGER_PATH, Path("progress.png"))
        return

    config = load_config(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = [prepare_one(config, key, out) for key in parse_processes(config, args.process)]
    summary_path = out / "summary.csv"
    pd.DataFrame(summary).to_csv(summary_path, index=False)
    log.info("Wrote %s", summary_path)
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()

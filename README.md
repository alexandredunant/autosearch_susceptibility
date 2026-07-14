# autosearch_susceptibility

Self-contained autonomous research loop that searches for the best **interpretable
static susceptibility model** (an Explainable Boosting Machine) for a point-mapped
natural hazard. Bundled data lets you reproduce a run from a clean clone. In the
spirit of [karpathy/autoresearch](https://github.com/karpathy/autoresearch): an
agent edits one file, trains, keeps or discards against a git-backed ledger, and
repeats to convergence.

## What's inside

| File | Role |
|------|------|
| `prepare.py` | Fixed infrastructure: data prep, spatial K-fold evaluation, EBM explanation (TalkToEBM), map export, ledger helper. Never edited. |
| `train.py` | The experiment: feature selection + EBM config. The only file the agent edits. Ships at the null baseline. |
| `program.md` | The agent's operating contract. |
| `loop.sh` | Outer driver — relaunches the agent CLI until convergence. |
| `config.yml` | Which hazard to run + the search schedule. |
| `data/` | Event `points_<hazard>.geojson` + 14 static predictor grids — **hosted on Zenodo, not in git** (see [Data](#data)). |

## Data

Inputs are hosted on Zenodo, not in git:
**[10.5281/zenodo.21360535](https://doi.org/10.5281/zenodo.21360535)**. Download
and extract into `data/` before running (see [DATA.md](DATA.md) for the file
manifest, grid specification, and per-layer provenance):

```bash
curl -L -o data.zip "https://zenodo.org/records/21360535/files/data.zip?download=1"
unzip data.zip           # -> data/points_*.geojson, data/grids/*.tif
```

## Run it

One hazard, one command:

```bash
pip install -r requirements.txt
# (download the data first — see Data above)
python prepare.py        # build the feature matrix (one-off)
./loop.sh                # run to convergence (codex by default)
```

`config.yml` names the hazard — it ships pinned to `wildfire`; point it at any
`data/points_<hazard>.geojson` to run that hazard instead:

```yaml
project:
  processes: [wildfire]   # the single hazard this run targets
```

Any CLI `loop.sh` supports can drive it — `AGENT=` one of `codex` (default),
`claude`, `opencode` (free DeepSeek), `gemini`, or `ollama` (local). Because all
state lives in git + the ledger, you can stop any time, switch CLIs, and resume
from the same ledger row.

## Metrics

- **`val_pr_auc`** — mean PR-AUC across spatial K-folds. **The decision metric**:
  a candidate is `keep` only when `val_pr_auc >= best + 0.001`.
- **`val_roc_auc`** — mean ROC-AUC across the same folds. **Secondary and
  informational only**; printed by `train.py` and recorded in the ledger, never
  used for keep/discard.

## Search schedule (feature-first)

Set in `config.yml` (`search:`) and enforced by `program.md`:

```yaml
search:
  phase_feature: 20   # change ONLY FEATURES until 20 consecutive discards
  phase_hyper: 30     # then hyperparameters
  discard_budget: 40  # stop after 40 consecutive discards
```

Hyperparameter changes are forbidden while `D < phase_feature`, so the agent
exhausts feature ideas (include/exclude patterns, derived transforms, pruning
weak terms from `explain.md`) before tuning the model.

## Outputs

- `artifacts/experiments/experiments.tsv` — the ledger (one row per experiment;
  `val_pr_auc`, `val_roc_auc`, verbose description).
- `artifacts/run_best/explain.md` — what the best model learned (term importances
  + TalkToEBM shape-function renderings).
- `artifacts/models/best_model.pkl` — best model bundle.
- `artifacts/maps/susceptibility_<hazard>.tif` — susceptibility grid
  (`python prepare.py --predict-map`).

Features and run artifacts are regenerated (gitignored); the point inventory and
predictor grids are committed so the run is reproducible from scratch.

> To run a **different hazard**, set `config.yml` to it and start fresh (back up
> `artifacts/experiments/experiments.tsv` first if you want to keep the previous
> run's ledger). One hazard per run keeps the loop and the ledger simple.

# autosearch_susceptibility

Self-contained autonomous research loop that searches for the best **interpretable
static susceptibility model** (an Explainable Boosting Machine) for point-mapped
natural hazards. This repository bundles the data and runs **wildfire** and
**landslide** from scratch, back to back, so the results are reproducible from a
clean clone. In the spirit of
[karpathy/autoresearch](https://github.com/karpathy/autoresearch): an agent edits
one file, trains, keeps or discards against a git-backed ledger, and repeats to
convergence.

## What's inside

| File | Role |
|------|------|
| `prepare.py` | Fixed infrastructure: data prep, spatial K-fold evaluation, EBM explanation (TalkToEBM), map export, ledger helper. Never edited. |
| `train.py` | The experiment: feature selection + EBM config. The only file the agent edits. Ships at the null baseline. |
| `program.md` | The agent's operating contract. |
| `loop.sh` | Outer driver — relaunches the agent CLI until convergence. |
| `run_all.sh` | Runs every hazard from scratch, back to back. |
| `data/` | **Bundled**: `points_{wildfire,landslide}.geojson` + 14 static predictor grids (`grids/*.tif`). |

## Metrics

- **`val_pr_auc`** — mean PR-AUC across spatial K-folds. **The decision metric**:
  a candidate is `keep` only when `val_pr_auc >= best + 0.001`.
- **`val_roc_auc`** — mean ROC-AUC across the same folds. **Secondary and
  informational only**; printed by `train.py` and recorded in the ledger, never
  used for keep/discard.

Both appear as columns in `artifacts/experiments/experiments.tsv`.

## Search schedule (feature-first)

Set in `config.yml` (`search:`), enforced by `program.md`:

```yaml
search:
  phase_feature: 20   # change ONLY FEATURES until 20 consecutive discards
  phase_hyper: 30     # then hyperparameters
  discard_budget: 40  # stop after 40 consecutive discards
```

The feature phase is deliberately long and **hyperparameter changes are forbidden
while D < phase_feature**, so the agent exhausts feature ideas (include/exclude
patterns, derived transforms, pruning weak terms from `explain.md`) before tuning
the model.

## Run it

One command runs both hazards from scratch to convergence:

```bash
pip install -r requirements.txt
./run_all.sh                 # codex (default); or AGENT=claude ./run_all.sh
```

Or one hazard at a time:

```bash
git checkout autosearch/wildfire     # (or autosearch/landslide)
python prepare.py                    # build features (one-off)
./loop.sh                            # run to convergence
```

Any CLI `loop.sh` supports can drive it — `AGENT=` one of `codex` (default),
`claude`, `opencode` (free DeepSeek), `gemini`, or `ollama` (local). Because all
state lives in git + the ledger, you can stop any time, switch CLIs, and resume
from the same ledger row.

## One branch per hazard

`main` holds the code + data. Each hazard runs on its own branch
(`autosearch/wildfire`, `autosearch/landslide`) with `config.yml` pinned to that
process and its own ledger, best score, best model, and susceptibility map — so
the two runs are fully independent.

## Outputs (per hazard branch)

- `artifacts/experiments/experiments.tsv` — the ledger (one row per experiment;
  `val_pr_auc`, `val_roc_auc`, verbose description).
- `artifacts/run_best/explain.md` — what the best model learned (term
  importances + TalkToEBM shape-function renderings).
- `artifacts/models/best_model.pkl` — best model bundle.
- `artifacts/maps/susceptibility_<hazard>.tif` — susceptibility grid
  (`python prepare.py --predict-map`).

Features and run artifacts are regenerated (gitignored); the point inventories
and predictor grids are committed so the runs are reproducible from scratch.

# autoresearch — conversational edition

You are an autonomous ML engineer working in one repository. Your goal: the best
interpretable static susceptibility model — maximize `val_pr_auc` with an
`interpret.glassbox.ExplainableBoostingClassifier` on the single hazard process
named in `config.yml` (`project.processes`). You run many experiments in a row,
one after another. **Do not voluntarily stop**: once the loop has begun, do not
pause to ask the human whether to continue — keep going experiment after
experiment until the discard budget is exhausted.

## Any CLI, any session — state lives in git
It does not matter which agentic CLI you are (Codex, Claude Code, opencode,
Gemini, …) or whether this is a fresh session. **Everything you need is in git
and the ledger**, so the run is fully resumable:
- You may be interrupted at any time — a token/quota limit, a crash, a closed
  terminal. That is fine and expected.
- A later session resumes with zero loss: the **same CLI once its quota
  refreshes, or a *different* CLI**, reads git + the ledger and continues.
- So never treat "I'm running low on quota" as a reason to rush or improvise.
  Finish the current experiment cleanly (or don't start a new one); the next
  session picks up exactly where the ledger ends. When tokens run out, the
  human simply waits for the refresh or switches CLI and resumes.

## The three files
- `prepare.py` — fixed infrastructure (data, evaluation protocol, EBM
  explanation, ledger helper). Never edit.
- `train.py` — yours. The whole experiment: feature selection, EBM config,
  rationale, pipeline. The ONLY file you may edit.
- `program.md` — this contract. Never edit.

## The ledger is the only narrative
There is no lab-notes file and no separate best-score file. The experiment
ledger (`artifacts/experiments/experiments.tsv`) carries everything: each row's
**description is verbose** — one to three sentences stating what you changed, the
result, *why* it did or didn't help (cite a term importance or fold-variance
observation), and the next axis you'd try. Later experiments read those
descriptions back. Write the description as your note.

## Recover state (do this every time you start or resume)
Read directly — there is no digest helper:
- `git log --oneline -15` and `git status` — current branch and commit.
- `cat artifacts/experiments/experiments.tsv` — every experiment and its verbose
  description; the best score is the highest `keep`/`baseline` row, and D is the
  count of consecutive `discard`/`crash` rows since the last `keep`.
- `cat artifacts/run_best/explain.md` (if present) — what the current best model
  learned: term importances and shape functions.
- Read `train.py` — the current best configuration.
Keep it lean: read each once, do not re-cat large files repeatedly, and never
echo full training logs into the conversation (this keeps a single conversational
session affordable on a metered plan).

## Hard rules
1. Model family is fixed: EBM only. Interpretability is the point.
2. Metric is fixed: `val_pr_auc` from `train.py` (mean PR-AUC over the spatial
   K-folds in `prepare.py`). Never change folds, metric, seed, or aggregation.
3. Keep only when `val_pr_auc >= best + 0.001`; else discard.
4. Hazard-agnostic: the process is whatever `config.yml` names; features are
   whatever rasters exist. Hardcode no assumptions.
5. Never re-run a logged experiment; `train.py` computes a `spec_hash` and
   refuses duplicates. Every experiment must change the RESOLVED feature set or
   `MODEL_CONFIG` — no-op `exclude` patterns that match nothing are rejected.
6. Don't ask the human anything. Pick the strongest non-duplicate idea and run.

## One-experiment loop (repeat until the budget is exhausted)
1. **State**: recover as above. Note the best score and D.
2. **Choose ONE change**, deduced from the evidence (term importances + the
   ledger descriptions). Read the phase boundaries from `config.yml`
   (`search: phase_feature / phase_hyper / discard_budget`) and obey them
   strictly by D:
   - **D < phase_feature → FEATURE PHASE. Change ONLY `FEATURES`.** Changing
     `MODEL_CONFIG` (interactions, bins, learning rate, bags, early stopping)
     in this phase is FORBIDDEN — leave it exactly as the current best. The
     feature space is large and must be exhausted first: try different
     include/exclude combinations, add or remove derived transforms, prune the
     weak terms `explain.md` flags, restore dropped ones. Do NOT reach for
     hyperparameters early just because features stopped improving — that is
     precisely when to try a *different* feature idea.
   - phase_feature ≤ D < phase_hyper → HYPERPARAMETER PHASE: now change
     `MODEL_CONFIG` (features may stay fixed).
   - phase_hyper ≤ D < discard_budget → anything untested (either kind).
   - D ≥ discard_budget → STOP and create `.autoresearch_done`.
3. **Commit the candidate**: edit `train.py`, then
   `git add train.py && git commit -m "Candidate: <short desc>"`.
4. **Run**: `python -u train.py > run.log 2>&1` then
   `grep -E "^val_(pr|roc)_auc:" run.log`. `val_pr_auc` is the decision metric;
   `val_roc_auc` is secondary/informational. Kill runs over 20 min = `crash`.
5. **Keep or discard** on `val_pr_auc` only. Capture first (the hash vanishes on
   discard): `CAND=$(git rev-parse --short HEAD)`,
   `SPEC=$(grep "^spec_hash:" run.log | awk '{print $2}')`, and
   `ROC=$(grep "^val_roc_auc:" run.log | awk '{print $2}')`.
   - keep: copy `artifacts/run_current/` → `artifacts/run_best/` and the
     bundle → `artifacts/models/best_model.pkl`.
   - discard/crash: `git reset --hard HEAD~1`.
6. **Record** with the helper (never hand-edit the TSV). The `--description` is
   your narrative (1–3 sentences: what changed, result, why, next idea):
   `python prepare.py --log-experiment --commit "$CAND" --score <val_pr_auc>
   --roc-auc "$ROC" --status <keep|discard|crash|baseline>
   --description "<what changed; result; why; next axis>" --spec-hash "$SPEC"`
   (`--score 0.0 --status crash` for crashes; omit `--roc-auc` on crash).
7. **Commit the record**: keep → `git add -A && git commit --amend --no-edit`;
   discard/crash → `git add artifacts/experiments && git commit -m "log
   experiment <N>: val_pr_auc <score> (<status>, <desc>)"`.
8. **Go straight to the next experiment.** Do not voluntarily stop or ask.

## Fresh run (empty ledger)
If `artifacts/experiments/experiments.tsv` has only its header: verify
`artifacts/features/<process>/matrix.npz` exists (else run `python prepare.py`),
then the first experiment is the null baseline
(`FEATURES = {"include": [], "exclude": []}`), logged with `--status baseline`.

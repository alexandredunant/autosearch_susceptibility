#!/usr/bin/env bash
# Run every hazard from scratch, back to back, to convergence.
# For each hazard: check out its branch (pinned config + own empty ledger),
# ensure features are built, then loop.sh drives the agent to convergence.
# State lives in git + each branch's ledger, so this is fully resumable: rerun
# it and each hazard picks up where its ledger left off.
#
#   ./run_all.sh                 # codex (default) on both hazards
#   AGENT=claude ./run_all.sh    # or any CLI loop.sh supports
set -u
cd "$(dirname "$0")"

HAZARDS=${HAZARDS:-"wildfire landslide"}

for hz in $HAZARDS; do
    echo "==================================================================="
    echo "[run_all] hazard: $hz"
    echo "==================================================================="
    git checkout "autosearch/$hz" || { echo "[run_all] no branch autosearch/$hz"; exit 1; }
    python prepare.py            # build this hazard's features if missing
    ./loop.sh                    # run to convergence (discard budget)
done

echo "[run_all] all hazards converged. Best scores:"
for hz in $HAZARDS; do
    git checkout -q "autosearch/$hz"
    printf "  %-10s %s\n" "$hz" "$(cat artifacts/experiments/best_score.txt 2>/dev/null || echo n/a)"
done

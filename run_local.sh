#!/usr/bin/env bash
# Run one campaign on a single machine (resumable: a run is skipped when its result JSON exists).
#   bash run_local.sh es        # early stopping, max 50 epochs, patience 5 -> results_es/  (main results)
#   bash run_local.sh fixed10   # fixed 10 epochs                          -> results/     (sensitivity check)
# Set PYTHON to choose the interpreter (default: python) and DCAI_DATA to point at the StoreNet CSVs.
set -u
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
CAMPAIGN="${1:-es}"
if [[ "$CAMPAIGN" == "es" ]]; then TASKS=slurm/tasks_es.txt; RES=results_es; else TASKS=slurm/tasks_fixed10.txt; RES=results; fi
mkdir -p logs "$RES/main" "$RES/ablation"
export PYTHONUNBUFFERED=1

while read -r ARGS; do
  [[ -z "$ARGS" ]] && continue
  SEED=$(echo "$ARGS" | sed -E 's/.*--seed ([0-9]+).*/\1/')
  if [[ "$ARGS" == *"--mode main"* ]]; then
    TAG="main_seed${SEED}"; OUT="$RES/main/$TAG.json"
  else
    MODE=$(echo "$ARGS" | sed -E 's/.*--feature-mode ([a-z_]+).*/\1/')
    TAG="ablation_${MODE}_seed${SEED}"; OUT="$RES/ablation/$TAG.json"
  fi
  if [[ -f "$OUT" ]]; then echo "skip $TAG"; continue; fi
  echo "=== $TAG $(date +%T)"
  "$PY" run_experiment.py $ARGS > "logs/${CAMPAIGN}_${TAG}.log" 2>&1 || echo "FAILED $TAG (see logs/${CAMPAIGN}_${TAG}.log)"
done < "$TASKS"
echo "=== finished $(date +%T)"

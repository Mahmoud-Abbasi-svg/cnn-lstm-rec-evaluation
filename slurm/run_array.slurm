#!/bin/bash
# SLURM job array used for both campaigns of the paper (40 tasks = 10 seeds x {main, 3 ablations}).
# Submit from the repository root:
#   sbatch --export=ALL,CAMPAIGN=es       slurm/run_array.slurm   # early stopping (main results, results_es/)
#   sbatch --export=ALL,CAMPAIGN=fixed10  slurm/run_array.slurm   # fixed 10 epochs (sensitivity check, results/)
# The partition and module lines are those of the cluster we used; adapt them to yours.
#SBATCH --job-name=cnn_lstm_rec
#SBATCH --partition=short
#SBATCH --array=0-39%2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
module load Python/3.13.5-GCCcore-14.3.0
source .venv/bin/activate

CAMPAIGN="${CAMPAIGN:-es}"
if [[ "$CAMPAIGN" == "es" ]]; then TASKS=slurm/tasks_es.txt; RES=results_es; else TASKS=slurm/tasks_fixed10.txt; RES=results; fi

export DCAI_DATA="${DCAI_DATA:-$SLURM_SUBMIT_DIR/data}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

ARGS=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASKS")
SEED=$(echo "$ARGS" | sed -E 's/.*--seed ([0-9]+).*/\1/')
if [[ "$ARGS" == *"--mode main"* ]]; then
  OUT="$RES/main/main_seed${SEED}.json"
else
  MODE=$(echo "$ARGS" | sed -E 's/.*--feature-mode ([a-z_]+).*/\1/')
  OUT="$RES/ablation/ablation_${MODE}_seed${SEED}.json"
fi
if [[ -f "$OUT" ]]; then echo "exists: $OUT, skipping"; exit 0; fi

echo "task $SLURM_ARRAY_TASK_ID on $(hostname): $ARGS"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python run_experiment.py $ARGS

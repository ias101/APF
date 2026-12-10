#!/bin/bash
# Generic array job: element N runs line N of the task file as "python <line>".
#   sbatch --array=1-6 jobs/array.sbatch jobs/stats.tasks
#SBATCH --job-name=afcs
#SBATCH --partition=rome
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=28G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this script from the project root}"
module purge
module load 2025
module load Python/3.13.1-GCCcore-14.2.0

tasks=${1:?usage: sbatch --array=... jobs/array.sbatch <task file>}
cmd=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$tasks")
test -n "$cmd"

# THREADS=1 for jobs that start their own worker processes (statsforecast)
export OMP_NUM_THREADS="${THREADS:-$SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONUNBUFFERED=1
printf 'job=%s task=%s host=%s cpus=%s threads=%s\ncmd=%s\n' "$SLURM_ARRAY_JOB_ID" "$SLURM_ARRAY_TASK_ID" \
  "$(hostname)" "$SLURM_CPUS_PER_TASK" "$OMP_NUM_THREADS" "$cmd"

eval ".venv/bin/python -u $cmd"
echo "TASK OK"

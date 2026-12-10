#!/bin/bash
#SBATCH --job-name=afcs-setup
#SBATCH --partition=rome
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=28G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this script from the project root}"
module purge
module load 2025
module load Python/3.13.1-GCCcore-14.2.0

if [ -e .venv ]; then
  echo "Refusing to overwrite existing .venv" >&2
  exit 1
fi
python -m venv .venv
.venv/bin/python -m pip install --upgrade pip
# CPU build of torch: the default Linux wheel would pull several GB of CUDA libraries.
.venv/bin/python -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python -m pip freeze > "logs/pip-freeze-${SLURM_JOB_ID}.txt"

# import check on the compute node, plus a data-loading smoke test
.venv/bin/python -u - <<'PY'
import sys
sys.path.insert(0, "src")
import lightgbm, statsforecast, torch, numpy, pandas
from common import load_data
d = load_data()
print("python", sys.version.split()[0], "| numpy", numpy.__version__, "| pandas", pandas.__version__)
print("lightgbm", lightgbm.__version__, "| statsforecast", statsforecast.__version__, "| torch", torch.__version__)
print("items", d.n_items, "| calendar days", len(d.cal))
PY
echo "SETUP OK"

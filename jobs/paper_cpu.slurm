#!/bin/bash
#SBATCH --job-name=tepid-paper
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=0
#SBATCH --time=48:00:00
#SBATCH --output=tepid-%x-%j.log
set -euo pipefail

# Supply the account, partition/constraint and environment for your cluster.
# sbatch --account=ACCOUNT --partition=PARTITION jobs/paper_cpu.slurm bh_m3
CASE="${1:?Pass a case from python jobs/run.py list}"
REPO="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
PYTHON="${TEPID_PYTHON:-python}"
WORK="${TEPID_WORK_DIR:-${REPO}/runs/final}"
export JAX_ENABLE_X64=true
export JAX_PLATFORMS=cpu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1
cd "$REPO"
"$PYTHON" jobs/run.py run "$CASE" --work-dir "$WORK" --workers 1

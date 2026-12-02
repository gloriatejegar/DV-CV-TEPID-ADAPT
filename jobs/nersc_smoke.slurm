#!/bin/bash
#SBATCH --job-name=tepid-check
#SBATCH --account=m4662
#SBATCH --qos=debug
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:30:00
#SBATCH --output=tepid-check-%j.log
set -euo pipefail
MODEL="${1:?Choose bh, bkc_kerr, jch, or pf}"
: "${TEPID_REPO:?Immutable committed snapshot required}"
: "${TEPID_REVISION:?Full Git revision required}"
: "${TEPID_WORK_DIR:?Separate output directory required}"
cd "$TEPID_REPO"
[[ "$(cat SOURCE_REVISION)" == "$TEPID_REVISION" ]]
sha256sum --quiet -c SOURCE_SHA256SUMS
module load pytorch/2.6.0-1
export JAX_ENABLE_X64=true JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
unset PYTHONPATH
exec python jobs/smoke.py "$MODEL" \
    --source-revision "$TEPID_REVISION" --work-dir "$TEPID_WORK_DIR"

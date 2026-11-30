#!/bin/bash
#SBATCH --job-name=tepid-test
#SBATCH --account=pn_feri092325s
#SBATCH --partition=short-96core-shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=tepid-test-%x-%j.log
set -euo pipefail
MODEL="${1:?Choose bh, bkc_kerr, jch, or pf}"
: "${TEPID_REPO:?Immutable repository snapshot required}"
: "${TEPID_REVISION:?Full Git revision required}"
: "${TEPID_RUNTIME:?SeaWulf Python 3.12 environment required}"
: "${TEPID_WORK_DIR:?Separate test output directory required}"
cd "$TEPID_REPO"
[[ "$(cat SOURCE_REVISION)" == "$TEPID_REVISION" ]]
sha256sum --quiet -c SOURCE_SHA256SUMS
set +u
source /etc/profile.d/modules.sh
set -u
module purge
module load slurm/seawulf3/21.08.8 libffi/3.4.3 ncurses/6.4 readline/8.2 python/3.12.0
export LD_PRELOAD=/gpfs/software/ncurses/6.4/lib/libtinfow.so.6
export JAX_ENABLE_X64=true JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
unset PYTHONPATH
exec "$TEPID_RUNTIME/bin/python" jobs/smoke.py "$MODEL" \
    --source-revision "$TEPID_REVISION" --work-dir "$TEPID_WORK_DIR"

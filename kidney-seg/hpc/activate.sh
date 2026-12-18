# Load paths and a Python environment. Sourced by every job script:
#     source hpc/activate.sh              -> the TotalSegmentator env ('totalseg')
#     source hpc/activate.sh sam2         -> another model's env (sam2, medsam2, universal)
# (Batch jobs don't read your ~/.bashrc, so they can't rely on it.)

source config/paths_hpc.sh
ENV_NAME="${1:-$CONDA_ENV}"

if [ ! -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
    echo "conda not found at $CONDA_BASE - set CONDA_BASE in config/paths_hpc.sh" >&2
    exit 1
fi
source "$CONDA_BASE/etc/profile.d/conda.sh"    # makes the 'conda activate' command available
conda activate "$ENV_NAME"
echo "Environment: $ENV_NAME ($(python --version 2>&1))"

# Some HPCs need modules loaded first (check your HPC's docs), e.g.:
# module load cuda

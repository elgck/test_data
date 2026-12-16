# Load paths and the Python environment. Sourced by every job script:
#     source hpc/activate.sh
# (Batch jobs don't read your ~/.bashrc, so they can't rely on it.)

source config/paths_hpc.sh

if [ ! -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
    echo "conda not found at $CONDA_BASE - set CONDA_BASE in config/paths_hpc.sh" >&2
    exit 1
fi
source "$CONDA_BASE/etc/profile.d/conda.sh"    # makes the 'conda activate' command available
conda activate "$CONDA_ENV"

# Some HPCs need modules loaded first (check your HPC's docs), e.g.:
# module load cuda

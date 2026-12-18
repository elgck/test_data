# Where everything lives on the HPC.  Used by every hpc/*.sbatch job, and by you with:
#     source config/paths_hpc.sh
# EDIT THE TWO LINES MARKED "CHANGE ME" once; everything else follows from them.
# Home folders on HPCs are small: keep data, weights and nnU-Net folders on project storage.

export PROJ="/rds/project/CHANGE_ME"              # CHANGE ME: your project storage
export DATA="$PROJ/data/Test-Data"                # CHANGE ME if the data is mounted elsewhere

export KIDNEYSEG_WORK="$PROJ/kidneyseg_work"      # manifests, predictions, scores
export nnUNet_raw="$PROJ/nnUnet/raw"
export nnUNet_preprocessed="$PROJ/nnUnet/preprocessed"
export nnUNet_results="$PROJ/nnUnet/results"
export TOTALSEG_HOME_DIR="$PROJ/totalseg_weights"
export MODELS_DIR="$PROJ/models"                  # other models' code + weights (SAM2, MedSAM2, Universal)

export CONDA_BASE="${CONDA_BASE:-$HOME/miniforge3}"   # where conda/miniforge is installed
export CONDA_ENV="totalseg"                     # default environment for jobs
export nnUNet_n_proc_DA=8                         # data-loading workers per GPU job

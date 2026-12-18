# Where everything lives on your Mac.  Use with:  source config/paths_mac.sh
# Edit the paths here if anything moves; no script needs changing.

export DATA="$HOME/Test-Data"                     # CT data (KiTS, cancerverse, TCGA_all_masked)
export KIDNEYSEG_WORK="$HOME/kidneyseg_work"      # manifests, predictions, scores

export nnUNet_raw="$HOME/nnUnet/raw"              # small: dataset.json files
export nnUNet_preprocessed="$HOME/nnUnet/preprocessed"
export nnUNet_results="$HOME/nnUnet/results"      # trained models

export TOTALSEG_HOME_DIR="$HOME/.totalsegmentator"   # TotalSegmentator's downloaded weights
export MODELS_DIR="$HOME/kidneyseg_models"        # other models' code + weights (SAM2, MedSAM2, Universal)

export CONDA_BASE="${CONDA_BASE:-/opt/homebrew/Caskroom/miniconda/base}"   # check with: conda info --base

export nnUNet_n_proc_DA=4                         # data-loading workers (keep low on a laptop)

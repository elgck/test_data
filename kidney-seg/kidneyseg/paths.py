"""
Where things live on this machine.

Every location comes from an environment variable, set by sourcing one file:
    source config/paths_mac.sh     (on your laptop)
    source config/paths_hpc.sh     (on the HPC)
So moving the data or switching machines means editing that one file, never the scripts.
"""
import os
from pathlib import Path

# TotalSegmentator's organs model: the one containing kidneys and kidney cysts
TOTALSEG_ORGANS_MODEL = ('Dataset291_TotalSegmentator_part1_organs_1559subj/'
                         'nnUNetTrainerNoMirroring__nnUNetPlans__3d_fullres')


def env_path(name, default=None):
    """Read a folder path from an environment variable, or stop with a clear message."""
    value = os.environ.get(name)
    if value:
        return Path(value).expanduser()
    if default is not None:
        return Path(default).expanduser()
    raise SystemExit(f'Environment variable {name} is not set.\n'
                     f'Run:  source config/paths_mac.sh   (or config/paths_hpc.sh on the HPC)')


def work_dir():
    """Machine-specific outputs: manifests, predictions, scores."""
    return env_path('KIDNEYSEG_WORK', Path.home() / 'kidneyseg_work')


def manifests_dir():
    return work_dir() / 'manifests'


def predictions_dir():
    return work_dir() / 'predictions'


def nnunet_raw():
    return env_path('nnUNet_raw')


def nnunet_preprocessed():
    return env_path('nnUNet_preprocessed')


def nnunet_results():
    return env_path('nnUNet_results')


def totalseg_home():
    return env_path('TOTALSEG_HOME_DIR', Path.home() / '.totalsegmentator')


def totalseg_organs_model():
    """Folder holding the organs model's plans.json, dataset.json and fold_0/ weights."""
    override = os.environ.get('TOTALSEG_MODEL_DIR')
    if override:
        return Path(override).expanduser()
    return totalseg_home() / 'nnunet' / 'results' / TOTALSEG_ORGANS_MODEL

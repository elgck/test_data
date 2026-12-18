"""MedSAM2 (SAM2.1 fine-tuned on medical images/videos) - weights and how to build it.

Uses the MedSAM2 repo's own copy of the sam2 package (installed by setup.sh), which adds a
predictor that takes slices as an array instead of JPEG files.
"""
import os
from pathlib import Path

CONFIG = 'configs/sam2.1_hiera_t512.yaml'      # MedSAM2 works on 512x512 slices
IMAGE_SIZE = 512
CHECKPOINTS = {
    'latest': 'MedSAM2_latest.pt',             # general model (default)
    'ctlesion': 'MedSAM2_CTLesion.pt',         # further tuned on CT lesions
}
IMAGENET_MEAN = (0.485, 0.456, 0.406)          # normalisation used in MedSAM2's CT script
IMAGENET_STD = (0.229, 0.224, 0.225)


def repo_dir():
    models_dir = os.environ.get('MODELS_DIR')
    if not models_dir:
        raise SystemExit('MODELS_DIR is not set: source config/paths_mac.sh (or paths_hpc.sh)')
    return Path(models_dir).expanduser() / 'MedSAM2'


def checkpoint_path(variant, checkpoint=None):
    path = Path(checkpoint).expanduser() if checkpoint else repo_dir() / 'checkpoints' / CHECKPOINTS[variant]
    if not path.exists():
        raise SystemExit(f'Checkpoint not found: {path}\nRun: bash models/medsam2/setup.sh')
    return path


def build_video_predictor(variant, checkpoint, device):
    from sam2.build_sam import build_sam2_video_predictor_npz
    return build_sam2_video_predictor_npz(CONFIG, str(checkpoint_path(variant, checkpoint)), device=device)


def build_image_model(variant, checkpoint, device):
    from sam2.build_sam import build_sam2
    return build_sam2(CONFIG, str(checkpoint_path(variant, checkpoint)), device=device)


def make_state_fn(predictor, device):
    """Slices -> 512x512, 3 channels, ImageNet-normalised tensor, as in MedSAM2's medsam2_infer_3D_CT.py."""
    import torch
    import torch.nn.functional as F

    def make_state(frames):
        _, height, width = frames.shape
        x = torch.from_numpy(frames).float().div(255.0)[:, None]               # (slices, 1, H, W)
        x = F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE), mode='bilinear', align_corners=False)
        x = x.repeat(1, 3, 1, 1)
        mean = torch.tensor(IMAGENET_MEAN)[None, :, None, None]
        std = torch.tensor(IMAGENET_STD)[None, :, None, None]
        x = ((x - mean) / std).to(device)
        return predictor.init_state(x, height, width)    # masks come back at the original size
    return make_state

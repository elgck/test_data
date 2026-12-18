"""SAM2 (Meta, natural images) - where its weights are and how to build it. Used by predict.py and finetune.py."""
import os
import tempfile
from pathlib import Path

# Size name -> (published checkpoint file, config inside the sam2 package)
SIZES = {
    'large': ('sam2.1_hiera_large.pt', 'configs/sam2.1/sam2.1_hiera_l.yaml'),
    'base_plus': ('sam2.1_hiera_base_plus.pt', 'configs/sam2.1/sam2.1_hiera_b+.yaml'),
    'small': ('sam2.1_hiera_small.pt', 'configs/sam2.1/sam2.1_hiera_s.yaml'),
    'tiny': ('sam2.1_hiera_tiny.pt', 'configs/sam2.1/sam2.1_hiera_t.yaml'),
}


def weights_dir():
    models_dir = os.environ.get('MODELS_DIR')
    if not models_dir:
        raise SystemExit('MODELS_DIR is not set: source config/paths_mac.sh (or paths_hpc.sh)')
    return Path(models_dir).expanduser() / 'weights' / 'sam2'


def checkpoint_and_config(size, checkpoint=None):
    filename, config = SIZES[size]
    path = Path(checkpoint).expanduser() if checkpoint else weights_dir() / filename
    if not path.exists():
        raise SystemExit(f'Checkpoint not found: {path}\nRun: bash models/sam2/setup.sh')
    return path, config


def build_video_predictor(size, checkpoint, device):
    from sam2.build_sam import build_sam2_video_predictor
    path, config = checkpoint_and_config(size, checkpoint)
    return build_sam2_video_predictor(config, str(path), device=device)


def build_image_model(size, checkpoint, device):
    from sam2.build_sam import build_sam2
    path, config = checkpoint_and_config(size, checkpoint)
    return build_sam2(config, str(path), device=device)


def make_state_fn(predictor):
    """Official SAM2 reads a 'video' as a folder of JPEG frames named 00000.jpg, 00001.jpg, ...
    We write the slices there, load them (init_state reads them all into memory), then delete them."""
    from PIL import Image

    def make_state(frames):
        with tempfile.TemporaryDirectory() as folder:
            for i, frame in enumerate(frames):
                Image.fromarray(frame).convert('RGB').save(Path(folder) / f'{i:05d}.jpg', quality=95)
            return predictor.init_state(video_path=folder, offload_video_to_cpu=True)
    return make_state

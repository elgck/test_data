"""
CLIP-Driven Universal Model (Liu et al., ICCV 2023) - building it, loading weights, preprocessing.
Used by predict.py and finetune.py. Needs the model's code repo (cloned by setup.sh).

The model outputs 32 channels, one per class, each its own yes/no (sigmoid) prediction.
Kidney-related classes (1-based in the paper, 0-based channels here):
    2 Right Kidney -> channel 1     3 Left Kidney -> channel 2
    26 Kidney Tumor -> channel 25   32 Kidney Cyst -> channel 31

NOTE: KiTS is one of the model's training datasets, so KiTS scores are not a fair zero-shot test.
"""
import os
import sys
from pathlib import Path

import numpy as np

NUM_CLASSES = 32
CHANNELS = {'kidney_right': 1, 'kidney_left': 2, 'tumor': 25, 'cyst': 31}
WEIGHTS = {'swinunetr': 'clip_driven_universal_swin_unetr.pth', 'unet': 'clip_driven_universal_unet.pth'}
ROI = (96, 96, 96)               # patch size the model works on
SPACING = (1.5, 1.5, 1.5)        # mm, as in the original preprocessing
HU_RANGE = (-175.0, 250.0)       # intensity window, as in the original preprocessing


def models_dir():
    value = os.environ.get('MODELS_DIR')
    if not value:
        raise SystemExit('MODELS_DIR is not set: source config/paths_mac.sh (or paths_hpc.sh)')
    return Path(value).expanduser()


def import_model_class():
    """The model's architecture lives in its own repo, so put that repo on Python's import path."""
    repo = Path(os.environ.get('UNIVERSAL_MODEL_REPO', models_dir() / 'CLIP-Driven-Universal-Model'))
    if not repo.is_dir():
        raise SystemExit(f'Universal Model code not found at {repo}\nRun: bash models/universal_model/setup.sh')
    sys.path.insert(0, str(repo))
    from model.Universal_model import Universal_model
    return Universal_model


def default_weights(backbone):
    return models_dir() / 'weights' / 'universal' / WEIGHTS[backbone]


def load_weights(model, path):
    """Load a checkpoint whatever its key naming ('module.' prefixes etc.), matching by name + shape."""
    import torch
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    state = checkpoint.get('net', checkpoint.get('state_dict', checkpoint))
    own = model.state_dict()
    matched = {}
    for key, value in state.items():
        bare = key.removeprefix('module.')
        tail = '.'.join(key.split('.')[1:])
        for candidate in (key, bare, 'backbone.' + bare, tail, 'backbone.' + tail):
            if candidate in own and own[candidate].shape == value.shape:
                matched[candidate] = value
                break
    model.load_state_dict(matched, strict=False)
    print(f'Loaded {len(matched)}/{len(own)} weight tensors from {path}')
    if len(matched) < 0.9 * len(own):
        missing = [k for k in own if k not in matched][:10]
        raise SystemExit(f'Too few weights matched - wrong backbone or file? First missing: {missing}')


def build_model(backbone, weights, device):
    Universal_model = import_model_class()
    model = Universal_model(img_size=ROI, in_channels=1, out_channels=NUM_CLASSES,
                            backbone=backbone, encoding='word_embedding')
    load_weights(model, weights)
    return model.to(device)


def preprocessing(with_label=False):
    """MONAI transforms matching the original: RAS, 1.5 mm, HU -175..250 scaled to 0..1."""
    from monai.transforms import (Compose, EnsureChannelFirstd, LoadImaged, Orientationd,
                                  ScaleIntensityRanged, Spacingd)
    keys = ['image', 'label'] if with_label else ['image']
    modes = ('bilinear', 'nearest') if with_label else ('bilinear',)
    return Compose([
        LoadImaged(keys=keys, reader='NibabelReader'),
        EnsureChannelFirstd(keys=keys),
        Orientationd(keys=keys, axcodes='RAS'),
        Spacingd(keys=keys, pixdim=SPACING, mode=modes),
        ScaleIntensityRanged(keys=['image'], a_min=HU_RANGE[0], a_max=HU_RANGE[1],
                             b_min=0.0, b_max=1.0, clip=True),
    ])


def kidney_logits(logits):
    """32-channel output -> 3 channels (kidney, tumour, cyst). Kidney = either side."""
    import torch
    kidney = torch.maximum(logits[:, CHANNELS['kidney_right']], logits[:, CHANNELS['kidney_left']])
    return torch.stack([kidney, logits[:, CHANNELS['tumor']], logits[:, CHANNELS['cyst']]], dim=1)


def probabilities_to_kits(probs, threshold=0.5):
    """(3, X, Y, Z) probabilities -> KiTS label map; tumour beats cyst beats kidney where they overlap."""
    kidney, tumour, cyst = (np.asarray(p) > threshold for p in probs)
    label = np.zeros(kidney.shape, dtype=np.uint8)
    label[kidney] = 1
    label[cyst] = 3
    label[tumour] = 2
    return label

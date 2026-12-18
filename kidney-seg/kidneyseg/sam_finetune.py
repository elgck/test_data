"""
Fine-tune a SAM2-style model (SAM2 or MedSAM2) on 2D slices with box prompts.

What is trained: the MASK DECODER (and optionally the prompt encoder). The image encoder
stays frozen - it's most of the model, and training it needs far more data and GPU memory.
This is the common, lightweight way to adapt SAM-type models (as in MedSAM).

Each step: pick a random slice + object from the training scans, give the model a slightly
jittered box around it (like a human-drawn box), and compare its mask with the annotation.
The 3D tracking parts are not changed; the saved weights load into the 3D predict scripts.
"""
import random
import time
from pathlib import Path

import numpy as np

from kidneyseg import prompts as P
from kidneyseg.volumes import DEFAULT_WINDOW, load_canonical, ras_to_frames, window_uint8


def load_training_data(cases, window=DEFAULT_WINDOW, min_pixels=20):
    """Load every training scan once (as 0-255 frames) and index its objects."""
    volumes, index = [], []
    for case in cases:
        ct, _, _ = load_canonical(case['image'])
        label, _, _ = load_canonical(case['label'])
        frames = ras_to_frames(window_uint8(ct, window))
        label_frames = ras_to_frames(np.rint(label).astype(np.uint8))
        samples = P.training_samples(label_frames, min_pixels)
        index += [(len(volumes), z, name, obj) for z, name, obj in samples]
        volumes.append((frames, label_frames))
        print(f"  {case['case_id']}: {len(samples)} slice-objects", flush=True)
    return volumes, index


def jittered_box(mask2d, max_jitter):
    """Box around the mask, each edge moved outwards by a random 0..max_jitter pixels."""
    box = P.box_2d(mask2d)
    h, w = mask2d.shape
    shift = np.random.randint(0, max_jitter + 1, size=4) if max_jitter > 0 else np.zeros(4)
    return np.array([max(box[0] - shift[0], 0), max(box[1] - shift[1], 0),
                     min(box[2] + shift[2], w - 1), min(box[3] + shift[3], h - 1)], dtype=np.float32)


def finetune(model, cases, out_path, steps=20000, lr=1e-5, weight_decay=1e-4, accumulate=8,
             max_jitter=10, train_prompt_encoder=False, save_every=2000, window=DEFAULT_WINDOW,
             device='cuda', seed=0):
    import torch
    import torch.nn.functional as F
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    print('Loading training scans...')
    volumes, index = load_training_data(cases, window)
    if not index:
        raise SystemExit('No labelled objects found in the training scans.')
    counts = {name: sum(1 for i in index if i[2] == name) for name in P.STRUCTURE_ORDER}
    print(f'{len(index)} slice-objects: {counts}')

    predictor = SAM2ImagePredictor(model)

    # Freeze everything, then unfreeze the parts we train
    for param in model.parameters():
        param.requires_grad = False
    trained = [model.sam_mask_decoder] + ([model.sam_prompt_encoder] if train_prompt_encoder else [])
    params = []
    for module in trained:
        module.train()
        for param in module.parameters():
            param.requires_grad = True
            params.append(param)
    print(f'Training {sum(p.numel() for p in params) / 1e6:.1f}M parameters')
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    use_autocast = str(device).startswith('cuda')

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    running, start = [], time.time()

    for step in range(1, steps * accumulate + 1):
        vol_idx, z, name, obj = random.choice(index)
        frames, label_frames = volumes[vol_idx]
        target = P.sample_target(label_frames, z, name, obj)
        image = np.repeat(frames[z][:, :, None], 3, axis=2)           # grey -> RGB, (H, W, 3)
        box = jittered_box(target, max_jitter)

        predictor.set_image(image)            # runs the frozen image encoder (no gradients)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_autocast):
            # Same steps as SAM2ImagePredictor._predict, but with gradients kept
            _, _, _, boxes = predictor._prep_prompts(None, None, box, None, normalize_coords=True)
            box_coords = boxes.reshape(-1, 2, 2)
            box_labels = torch.tensor([[2, 3]], dtype=torch.int, device=box_coords.device)
            sparse, dense = model.sam_prompt_encoder(points=(box_coords, box_labels), boxes=None, masks=None)
            high_res = [level[-1].unsqueeze(0) for level in predictor._features['high_res_feats']]
            low_res, _, _, _ = model.sam_mask_decoder(
                image_embeddings=predictor._features['image_embed'][-1].unsqueeze(0),
                image_pe=model.sam_prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
                multimask_output=False, repeat_image=False, high_res_features=high_res)
        logits = predictor._transforms.postprocess_masks(low_res.float(), predictor._orig_hw[-1])[0, 0]

        truth = torch.from_numpy(target.astype(np.float32)).to(logits.device)
        prob = torch.sigmoid(logits)
        dice = 1 - (2 * (prob * truth).sum() + 1) / (prob.sum() + truth.sum() + 1)
        loss = F.binary_cross_entropy_with_logits(logits, truth) + dice
        (loss / accumulate).backward()           # gradient accumulation = bigger effective batch
        running.append(loss.item())

        if step % accumulate == 0:
            optimizer.step()
            optimizer.zero_grad()
            update = step // accumulate
            if update % 100 == 0:
                print(f'update {update}/{steps}  loss {np.mean(running):.4f}  '
                      f'{(time.time() - start) / 60:.1f} min', flush=True)
                running = []
            if update % save_every == 0 or update == steps:
                torch.save({'model': model.state_dict()}, out_path)    # same format as SAM2 checkpoints
                print(f'saved {out_path}', flush=True)
    return out_path

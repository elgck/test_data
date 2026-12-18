"""
3D segmentation with a SAM2-style VIDEO predictor (used by SAM2 and MedSAM2).

A CT scan is treated as a video: each axial slice is a frame. For each object we give one
box on its key slice, and the model tracks the object through the other slices, forwards
and backwards. This mirrors MedSAM2's own 3D CT inference script.

The model-specific part (how frames are fed in) is passed in as `make_state`.
"""
from pathlib import Path

import numpy as np

from kidneyseg import prompts as P
from kidneyseg.volumes import (DEFAULT_WINDOW, frames_to_ras, load_canonical, ras_to_frames,
                               to_original, window_uint8)


def load_prompt_structures(case, source, prompt_dir=None):
    """Masks to draw boxes from, as frames; None if this scan has no prompt source."""
    if source == 'gt':
        if case['label'] is None:
            return None
        label, _, _ = load_canonical(case['label'])
        return P.structures_from_kits(ras_to_frames(np.rint(label).astype(np.int16)))
    if source == 'totalseg':
        path = Path(prompt_dir) / f"{case['case_id']}.nii.gz"
        if not path.exists():
            return None
        pred, _, _ = load_canonical(path)
        return P.structures_from_totalseg(ras_to_frames(np.rint(pred).astype(np.int16)))
    raise ValueError(f'unknown prompt source {source}')


def segment_case(predictor, make_state, case, structures, window=DEFAULT_WINDOW,
                 min_voxels=50, box_margin=0, keep_largest=True):
    """Segment every prompted object in one scan. Returns (NIfTI label map, number of objects)."""
    ct, canonical, original = load_canonical(case['image'])
    frames = ras_to_frames(window_uint8(ct, window))            # (slices, rows, cols), 0-255
    for name, mask in structures.items():
        if mask.shape != frames.shape:
            raise ValueError(f'{name} prompt mask {mask.shape} does not match scan {frames.shape}')

    prompts = P.make_prompts(structures, min_voxels, box_margin)
    object_masks = []
    if prompts:
        state = make_state(frames)
        for name, key_slice, box in prompts:
            mask = np.zeros(frames.shape, dtype=bool)
            for reverse in (False, True):            # track up the scan, then down
                predictor.reset_state(state)
                predictor.add_new_points_or_box(inference_state=state, frame_idx=key_slice,
                                                obj_id=1, box=box)
                for frame_idx, _, mask_logits in predictor.propagate_in_video(state, reverse=reverse):
                    mask[frame_idx] |= (mask_logits[0] > 0.0).cpu().numpy()[0]
            if keep_largest:
                mask = P.largest_component(mask)
            object_masks.append((name, mask))

    label_frames = P.assemble(object_masks, frames.shape)
    return to_original(frames_to_ras(label_frames), canonical, original), len(prompts)


def run(predictor, make_state, cases, out_dir, prompt_source, prompt_dir, window,
        min_voxels, box_margin):
    """Loop over scans; saves <out_dir>/<case_id>.nii.gz in KiTS numbering."""
    import nibabel as nib
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, case in enumerate(cases, 1):
        structures = load_prompt_structures(case, prompt_source, prompt_dir)
        if structures is None:
            print(f"[{i}/{len(cases)}] {case['case_id']}: no {prompt_source} prompts available, skipped")
            continue
        try:
            label_img, n_objects = segment_case(predictor, make_state, case, structures, window,
                                                min_voxels, box_margin)
            nib.save(label_img, out_dir / f"{case['case_id']}.nii.gz")
            print(f"[{i}/{len(cases)}] {case['case_id']}: {n_objects} objects", flush=True)
        except Exception as e:                     # one bad scan shouldn't stop the rest
            print(f"[{i}/{len(cases)}] {case['case_id']}: FAILED ({e})", flush=True)

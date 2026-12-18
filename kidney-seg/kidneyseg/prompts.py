"""
Box prompts for SAM-type models (SAM2, MedSAM2), and turning their masks back into label maps.

SAM-type models don't decide WHAT to segment: you give them a box around each object.
Boxes can come from:
    'gt'        the annotation itself - the usual "prompted" benchmark, an upper bound;
                not possible on new patients
    'totalseg'  TotalSegmentator's zero-shot prediction - fully automatic, works on
                unlabelled scans, but has no tumour class (so no tumour prompts)

Everything here works on FRAMES: arrays shaped (slices, rows, cols) from volumes.ras_to_frames.
Boxes are [x0, y0, x1, y1] = [col_min, row_min, col_max, row_max] in pixels (SAM's convention).
"""
import numpy as np
from scipy import ndimage

from kidneyseg.labels import KITS_LABELS, TOTALSEG_LABELS

# Order matters when objects overlap: later ones win (a tumour inside a kidney stays tumour)
STRUCTURE_ORDER = ['kidney', 'cyst', 'tumor']


def structures_from_kits(label_frames):
    """KiTS label -> one yes/no mask per structure. 'kidney' = whole organ (kidney+tumour+cyst)."""
    return {'kidney': label_frames > 0,
            'tumor': label_frames == KITS_LABELS['tumor'],
            'cyst': label_frames == KITS_LABELS['cyst']}


def structures_from_totalseg(pred_frames):
    """TotalSegmentator prediction -> the same masks (it has no tumour class)."""
    kidney = np.isin(pred_frames, [TOTALSEG_LABELS['kidney_right'], TOTALSEG_LABELS['kidney_left']])
    cyst = np.isin(pred_frames, [TOTALSEG_LABELS['kidney_cyst_left'], TOTALSEG_LABELS['kidney_cyst_right']])
    return {'kidney': kidney | cyst, 'cyst': cyst}


def objects_3d(mask, min_voxels):
    """Split a mask into separate objects (connected components), dropping tiny specks."""
    labelled, n = ndimage.label(mask)
    if n == 0:
        return []
    sizes = ndimage.sum(mask, labelled, index=range(1, n + 1))
    return [labelled == i + 1 for i, size in enumerate(sizes) if size >= min_voxels]


def box_2d(mask2d, margin=0):
    """Tight box around a 2D mask, optionally widened by `margin` pixels (clipped to the image)."""
    rows, cols = np.nonzero(mask2d)
    h, w = mask2d.shape
    return np.array([max(cols.min() - margin, 0), max(rows.min() - margin, 0),
                     min(cols.max() + margin, w - 1), min(rows.max() + margin, h - 1)], dtype=np.float32)


def key_slice_prompt(object_frames, margin=0):
    """The slice where the object is largest, and the box around it there."""
    areas = object_frames.reshape(object_frames.shape[0], -1).sum(axis=1)
    key = int(np.argmax(areas))
    return key, box_2d(object_frames[key], margin)


def make_prompts(structures, min_voxels=50, margin=0):
    """[(structure name, key slice, box), ...] for every object of every structure."""
    prompts = []
    for name in STRUCTURE_ORDER:
        if name not in structures:
            continue
        for obj in objects_3d(structures[name], min_voxels):
            key, box = key_slice_prompt(obj, margin)
            prompts.append((name, key, box))
    return prompts


def largest_component(mask):
    """Keep only the biggest connected piece (removes stray false positives)."""
    labelled, n = ndimage.label(mask)
    if n <= 1:
        return mask
    sizes = ndimage.sum(mask, labelled, index=range(1, n + 1))
    return labelled == (int(np.argmax(sizes)) + 1)


def assemble(object_masks, shape):
    """[(structure name, 3D mask), ...] -> one KiTS-numbered label map (priority by STRUCTURE_ORDER)."""
    label = np.zeros(shape, dtype=np.uint8)
    for name in STRUCTURE_ORDER:
        for structure, mask in object_masks:
            if structure == name:
                label[mask] = KITS_LABELS[name]
    return label


def training_samples(label_frames, min_pixels=20):
    """Every (slice, structure, object number) in a label volume, for 2D fine-tuning.
    Only indices are stored (not masks), so this stays small; use sample_target() for the mask."""
    samples = []
    structures = structures_from_kits(label_frames)
    for z in range(label_frames.shape[0]):
        for name in STRUCTURE_ORDER:
            mask2d = structures[name][z]
            if mask2d.sum() < min_pixels:
                continue
            labelled, n = ndimage.label(mask2d)
            for i in range(1, n + 1):
                if (labelled == i).sum() >= min_pixels:
                    samples.append((z, name, i))
    return samples


def sample_target(label_frames, z, name, object_number):
    """The 2D mask for one entry from training_samples()."""
    labelled, _ = ndimage.label(structures_from_kits(label_frames[z:z + 1])[name][0])
    return labelled == object_number

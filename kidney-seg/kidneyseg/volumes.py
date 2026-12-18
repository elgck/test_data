"""
Loading CT volumes in a fixed orientation, turning them into 2D slices for SAM-type models,
and saving results back in the scan's original orientation.

Why: scans arrive in different orientations (RAS, LPS, ...). We reorient every scan to RAS
("closest canonical"), work there, then put the result back exactly as the original file was.
"""
import nibabel as nib
import numpy as np

# Abdominal soft-tissue window in Hounsfield units (the Universal Model uses the same range)
DEFAULT_WINDOW = (-175.0, 250.0)


def load_canonical(path):
    """Load a NIfTI file reoriented to RAS. Returns (array, canonical image, original image)."""
    original = nib.load(path)
    canonical = nib.as_closest_canonical(original)    # same voxels, axes reordered/flipped to RAS
    return np.asarray(canonical.dataobj), canonical, original


def to_original(data_ras, canonical, original, dtype=np.uint8):
    """Put an array computed in RAS back into the original file's orientation and grid."""
    transform = nib.orientations.ornt_transform(nib.io_orientation(canonical.affine),
                                                nib.io_orientation(original.affine))
    data = nib.orientations.apply_orientation(data_ras, transform)
    if data.shape != original.shape[:3]:
        raise ValueError(f'reoriented shape {data.shape} != original {original.shape[:3]}')
    out = nib.Nifti1Image(np.asarray(data, dtype=dtype), original.affine)
    out.header.set_data_dtype(dtype)
    return out


def window_uint8(volume, window=DEFAULT_WINDOW):
    """Clip HU to the window and scale to 0-255 (what image models expect)."""
    lo, hi = window
    clipped = np.clip(np.asarray(volume, dtype=np.float32), lo, hi)
    return np.round((clipped - lo) / (hi - lo) * 255.0).astype(np.uint8)


# RAS volume (x: right->left, y: posterior->anterior, z: inferior->superior)
#   <-> stack of axial frames (z, rows, cols) shown the radiological way:
#       rows top = anterior, cols left = patient's right.
def ras_to_frames(volume):
    return np.ascontiguousarray(np.transpose(volume[:, ::-1, :], (2, 1, 0)))


def frames_to_ras(frames):
    return np.ascontiguousarray(np.transpose(frames, (2, 1, 0))[:, ::-1, :])

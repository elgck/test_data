"""
Universal Model on CT: fully automatic (no prompts) kidney / tumour / cyst segmentation,
with the published weights or your fine-tuned ones.

Usage (in the 'universal' environment):
    python models/universal_model/predict.py --manifest <manifest.csv>
    python models/universal_model/predict.py --manifest <...> --weights $KIDNEYSEG_WORK/finetuned/universal_swinunetr/model.pt
    ... --backbone unet   ... --split all   ... --dry-run

Output (KiTS numbering: 1 kidney, 2 tumour, 3 cyst), in each scan's original grid:
    $KIDNEYSEG_WORK/predictions/universal_<backbone>[_ft]/<manifest name>/<case>.nii.gz

Reminder: KiTS was in this model's training data, so zero-shot KiTS scores are optimistic.
"""
import argparse
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'kidneyseg').is_dir())
sys.path.insert(0, str(ROOT))

import nibabel as nib                                  # noqa: E402
import numpy as np                                     # noqa: E402

from kidneyseg import paths                            # noqa: E402
from kidneyseg.cases import pending, read_manifest     # noqa: E402
from kidneyseg.device import pick_device               # noqa: E402

import universal                                       # noqa: E402  (file next to this script)


def parse_args():
    p = argparse.ArgumentParser(description='Universal Model predictions.')
    p.add_argument('--manifest', required=True)
    p.add_argument('--split', default='test')
    p.add_argument('--include-noised', action='store_true')
    p.add_argument('--backbone', choices=list(universal.WEIGHTS), default='swinunetr')
    p.add_argument('--weights', help='Fine-tuned weights (default: published weights)')
    p.add_argument('--threshold', type=float, default=0.5)
    p.add_argument('--overlap', type=float, default=0.5, help='Sliding-window overlap')
    p.add_argument('--tag')
    p.add_argument('--out-dir')
    p.add_argument('--device', default='auto', choices=['auto', 'cuda', 'mps', 'cpu'])
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    return p.parse_args()


def predict_case(model, transforms, image_path, device, threshold, overlap):
    import torch
    from monai.data import MetaTensor
    from monai.inferers import sliding_window_inference
    from monai.transforms import Invertd

    data = transforms({'image': str(image_path)})
    image = data['image'].unsqueeze(0).to(device)
    with torch.no_grad(), torch.autocast('cuda', enabled=str(device) == 'cuda'):
        logits = sliding_window_inference(image, universal.ROI, 1, model, overlap=overlap, mode='gaussian')
    probs = torch.sigmoid(universal.kidney_logits(logits.float()))[0].cpu().numpy()
    label = universal.probabilities_to_kits(probs, threshold)

    # Undo the resampling/reorientation so the result lines up with the original scan
    data['pred'] = MetaTensor(torch.from_numpy(label[None]).float(), meta=data['image'].meta)
    inverted = Invertd(keys='pred', transform=transforms, orig_keys='image', nearest_interp=True)(data)
    label = np.rint(inverted['pred'][0].cpu().numpy()).astype(np.uint8)

    original = nib.load(image_path)
    if label.shape != original.shape[:3]:
        raise ValueError(f'prediction {label.shape} does not match scan {original.shape[:3]}')
    out = nib.Nifti1Image(label, original.affine)
    out.header.set_data_dtype(np.uint8)
    return out


def main():
    args = parse_args()
    manifest = Path(args.manifest)
    cases = read_manifest(manifest, split=args.split, include_noised=args.include_noised)
    weights = Path(args.weights) if args.weights else universal.default_weights(args.backbone)
    tag = args.tag or f'universal_{args.backbone}' + ('_ft' if args.weights else '')
    out_dir = Path(args.out_dir) if args.out_dir else paths.predictions_dir() / tag / manifest.stem
    todo = pending(cases, out_dir, args.overwrite)
    print(f'Universal Model ({args.backbone}): {weights}')
    print(f'{len(cases)} scans in split "{args.split}", {len(todo)} to predict -> {out_dir}')
    if args.dry_run or not todo:
        return
    if not weights.exists():
        raise SystemExit(f'Weights not found: {weights}\nRun: bash models/universal_model/setup.sh')

    device = pick_device(args.device)
    model = universal.build_model(args.backbone, weights, device).eval()
    transforms = universal.preprocessing()
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, case in enumerate(todo, 1):
        try:
            nib.save(predict_case(model, transforms, case['image'], device, args.threshold, args.overlap),
                     out_dir / f"{case['case_id']}.nii.gz")
            print(f"[{i}/{len(todo)}] {case['case_id']}", flush=True)
        except Exception as e:
            print(f"[{i}/{len(todo)}] {case['case_id']}: FAILED ({e})", flush=True)


if __name__ == '__main__':
    main()

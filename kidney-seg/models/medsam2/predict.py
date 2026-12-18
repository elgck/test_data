"""
MedSAM2 on CT: 3D segmentation from box prompts (published weights, or your fine-tuned ones).

MedSAM2 needs a box per object. --prompts chooses where boxes come from:
    gt        from the annotation (standard prompted benchmark; needs labels)
    totalseg  from TotalSegmentator's zero-shot prediction (fully automatic; run
              models/totalseg_zeroshot/predict.py on the same manifest first). No tumour boxes.

Usage (in the 'medsam2' environment):
    python models/medsam2/predict.py --manifest <manifest.csv> --prompts gt
    python models/medsam2/predict.py --manifest <manifest.csv> --prompts totalseg --split all
    python models/medsam2/predict.py --manifest <...> --prompts gt --checkpoint $KIDNEYSEG_WORK/finetuned/medsam2_latest/model.pt
    ... --dry-run

Output (KiTS numbering: 1 kidney, 2 tumour, 3 cyst):
    $KIDNEYSEG_WORK/predictions/medsam2_<variant>_<prompts>[_ft]/<manifest name>/<case>.nii.gz
"""
import argparse
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'kidneyseg').is_dir())
sys.path.insert(0, str(ROOT))

from kidneyseg import paths                            # noqa: E402
from kidneyseg.cases import pending, read_manifest     # noqa: E402
from kidneyseg.device import pick_device               # noqa: E402
from kidneyseg.volumes import DEFAULT_WINDOW           # noqa: E402

import medsam2_model                                   # noqa: E402  (file next to this script)


def parse_args():
    p = argparse.ArgumentParser(description='MedSAM2 3D predictions from box prompts.')
    p.add_argument('--manifest', required=True)
    p.add_argument('--split', default='test')
    p.add_argument('--include-noised', action='store_true')
    p.add_argument('--prompts', choices=['gt', 'totalseg'], required=True)
    p.add_argument('--prompt-dir', help='TotalSegmentator predictions (default: its usual output folder)')
    p.add_argument('--variant', choices=list(medsam2_model.CHECKPOINTS), default='latest')
    p.add_argument('--checkpoint', help='Fine-tuned weights (default: published MedSAM2 weights)')
    p.add_argument('--window', type=float, nargs=2, default=DEFAULT_WINDOW, metavar=('LOW', 'HIGH'))
    p.add_argument('--min-voxels', type=int, default=50, help='Ignore prompt objects smaller than this')
    p.add_argument('--box-margin', type=int, default=0, help='Widen boxes by this many pixels')
    p.add_argument('--tag', help='Output folder name (default built from the options)')
    p.add_argument('--out-dir')
    p.add_argument('--device', default='auto', choices=['auto', 'cuda', 'mps', 'cpu'])
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    return p.parse_args()


def main():
    args = parse_args()
    manifest = Path(args.manifest)
    cases = read_manifest(manifest, split=args.split, include_noised=args.include_noised)
    prompt_dir = Path(args.prompt_dir) if args.prompt_dir else \
        paths.predictions_dir() / 'totalseg_zeroshot' / manifest.stem
    tag = args.tag or f"medsam2_{args.variant}_{args.prompts}" + ('_ft' if args.checkpoint else '')
    out_dir = Path(args.out_dir) if args.out_dir else paths.predictions_dir() / tag / manifest.stem
    todo = pending(cases, out_dir, args.overwrite)

    checkpoint = medsam2_model.checkpoint_path(args.variant, args.checkpoint)
    print(f'MedSAM2 {args.variant}: {checkpoint}')
    print(f'Prompts: {args.prompts}' + (f' from {prompt_dir}' if args.prompts == 'totalseg' else ''))
    print(f'{len(cases)} scans in split "{args.split}", {len(todo)} to predict -> {out_dir}')
    if args.dry_run or not todo:
        return

    import torch
    from kidneyseg.sam3d import run
    device = pick_device(args.device)
    predictor = medsam2_model.build_video_predictor(args.variant, args.checkpoint, device)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=device == 'cuda'):
        run(predictor, medsam2_model.make_state_fn(predictor, device), todo, out_dir, args.prompts, prompt_dir,
            tuple(args.window), args.min_voxels, args.box_margin)


if __name__ == '__main__':
    main()

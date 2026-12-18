"""
Fine-tune MedSAM2's mask decoder on the manifest's training scans (2D slices + box prompts).
The image encoder stays frozen; see kidneyseg/sam_finetune.py for what happens each step.

Usage (in the 'medsam2' environment, on a GPU):
    python models/medsam2/finetune.py --manifest $KIDNEYSEG_WORK/manifests/kits_ncct.csv
    python models/medsam2/finetune.py --manifest <...> --steps 2000     # quicker run

Saves $KIDNEYSEG_WORK/finetuned/medsam2_<variant>/model.pt (every --save-every updates and at the end).
Then predict with it:
    python models/medsam2/predict.py --manifest <...> --prompts gt --checkpoint <that file>
"""
import argparse
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'kidneyseg').is_dir())
sys.path.insert(0, str(ROOT))

from kidneyseg import paths                    # noqa: E402
from kidneyseg.cases import read_manifest      # noqa: E402
from kidneyseg.device import pick_device       # noqa: E402
from kidneyseg.volumes import DEFAULT_WINDOW   # noqa: E402

import medsam2_model                           # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description='Fine-tune MedSAM2 on 2D slices with box prompts.')
    p.add_argument('--manifest', required=True)
    p.add_argument('--include-noised', action='store_true', help='Also train on *_noised scans')
    p.add_argument('--variant', choices=list(medsam2_model.CHECKPOINTS), default='latest')
    p.add_argument('--start-from', help='Checkpoint to start from (default: published weights)')
    p.add_argument('--steps', type=int, default=20000, help='Optimiser updates')
    p.add_argument('--accumulate', type=int, default=8, help='Slices per update (effective batch size)')
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--box-jitter', type=int, default=10, help='Max random pixels added to each box edge')
    p.add_argument('--train-prompt-encoder', action='store_true')
    p.add_argument('--window', type=float, nargs=2, default=DEFAULT_WINDOW, metavar=('LOW', 'HIGH'))
    p.add_argument('--save-every', type=int, default=2000)
    p.add_argument('--out')
    p.add_argument('--device', default='auto', choices=['auto', 'cuda', 'mps', 'cpu'])
    return p.parse_args()


def main():
    args = parse_args()
    cases = read_manifest(args.manifest, split='train', labelled_only=True, include_noised=args.include_noised)
    if not cases:
        raise SystemExit('No labelled training scans in the manifest.')
    out = Path(args.out) if args.out else paths.work_dir() / 'finetuned' / f'medsam2_{args.variant}' / 'model.pt'
    print(f'{len(cases)} training scans -> {out}')

    from kidneyseg.sam_finetune import finetune
    device = pick_device(args.device)
    model = medsam2_model.build_image_model(args.variant, args.start_from, device)
    finetune(model, cases, out, steps=args.steps, lr=args.lr, accumulate=args.accumulate,
             max_jitter=args.box_jitter, train_prompt_encoder=args.train_prompt_encoder,
             save_every=args.save_every, window=tuple(args.window), device=device)


if __name__ == '__main__':
    main()

"""
MAC ONLY - Re-save TotalSegmentator's GPU-tagged weights so they load without an NVIDIA GPU.
Not needed on an HPC with NVIDIA GPUs: there, use the original checkpoint.

Usage:
    python models/totalseg_finetune/make_cpu_checkpoint.py
    (then train with -pretrained_weights $KIDNEYSEG_WORK/pretrained/totalseg_organs_cpu.pth)
"""
import argparse
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'kidneyseg').is_dir())
sys.path.insert(0, str(ROOT))

import torch                          # noqa: E402

from kidneyseg import paths           # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description='Make a CPU-loadable copy of a GPU checkpoint.')
    p.add_argument('--source', default=str(paths.totalseg_organs_model() / 'fold_0' / 'checkpoint_final.pth'))
    p.add_argument('--dest', default=str(paths.work_dir() / 'pretrained' / 'totalseg_organs_cpu.pth'))
    return p.parse_args()


def main():
    args = parse_args()
    source, dest = Path(args.source).expanduser(), Path(args.dest).expanduser()
    checkpoint = torch.load(source, map_location='cpu', weights_only=False)   # move tensors to CPU
    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'network_weights': checkpoint['network_weights']}, dest)     # only part fine-tuning needs
    print(f'Saved CPU copy to {dest}')


if __name__ == '__main__':
    main()

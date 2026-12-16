"""Re-save TotalSegmentator's GPU-tagged weights so they load on a Mac (CPU/MPS)."""
from pathlib import Path
import torch

source = (Path.home() / '.totalsegmentator' / 'nnunet' / 'results'
          / 'Dataset291_TotalSegmentator_part1_organs_1559subj'
          / 'nnUNetTrainerNoMirroring__nnUNetPlans__3d_fullres'
          / 'fold_0' / 'checkpoint_final.pth')

destination = Path.home() / 'nnUnet' / 'pretrained' / 'totalseg_organs_cpu.pth'


def main():
    # map_location='cpu' moves every stored tensor onto the CPU as it loads.
    # weights_only=False allows the extra (non-tensor) info nnU-Net saves in its checkpoints.
    checkpoint = torch.load(source, map_location='cpu', weights_only=False)

    # nnU-Net's fine-tuning only reads the 'network_weights' entry, so keep just that
    # (drops the optimiser state etc. and makes the file smaller)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'network_weights': checkpoint['network_weights']}, destination)
    print(f'Saved CPU copy to {destination}')


if __name__ == '__main__':
    main()
"""
Copy the custom trainers in Scripts/trainers/ into nnU-Net's installed package,
where nnUNetv2_train can find them.

Run once per machine/environment, and again after editing a trainer or reinstalling nnU-Net:
    conda activate totalseg
    python models/totalseg_finetune/install_trainers.py
"""
import shutil
from pathlib import Path

import nnunetv2


def main():
    # nnunetv2.__file__ is the path of the installed package's __init__.py
    variants_dir = Path(nnunetv2.__file__).parent / 'training' / 'nnUNetTrainer' / 'variants'
    trainers_dir = Path(__file__).resolve().parent / 'trainers'

    for trainer_file in sorted(trainers_dir.glob('nnUNetTrainer_*.py')):
        shutil.copy(trainer_file, variants_dir / trainer_file.name)
        print(f'Installed {trainer_file.name} -> {variants_dir}')


if __name__ == '__main__':
    main()

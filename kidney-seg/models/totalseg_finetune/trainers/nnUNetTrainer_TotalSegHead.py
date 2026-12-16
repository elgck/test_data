"""
Custom nnU-Net trainers: fine-tune TotalSegmentator while KEEPING its final (labelling) layer
for the labels that match, so kidney and cyst don't start from scratch.

nnU-Net only finds trainers inside its own installed package, so this file is copied there by:
    python models/totalseg_finetune/install_trainers.py

Trainers (use with -tr):
    nnUNetTrainer_TotalSegHead             real run: 250 epochs, learning rate 1e-3
    nnUNetTrainer_TotalSegHead_QuickTest   pipeline check: 2 tiny epochs, no final validation

Still pass -pretrained_weights as usual: nnU-Net loads the rest of the network from it,
and these trainers then fill in the final layer from the same TotalSegmentator model.
"""
import json
import os
from pathlib import Path

import torch
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

# For each of OUR labels (names from our dataset.json): which TotalSegmentator labels to start from.
# Several names = their weights are averaged. Empty list = starts random and is learnt.
LABEL_SOURCES = {
    'background': ['background'],
    'kidney': ['kidney_right', 'kidney_left'],
    'tumor': [],
    'cyst': ['kidney_cyst_left', 'kidney_cyst_right'],
}

# TotalSegmentator's organs model (contains kidneys + kidney cysts).
# Override with the environment variable TOTALSEG_MODEL_DIR if yours is elsewhere.
TOTALSEG_HOME = Path(os.environ.get('TOTALSEG_HOME_DIR', Path.home() / '.totalsegmentator'))
TOTALSEG_MODEL = (TOTALSEG_HOME / 'nnunet' / 'results'
                  / 'Dataset291_TotalSegmentator_part1_organs_1559subj'
                  / 'nnUNetTrainerNoMirroring__nnUNetPlans__3d_fullres')


class nnUNetTrainer_TotalSegHead(nnUNetTrainer):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 250
        self.initial_lr = 1e-3      # gentler than the default 1e-2, so pretrained knowledge is kept

    def on_train_start(self):
        # nnU-Net calls this once before the first training step, after -pretrained_weights is loaded
        super().on_train_start()
        if self.current_epoch == 0:     # fresh start only, not when continuing with --c
            self.copy_totalseg_output_layers()

    def copy_totalseg_output_layers(self):
        model_dir = Path(os.environ.get('TOTALSEG_MODEL_DIR', TOTALSEG_MODEL))
        with open(model_dir / 'dataset.json') as f:
            ts_labels = json.load(f)['labels']                 # TotalSegmentator: name -> number
        our_labels = self.dataset_json['labels']               # ours: name -> number

        missing = [n for names in LABEL_SOURCES.values() for n in names if n not in ts_labels]
        missing += [n for n in LABEL_SOURCES if n not in our_labels]
        if missing:
            raise RuntimeError(f'Label names not found: {missing}. Compare LABEL_SOURCES with '
                               f'{model_dir}/dataset.json and your own dataset.json')

        # map_location='cpu' so a checkpoint saved on a CUDA GPU also loads on a Mac
        checkpoint = torch.load(model_dir / 'fold_0' / 'checkpoint_final.pth',
                                map_location='cpu', weights_only=False)
        ts_weights = checkpoint['network_weights']

        net = self.network
        if hasattr(net, 'module'):      # unwrap multi-GPU wrapper
            net = net.module
        if hasattr(net, '_orig_mod'):   # unwrap torch.compile wrapper
            net = net._orig_mod
        own = net.state_dict()

        # The final labelling layers (one per decoder level, for deep supervision).
        # Each weight array has one row per label: copy/average TotalSegmentator's rows into ours.
        layers = [k for k in own if '.seg_layers.' in k]
        for key in layers:
            for our_name, ts_names in LABEL_SOURCES.items():
                if ts_names:
                    rows = [ts_labels[n] for n in ts_names]
                    own[key][our_labels[our_name]] = ts_weights[key][rows].mean(dim=0).to(own[key].device)
        net.load_state_dict(own)

        copied = {k: v for k, v in LABEL_SOURCES.items() if v}
        self.print_to_log_file(f'Copied TotalSegmentator output weights into {len(layers)} layers: {copied}')


class nnUNetTrainer_TotalSegHead_QuickTest(nnUNetTrainer_TotalSegHead):
    """Same as above but tiny, for checking the pipeline only (results are meaningless)."""

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 2
        self.num_iterations_per_epoch = 10
        self.num_val_iterations_per_epoch = 5

    def perform_actual_validation(self, save_probabilities: bool = False):
        self.print_to_log_file('QuickTest: skipping final validation')

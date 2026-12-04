'''Data needs to be formatted for finetuning:

nnUnet/dataset/
├── imagesTr/   KiTS-00000_0000.nii.gz, ...   (the _0000 suffix = channel 0, CT)
├── labelsTr/   KiTS-00000.nii.gz, ...        (integer labels, same shape as images)
└── dataset.

'''


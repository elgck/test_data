"""Pick where models run: NVIDIA GPU, Apple GPU or CPU."""


def pick_device(choice='auto'):
    if choice != 'auto':
        return choice
    import torch            # imported here so scripts that don't need PyTorch still start quickly
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'

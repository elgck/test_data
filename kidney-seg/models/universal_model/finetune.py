"""
Fine-tune the Universal Model on the manifest's training scans.

Only the kidney-related outputs are trained (kidney, kidney tumour, kidney cyst); the other
29 organ outputs get no loss, the same "partial labels" idea the model was built on.
The whole network is updated, at a small learning rate, on random 96x96x96 patches.

Usage (in the 'universal' environment, on a GPU):
    python models/universal_model/finetune.py --manifest $KIDNEYSEG_WORK/manifests/kits_ncct.csv
    python models/universal_model/finetune.py --manifest <...> --epochs 5      # quick check

Saves $KIDNEYSEG_WORK/finetuned/universal_<backbone>/model.pt (every --save-every epochs and at the end).
Then: python models/universal_model/predict.py --manifest <...> --weights <that file>
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'kidneyseg').is_dir())
sys.path.insert(0, str(ROOT))

from kidneyseg import paths                    # noqa: E402
from kidneyseg.cases import read_manifest      # noqa: E402
from kidneyseg.device import pick_device       # noqa: E402

import universal                               # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description='Fine-tune the Universal Model on kidney labels.')
    p.add_argument('--manifest', required=True)
    p.add_argument('--include-noised', action='store_true')
    p.add_argument('--backbone', choices=list(universal.WEIGHTS), default='swinunetr')
    p.add_argument('--start-from', help='Weights to start from (default: published weights)')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--patches', type=int, default=2, help='Random patches per scan per step')
    p.add_argument('--cache-rate', type=float, default=1.0, help='Share of preprocessed scans kept in RAM')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--save-every', type=int, default=10)
    p.add_argument('--out')
    p.add_argument('--device', default='auto', choices=['auto', 'cuda', 'mps', 'cpu'])
    return p.parse_args()


def training_transforms(patches):
    """Original preprocessing + random patches (2 of 3 centred on kidney) + mild intensity changes."""
    from monai.transforms import (Compose, CropForegroundd, RandCropByPosNegLabeld, RandScaleIntensityd,
                                  RandShiftIntensityd, SpatialPadd)
    keys = ['image', 'label']
    # One flat list: CacheDataset caches everything before the first random step, so the slow
    # loading/resampling happens once, not every epoch
    return Compose(list(universal.preprocessing(with_label=True).transforms) + [
        CropForegroundd(keys=keys, source_key='image'),          # trim empty air around the body
        SpatialPadd(keys=keys, spatial_size=universal.ROI),
        RandCropByPosNegLabeld(keys=keys, label_key='label', spatial_size=universal.ROI,
                               pos=2, neg=1, num_samples=patches),
        RandScaleIntensityd(keys=['image'], factors=0.1, prob=0.3),
        RandShiftIntensityd(keys=['image'], offsets=0.1, prob=0.3),
    ])


def loss_fn(logits, label):
    """BCE + Dice on the three kidney outputs; label is KiTS numbering (1 kidney, 2 tumour, 3 cyst)."""
    import torch
    import torch.nn.functional as F
    outputs = universal.kidney_logits(logits)                             # (B, 3, X, Y, Z)
    target = torch.cat([label == 1, label == 2, label == 3], dim=1).float()
    bce = F.binary_cross_entropy_with_logits(outputs, target)
    prob = torch.sigmoid(outputs)
    dims = (0, 2, 3, 4)
    dice = 1 - (2 * (prob * target).sum(dims) + 1) / (prob.sum(dims) + target.sum(dims) + 1)
    return bce + dice.mean()


def main():
    args = parse_args()
    cases = read_manifest(args.manifest, split='train', labelled_only=True, include_noised=args.include_noised)
    if not cases:
        raise SystemExit('No labelled training scans in the manifest.')
    start = Path(args.start_from) if args.start_from else universal.default_weights(args.backbone)
    out = Path(args.out) if args.out else paths.work_dir() / 'finetuned' / f'universal_{args.backbone}' / 'model.pt'
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f'{len(cases)} training scans, starting from {start} -> {out}')

    import torch
    from monai.data import CacheDataset, DataLoader

    device = pick_device(args.device)
    model = universal.build_model(args.backbone, start, device).train()
    files = [{'image': str(c['image']), 'label': str(c['label'])} for c in cases]
    dataset = CacheDataset(files, training_transforms(args.patches), cache_rate=args.cache_rate,
                           num_workers=args.workers)
    loader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=args.workers)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    use_amp = str(device) == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    for epoch in range(1, args.epochs + 1):
        losses, t0 = [], time.time()
        for batch in loader:
            # RandCropByPosNegLabeld gives several patches per scan; they arrive as one batch
            image, label = batch['image'].to(device), batch['label'].to(device)
            optimizer.zero_grad()
            with torch.autocast('cuda', enabled=use_amp):
                logits = model(image)
            loss = loss_fn(logits.float(), label)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.item())
        scheduler.step()
        print(f'epoch {epoch}/{args.epochs}  loss {sum(losses) / len(losses):.4f}  '
              f'lr {scheduler.get_last_lr()[0]:.2e}  {time.time() - t0:.0f}s', flush=True)
        if epoch % args.save_every == 0 or epoch == args.epochs:
            torch.save({'net': model.state_dict(), 'epoch': epoch}, out)
            print(f'saved {out}', flush=True)


if __name__ == '__main__':
    main()

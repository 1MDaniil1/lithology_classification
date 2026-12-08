"""Frozen or trainable ResNet18 + handcrafted features, linear CE head."""
import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
import faulthandler
import os
from collections import Counter
from pathlib import Path

REPO = Path(os.environ.get('LITHOLOGY_CNN_REPO', '/run/media/nilyamb/SATA/lithology-cnn-experiments'))
if not (REPO / 'experiment.py').is_file():
    REPO = Path('/home/nilyamb/lithology-cnn-experiments')
if not (REPO / 'experiment.py').is_file():
    raise FileNotFoundError('Set LITHOLOGY_CNN_REPO to the directory containing experiment.py')
sys.path.insert(0, str(REPO))

if os.environ.get('LITHOLOGY_DEBUG') == '1':
    faulthandler.enable()
    faulthandler.dump_traceback_later(120, repeat=True)

print('Loading NumPy / PyTorch...', flush=True)
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from PIL import Image, ImageOps
print('Loading torchvision...', flush=True)
from torchvision import transforms
from tqdm import tqdm

print('Loading experiment modules...', flush=True)
import experiment
from frozen_features import Tiles, digest, freeze, handcrafted
from models import build_model
from cnn_backbones import DIMENSIONS, feature_backbone


def hole_sampling_weights(rows):
    """Preserve class sampling mass; make holes equally likely within each class."""
    class_counts = Counter(r['label'] for r in rows)
    source_counts = Counter((r['label'], r['object_id'], r['hole']) for r in rows)
    hole_counts = Counter(key[0] for key in source_counts)
    return np.array([class_counts[r['label']] / (hole_counts[r['label']] *
                     source_counts[(r['label'], r['object_id'], r['hole'])]) for r in rows])


def noisy_background(image, mask, width, height, rng=None):
    """Noise at network resolution, only within fully masked original black regions."""
    letterbox = experiment.Letterbox(width, height)
    rgb = np.array(letterbox(image))
    valid_background = np.all(np.array(letterbox(mask)) == 255, axis=2)
    shape = (int(valid_background.sum()), 3)
    noise = (np.random.randint(0, 256, size=shape, dtype=np.uint8) if rng is None
             else rng.integers(0, 256, size=shape, dtype=np.uint8))
    rgb[valid_background] = noise
    return Image.fromarray(rgb)


def fixed_noisy_image(image, width, height, seed):
    """Stable by image pixels, independent of path, split and DataLoader workers."""
    rgb = np.array(image.convert('RGB'))
    key = hashlib.sha256(str(rgb.shape).encode() + rgb.tobytes()).digest()
    rng = np.random.default_rng(int.from_bytes(key[:8], 'little') ^ seed)
    mask = Image.fromarray(np.repeat((np.all(rgb == 0, axis=2).astype(np.uint8)*255)[:,:,None],3,axis=2))
    return noisy_background(image.convert('RGB'), mask, width, height, rng=rng)


class FixedNoiseTiles(Tiles):
    """Deterministic CNN input for feature scaling, validation, test and inference."""
    def __getitem__(self, i):
        with Image.open(self.args.data / self.rows[i]['image']) as source:
            image = fixed_noisy_image(source.convert('RGB'), self.args.width, self.args.height, self.args.seed)
        return self.transform(image)


class AugmentedTiles(torch.utils.data.Dataset):
    """Shared geometric/color augmentation; synthetic background only in CNN branch."""
    def __init__(self, samples, args, training=True):
        self.samples, self.args = samples, args
        self.training = training
        self.augment = transforms.Compose([
            transforms.ColorJitter(brightness=.20, contrast=.15, saturation=.15, hue=.005),
            transforms.RandomAutocontrast(p=.15),
        ])
        self.tensor = transforms.Compose([
            experiment.Letterbox(args.width, args.height), transforms.ToTensor(),
            transforms.Normalize(getattr(args, 'normalization_mean', (.485, .456, .406)),
                                 getattr(args, 'normalization_std', (.229, .224, .225))),
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        with Image.open(path) as source:
            image = source.convert('RGB')
        # Detect background before ColorJitter can clip dark rock to zero.
        mask = Image.fromarray(np.repeat((np.all(np.array(image) == 0, axis=2).astype(np.uint8)*255)[:,:,None],3,axis=2))
        if self.training and self.args.illumination_augmentation:
            if torch.rand(()).item() < .5:
                image, mask = ImageOps.mirror(image), ImageOps.mirror(mask)
            image = self.augment(image)
        if self.args.features == 'fusion':
            hand = torch.from_numpy(handcrafted(image, self.args.width, self.args.height, masked=True))
        if not self.training and self.args.always_noise_background:
            image = fixed_noisy_image(image, self.args.width, self.args.height, self.args.seed)
        elif self.training and self.args.background_noise_prob > 0 and torch.rand(()).item() < self.args.background_noise_prob:
            image = noisy_background(image, mask, self.args.width, self.args.height)
        pixels = self.tensor(image).flatten()
        if self.args.features == 'fusion':
            pixels = torch.cat([pixels, hand])
        return pixels, label


class TrainableFusion(nn.Module):
    """Train all CNN weights; standardize only fixed handcrafted descriptors."""
    def __init__(self, args, classes, mean, scale):
        super().__init__()
        arch = getattr(args, 'backbone', 'resnet18')
        self.backbone = (build_model('resnet18', classes, pretrained=args.init == 'imagenet')
                         if arch == 'resnet18' else feature_backbone(arch))
        self.transfer = None
        if getattr(args, 'dcid_checkpoint', None):
            from models import transfer_backbone
            self.transfer = transfer_backbone(self.backbone, 'resnet18', args.dcid_checkpoint)
            if self.transfer['source_config'].get('init') != 'scratch':
                raise ValueError('DCID checkpoint must have been trained with --init scratch (no ImageNet)')
        if arch.startswith('resnet'):
            self.backbone.fc = nn.Identity()
        self.width, self.height = args.width, args.height
        self.register_buffer('mean', torch.from_numpy(mean))
        self.register_buffer('scale', torch.from_numpy(scale))
        dimension = DIMENSIONS[arch] + len(mean)
        if getattr(args, 'head', 'linear') == 'mlp':
            self.head = nn.Sequential(nn.Linear(dimension, args.hidden_dim), nn.ReLU(),
                                      nn.Dropout(args.dropout), nn.Linear(args.hidden_dim, classes))
        else:
            self.head = nn.Sequential(nn.Dropout(args.dropout), nn.Linear(dimension, classes))

    def forward(self, x):
        end = 3 * self.width * self.height
        cnn = self.backbone(x[:, :end].reshape(-1, 3, self.height, self.width))
        hand = (x[:, end:] - self.mean) / self.scale
        return self.head(torch.cat([hand, cnn], dim=1))


def train_full_backbone(args, rows, classes, counts, y, masks, blocks):
    samples = [(str(args.data / r['image']), int(label)) for r, label in zip(rows, y)]
    train_samples = [samples[i] for i in np.flatnonzero(masks['train'])]
    if args.init != 'imagenet':
        args.normalization_mean, args.normalization_std = experiment.fit_train_normalization(
            train_samples, args.width, args.height)
        normalization = 'train RGB including black padding; clean images'
    else:
        args.normalization_mean = [.485, .456, .406]
        args.normalization_std = [.229, .224, .225]
        normalization = 'ImageNet RGB mean/std'
    raw = np.concatenate(blocks, axis=1) if blocks else np.empty((len(rows), 0), dtype=np.float32)
    mean = raw[masks['train']].mean(0).astype(np.float32)
    scale = np.maximum(raw[masks['train']].std(0), 1e-5).astype(np.float32)
    np.savez_compressed(args.output / 'handcrafted.npz', raw=raw, mean=mean, scale=scale)
    loaders = {}
    for split, mask in masks.items():
        selected = [samples[i] for i in np.flatnonzero(mask)]
        ds = AugmentedTiles(selected, args, training=split == 'train')
        sampler = None
        if split == 'train' and args.hole_balanced:
            train_rows = [rows[i] for i in np.flatnonzero(mask)]
            weights = hole_sampling_weights(train_rows)
            sampler = torch.utils.data.WeightedRandomSampler(
                weights, len(ds), replacement=True, generator=torch.Generator().manual_seed(args.seed))
            with (args.output / 'sampling_weights.csv').open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['image', 'label', 'object_id', 'hole', 'weight'])
                writer.writerows([r['image'], r['label'], r['object_id'], r['hole'], float(w)]
                                 for r, w in zip(train_rows, weights))
        loaders[split] = DataLoader(ds, batch_size=args.batch, shuffle=split == 'train' and sampler is None,
            sampler=sampler, num_workers=args.workers, worker_init_fn=experiment.seed_worker,
            generator=torch.Generator().manual_seed(args.seed))
    args.model, args.backbone_checkpoint = args.backbone, None
    args.freeze_backbone, args.unfreeze_last_block = False, False
    args.warmup_epochs = 3
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(classes=classes, counts=counts, model=f'{args.init}_full_{args.backbone}_{args.features}_ce',
                  normalization=normalization,
                  handcrafted_scaling='clean train only', cnn_scaling='none; learned features',
                  feature_dimension=DIMENSIONS[args.backbone] + len(mean), manifest_sha256=digest(args.data / 'tiles.jsonl'))
    (args.output / 'config.json').write_text(json.dumps(config, indent=2))
    shutil.copy2(args.data / 'tiles.jsonl', args.output / 'tiles.jsonl')
    for path in [Path(__file__), *[REPO / name for name in ('experiment.py', 'frozen_features.py', 'models.py', 'plot_history.py')]]:
        shutil.copy2(path, args.output / path.name)
    shutil.copy2(Path(__file__).with_name('cnn_backbones.py'), args.output / 'cnn_backbones.py')
    model = TrainableFusion(args, len(classes), mean, scale)
    if model.transfer is not None:
        config['transfer'] = model.transfer
        (args.output / 'config.json').write_text(json.dumps(config, indent=2))
    original_builder = experiment.build_model
    experiment.build_model = lambda *a, **kw: model
    print(f'Training ALL {args.backbone} weights; initialization={args.init}; {normalization}; features={args.features}; head={args.head}', flush=True)
    try:
        experiment.train(args, loaders, classes, counts)
    finally:
        experiment.build_model = original_builder


class FeatureClassifier(nn.Module):
    """Accept standardized cached features or packed augmented pixels/descriptors."""
    def __init__(self, backbone, mean, scale, args, classes):
        super().__init__()
        self.backbone = backbone
        self.width, self.height = args.width, args.height
        self.register_buffer('mean', torch.from_numpy(mean))
        self.register_buffer('scale', torch.from_numpy(scale))
        self.head = nn.Sequential(nn.Dropout(args.dropout), nn.Linear(len(mean), classes))

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, x):
        if x.shape[1] != len(self.mean):
            end = 3 * self.height * self.width
            with torch.no_grad():
                cnn = self.backbone(x[:, :end].reshape(-1, 3, self.height, self.width))
                x = (torch.cat([x[:, end:], cnn], dim=1) - self.mean) / self.scale
        return self.head(x)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--features', choices=['fusion', 'cnn'], default='fusion')
    parser.add_argument('--backbone', choices=list(DIMENSIONS), default='resnet18')
    parser.add_argument('--head', choices=['linear', 'mlp'], default='linear')
    parser.add_argument('--hidden-dim', type=int, default=256)
    parser.add_argument('--allow-missing-val-classes', action='store_true',
                        help='Allow hole-held-out val to omit classes; macro metrics use supported classes')
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument('--init', choices=['imagenet', 'scratch'], default='imagenet',
                        help='imagenet: frozen unless --train-backbone; scratch: train the whole CNN')
    initialization.add_argument('--dcid-checkpoint', type=Path,
                                help='Transfer backbone from DCID trained from scratch; train all layers')
    parser.add_argument('--train-backbone', action='store_true',
                        help='Train all backbone layers, including with ImageNet initialization')
    parser.add_argument('--no-amp', action='store_true', help='Disable mixed precision with a trainable backbone')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--width', type=int, default=498)
    parser.add_argument('--height', type=int, default=222)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--patience', type=int, default=15)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight-decay', type=float, default=5e-4)
    parser.add_argument('--dropout', type=float, default=.15)
    parser.add_argument('--class-balanced', action='store_true')
    parser.add_argument('--background-noise-prob', type=float, default=0.,
                        help='Train-only probability of replacing original black regions with RGB uniform noise')
    parser.add_argument('--always-noise-background', action='store_true',
                        help='RGB noise on all splits: fresh on train, deterministic per image on val/test')
    parser.add_argument('--hole-balanced', action='store_true',
                        help='Sample holes uniformly within each class; preserve class sampling proportions')
    parser.add_argument('--illumination-augmentation', action='store_true',
                        help='Fresh train flip, ColorJitter and autocontrast; no Gaussian blur')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.hidden_dim < 1:
        parser.error('--hidden-dim must be positive')
    if args.head == 'mlp' and not (args.init == 'scratch' or args.train_backbone or args.dcid_checkpoint):
        parser.error('MLP requires a trainable backbone: --init scratch or --train-backbone')
    if args.backbone != 'resnet18' and (args.init != 'scratch' or args.dcid_checkpoint is not None):
        parser.error('ResNet50 and EfficientNet currently require --init scratch without a checkpoint')
    if args.dcid_checkpoint is not None:
        args.dcid_checkpoint = args.dcid_checkpoint.resolve()
        if not args.dcid_checkpoint.is_file():
            parser.error('DCID checkpoint not found')
        args.init = 'checkpoint'
        args.train_backbone = True
    if args.always_noise_background:
        if args.background_noise_prob not in (0., 1.):
            parser.error('--always-noise-background requires probability 1; omit --background-noise-prob')
        args.background_noise_prob = 1.
    if args.seed < 0:
        parser.error('seed must be nonnegative')
    if not 0 <= args.background_noise_prob <= 1:
        parser.error('background-noise-prob must be between 0 and 1')
    args.data, args.output = args.data.resolve(), args.output.resolve()
    if args.output.exists() or args.output.is_relative_to(args.data):
        parser.error('Output must be a new directory outside the dataset')
    if min(args.width, args.height) < 32 or min(args.batch, args.patience) < 1 or args.epochs <= 3 or args.workers < 0:
        parser.error('Dimensions >=32, epochs >3, batch/patience >0, workers >=0 required')
    if not np.isfinite(args.lr) or args.lr <= 0 or not 0 <= args.dropout < 1 or not np.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error('Invalid lr, dropout or weight-decay')
    print(f'Checking device: {args.device}', flush=True)
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        parser.error('CUDA unavailable')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    print('Configuring CPU threads...', flush=True)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    print(f'Reading manifest: {args.data / "tiles.jsonl"}', flush=True)
    rows = [json.loads(line) for line in (args.data / 'tiles.jsonl').read_text().splitlines()]
    print(f'Loaded {len(rows)} tiles; validating manifest...', flush=True)
    classes = sorted({r['label'] for r in rows})
    seen = set()
    for r in rows:
        path = Path(r['image'])
        if path.is_absolute() or '..' in path.parts or path.parts[:2] != (r['split'], r['label']) or r['image'] in seen:
            raise ValueError('Invalid or duplicate manifest path')
        if r['split'] not in ('train', 'val', 'test'):
            raise ValueError('Invalid split')
        seen.add(r['image'])
    y = np.array([classes.index(r['label']) for r in rows])
    masks = {s: np.array([r['split'] == s for r in rows]) for s in ('train', 'val', 'test')}
    counts = {s: dict(zip(classes, np.bincount(y[m], minlength=len(classes)).tolist())) for s, m in masks.items()}
    for split, count in counts.items():
        if min(count.values()) == 0 and not (split == 'val' and args.allow_missing_val_classes):
            raise ValueError(f'{split} must contain every class (partial val requires --allow-missing-val-classes)')
        if not sum(count.values()):
            raise ValueError(f'{split} is empty')
    args.validation_classes = [c for c in classes if counts['val'][c] > 0]
    print(f'Validation macro-F1 over {len(args.validation_classes)} supported classes: {args.validation_classes}', flush=True)
    args.output.mkdir(parents=True)
    args.background, args.exclude_glare, args.texture_only = 'black', False, False
    blocks, names = [], []
    if args.features == 'fusion':
        loader = DataLoader(Tiles(rows, args, hand=True), batch_size=args.batch, num_workers=args.workers)
        hand = np.concatenate([b.numpy() for b, _, _ in tqdm(loader, desc='Color + texture')])
        blocks.extend([hand[:, :51], hand[:, 51:]])
        names.extend(['color_lab', 'texture'])
    if args.init == 'scratch' or args.train_backbone:
        train_full_backbone(args, rows, classes, counts, y, masks, blocks)
        return
    backbone = freeze(build_model('resnet18', len(classes), pretrained=True), 'resnet18').to(args.device)
    cnn_dataset = FixedNoiseTiles(rows, args) if args.always_noise_background else Tiles(rows, args)
    loader = DataLoader(cnn_dataset, batch_size=args.batch, num_workers=args.workers)
    cnn = []
    with torch.inference_mode():
        for batch in tqdm(loader, desc='Frozen ImageNet ResNet18'):
            cnn.append(backbone(batch.to(args.device)).cpu().numpy())
    torch.save(backbone.cpu().state_dict(), args.output / 'backbone.pt')
    blocks.append(np.concatenate(cnn))
    names.append('imagenet')
    raw = np.concatenate(blocks, axis=1)
    mean = raw[masks['train']].mean(0)
    scale = np.maximum(raw[masks['train']].std(0), 1e-5)
    z = ((raw - mean) / scale).astype(np.float32)
    if not np.isfinite(z).all():
        raise ValueError('Non-finite features')
    np.savez_compressed(args.output / 'features.npz', raw=raw, mean=mean, scale=scale,
                        blocks=np.array(names), dimensions=np.array([b.shape[1] for b in blocks]))
    loaders = {}
    for s, mask in masks.items():
        ds = TensorDataset(torch.from_numpy(z[mask]), torch.from_numpy(y[mask]))
        ds.samples = [(str(args.data / rows[i]['image']), int(y[i])) for i in np.flatnonzero(mask)]
        if s == 'train' and (args.illumination_augmentation or args.background_noise_prob > 0):
            ds = AugmentedTiles(ds.samples, args)
        sampler = None
        if s == 'train' and args.hole_balanced:
            train_rows = [rows[i] for i in np.flatnonzero(mask)]
            weights = hole_sampling_weights(train_rows)
            sampler = torch.utils.data.WeightedRandomSampler(weights, len(ds), replacement=True,
                generator=torch.Generator().manual_seed(args.seed))
            with (args.output / 'sampling_weights.csv').open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['image', 'label', 'object_id', 'hole', 'weight'])
                writer.writerows([r['image'], r['label'], r['object_id'], r['hole'], float(w)]
                                 for r, w in zip(train_rows, weights))
        loaders[s] = DataLoader(ds, batch_size=args.batch, shuffle=s == 'train' and sampler is None,
                               sampler=sampler,
                               num_workers=args.workers if isinstance(ds, AugmentedTiles) else 0,
                               worker_init_fn=experiment.seed_worker,
                               generator=torch.Generator().manual_seed(args.seed))
    with (args.output / 'inventory.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['image', 'split', 'label', 'sha256'])
        for r in rows:
            writer.writerow([r['image'], r['split'], r['label'], digest(args.data / r['image'])])
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(classes=classes, counts=counts, feature_dimension=z.shape[1],
                  model='frozen_resnet18_linear_fusion_ce', backbone='ImageNet ResNet18, eval, frozen',
                  augmentation=('train: fresh flip, ColorJitter, autocontrast; no blur' if args.illumination_augmentation
                                else 'no flip/color augmentation'),
                  background_augmentation=(f'all splits RGB uniform 0..255; fresh train noise; val/test stable by decoded-image SHA256 xor seed={args.seed}'
                      if args.always_noise_background else f'train-only RGB uniform 0..255; probability={args.background_noise_prob}'),
                  background_mask='exact-zero native pixels before color augmentation; fully masked interiors; borders/padding preserved',
                  handcrafted_preprocessing='black-background image before noise insertion; noise never included in handcrafted statistics',
                  standardization=('train-only statistics from fixed-noise CNN descriptors and clean handcrafted descriptors; no color augmentation'
                      if args.always_noise_background else 'per-feature mean/std fitted on unaugmented train only'),
                  loss='sqrt_inverse_frequency_cross_entropy' if args.class_balanced else 'cross_entropy',
                  manifest_sha256=digest(args.data / 'tiles.jsonl'), torch=str(torch.__version__))
    (args.output / 'config.json').write_text(json.dumps(config, indent=2))
    shutil.copy2(args.data / 'tiles.jsonl', args.output / 'tiles.jsonl')
    for path in [Path(__file__), *[REPO / name for name in ('experiment.py', 'frozen_features.py', 'models.py', 'plot_history.py')]]:
        shutil.copy2(path, args.output / path.name)
    # Reuse the existing CE training, validation selection and confusion-matrix export.
    # Validation/test use cached descriptors under the selected background policy.
    args.model, args.init, args.backbone_checkpoint = 'resnet18', 'imagenet', None
    args.freeze_backbone, args.unfreeze_last_block = False, False
    args.warmup_epochs, args.no_amp = 3, True
    torch.manual_seed(args.seed)  # Identical initial head for both augmentation modes.
    model = FeatureClassifier(backbone, mean, scale, args, len(classes))
    experiment.build_model = lambda name, n, pretrained, dropout: model
    experiment.train(args, loaders, classes, counts)


if __name__ == '__main__':
    main()

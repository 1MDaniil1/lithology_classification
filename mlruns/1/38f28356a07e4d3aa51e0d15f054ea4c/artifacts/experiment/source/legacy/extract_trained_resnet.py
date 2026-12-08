"""Extract fully fine-tuned fusion backbone features, resolving relocated tile symlinks."""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from cnn_backbones import DIMENSIONS, feature_backbone


def relocated(path):
    for _ in range(20):
        if path.is_symlink():
            target = Path(os.readlink(path))
            path = target if target.is_absolute() else path.parent / target
        elif str(path).startswith('/home/nilyamb/lithology-training/'):
            path = Path(str(path).replace('/home/nilyamb/lithology-training/', '/run/media/nilyamb/SATA/lithology-training/', 1))
        else:
            return path
    raise ValueError(f'Symlink cycle: {path}')


class Tiles(Dataset):
    def __init__(self, rows, config, transform):
        self.rows, self.config, self.transform = rows, config, transform
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, i):
        row = self.rows[i]
        path = relocated(Path(self.config['data']) / row['image'])
        if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError(f'Image hash mismatch: {path}')
        with Image.open(path) as im:
            return self.transform(im.convert('RGB'))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--batch', type=int, default=32)
    args = ap.parse_args()
    args.run = args.run.resolve()
    if args.output.exists():
        ap.error('Output exists; choose a new directory')
    torch.set_num_threads(4)
    sys.path.insert(0, str(args.run))
    from experiment import transform
    ck = torch.load(args.run / 'best.pt', map_location='cpu', weights_only=True)
    c = json.loads((args.run / 'config.json').read_text())
    assert c.get('train_backbone') or c['init'] == 'scratch'
    assert not c.get('always_noise_background')
    manifest = (args.run / 'tiles.jsonl').read_bytes()
    assert hashlib.sha256(manifest).hexdigest() == c['manifest_sha256']
    rows = [json.loads(s) for s in manifest.splitlines()]
    arch = c.get('backbone', 'resnet18')
    model = feature_backbone(arch)
    model.load_state_dict({k.removeprefix('backbone.'): v for k, v in ck['state_dict'].items() if k.startswith('backbone.')}, strict=True)
    model.to(args.device).eval()
    ds = Tiles(rows, c, transform(SimpleNamespace(**c), training=False))
    loader = DataLoader(ds, batch_size=args.batch, num_workers=0)
    chunks = []
    with torch.inference_mode():
        for i, x in enumerate(loader):
            chunks.append(model(x.to(args.device)).cpu().numpy())
            if i % 10 == 0:
                print(f'Features: {min((i+1)*args.batch,len(rows))}/{len(rows)}', flush=True)
    cnn = np.concatenate(chunks)
    hand = np.load(args.run / 'handcrafted.npz')['raw']
    assert len(hand) == len(rows)
    raw = np.concatenate([hand, cnn], axis=1)
    tr = np.array([r['split']=='train' for r in rows])
    args.output.mkdir(parents=True, exist_ok=False)
    assert cnn.shape[1] == DIMENSIONS[arch]
    np.savez_compressed(args.output/'features.npz', raw=raw, mean=raw[tr].mean(0), scale=np.maximum(raw[tr].std(0),1e-5), blocks=['handcrafted','trained_cnn'], dimensions=[hand.shape[1],cnn.shape[1]])
    for name in ['config.json','tiles.jsonl']:
        shutil.copyfile(args.run/name,args.output/name)
    provenance = {'source_run': str(args.run), 'backbone': arch, 'cnn_dimension': cnn.shape[1], 'checkpoint_sha256': hashlib.sha256((args.run/'best.pt').read_bytes()).hexdigest(), 'epoch': ck['epoch'], 'all_image_hashes_verified': True}
    (args.output/'provenance.json').write_text(json.dumps(provenance,indent=2))
    print(provenance,flush=True)


if __name__ == '__main__':
    main()

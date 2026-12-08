"""Central-tile classification with mean pooling or a depth-aware Transformer."""
import argparse
import collections
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

REPO = Path(__file__).parent / 'core'
sys.path.insert(0, str(REPO))
import experiment
from models import build_model, transfer_backbone


def contexts(rows, size=5, max_distance=.6, gap=1e-6):
    """No labels used. Continuous coverage, same split/object/physical hole."""
    groups = collections.defaultdict(list)
    centers, lengths = [], []
    for i, r in enumerate(rows):
        start, end = float(r['depth_from_m']), float(r['depth_to_m'])
        if not np.isfinite([start, end]).all() or end <= start:
            raise ValueError(f'Invalid depth: {r["image"]}')
        centers.append((start+end)/2)
        lengths.append(end-start)
        groups[(r['split'], r['object_id'], r['hole'])].append(i)
    result = np.full((len(rows), size), -1, dtype=np.int64)
    mid = size//2
    for ids in groups.values():
        ordered = sorted(ids, key=lambda i: (rows[i]['depth_from_m'], rows[i]['image']))
        chains, chain, right = [], [], -float('inf')
        for i in ordered:
            if rows[i]['depth_from_m'] > right + gap and chain:
                chains.append(chain); chain = []
            chain.append(i)
            right = max(right, rows[i]['depth_to_m']) if len(chain)>1 else rows[i]['depth_to_m']
        if chain: chains.append(chain)
        for chain in chains:
            for i in chain:
                result[i, mid] = i
                for direction in (-1, 1):
                    candidates = sorted((j for j in chain if direction*(centers[j]-centers[i])>0),
                                        key=lambda j: abs(centers[j]-centers[i]))
                    last, slot = i, 1
                    for j in candidates:
                        if abs(centers[j]-centers[i]) > max_distance: break
                        # Avoid spending context slots on near-duplicate overlapping views.
                        if abs(centers[j]-centers[last]) + 1e-9 < .75*max(lengths[j], lengths[last]): continue
                        if slot > mid: break
                        result[i, mid+direction*slot] = j
                        last, slot = j, slot+1
    return result, np.asarray(centers)


class ContextDataset(Dataset):
    def __init__(self, rows, indices, neighbors, centers, classes, args, training):
        self.rows, self.indices, self.neighbors, self.centers = rows, indices, neighbors, centers
        self.args, self.classes = args, classes
        self.samples = [(str(args.data/rows[i]['image']), classes.index(rows[i]['label'])) for i in indices]
        self.transform = experiment.transform(args, training)

    def __len__(self): return len(self.indices)

    def __getitem__(self, index):
        i = self.indices[index]
        out = torch.zeros((self.args.context_size, 3*self.args.width*self.args.height+2))
        for slot, j in enumerate(self.neighbors[i]):
            if j < 0: continue
            with Image.open(self.args.data/self.rows[j]['image']) as image:
                out[slot, :-2] = self.transform(image.convert('RGB')).flatten()
            out[slot, -2] = float(self.centers[j]-self.centers[i])  # metres
            out[slot, -1] = 1
        return out, self.samples[index][1]


class ContextModel(nn.Module):
    def __init__(self, args, classes):
        super().__init__()
        self.width, self.height = args.width, args.height
        self.method, self.mid = args.method, args.context_size//2
        self.backbone = build_model('resnet18', classes, pretrained=args.init=='imagenet')
        self.transfer = transfer_backbone(self.backbone, 'resnet18', args.checkpoint) if args.checkpoint else None
        self.backbone.fc = nn.Identity()
        # Same feature projection and final head size in both context modes.
        self.project = nn.Linear(512, 256)
        if self.method == 'transformer':
            self.position = nn.Sequential(nn.Linear(1,256), nn.Tanh(), nn.Linear(256,256))
            layer = nn.TransformerEncoderLayer(256, 4, 512, args.dropout,
                                               batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(512), nn.Dropout(args.dropout), nn.Linear(512, classes))

    def forward(self, x):
        b,k,_ = x.shape
        valid = x[:,:,-1] > .5
        # Missing neighbors never enter CNN or its BatchNorm statistics.
        pixels = x[:,:,:-2].reshape(b*k,3,self.height,self.width)
        features = self.project(self.backbone(pixels[valid.flatten()]))
        z = features.new_zeros((b*k,256))
        z[valid.flatten()] = features
        z = z.reshape(b,k,256)
        central = z[:,self.mid]
        if self.method == 'transformer':
            z = z + self.position(x[:,:,-2:-1].to(z.dtype))
            context = self.encoder(z, src_key_padding_mask=~valid)[:,self.mid]
        else:
            context = z.sum(1)/valid.sum(1,keepdim=True)
        return self.head(torch.cat([central,context],1))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--method',choices=['mean','transformer'],required=True)
    p.add_argument('--context-size',type=int,choices=[1,3,5],default=5)
    p.add_argument('--max-distance',type=float,default=.6,help='Max neighbor centre distance in metres')
    g=p.add_mutually_exclusive_group();g.add_argument('--init',choices=['scratch','imagenet'],default='scratch')
    g.add_argument('--checkpoint',type=Path,help='ResNet18 checkpoint from experiment.py; discard its head')
    p.add_argument('--width',type=int,default=498);p.add_argument('--height',type=int,default=222)
    p.add_argument('--batch',type=int,default=4);p.add_argument('--workers',type=int,default=2)
    p.add_argument('--device',default='cuda:0');p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--patience',type=int,default=15);p.add_argument('--lr',type=float,default=None)
    p.add_argument('--weight-decay',type=float,default=.0005);p.add_argument('--dropout',type=float,default=.15)
    p.add_argument('--class-balanced',action='store_true');p.add_argument('--hole-balanced',action='store_true')
    p.add_argument('--illumination-augmentation',action='store_true');p.add_argument('--no-amp',action='store_true')
    p.add_argument('--seed',type=int,default=42);p.add_argument('--audit-only',action='store_true')
    a=p.parse_args();a.data=a.data.resolve();a.output=a.output.absolute()
    if a.output.exists() or a.output.is_relative_to(a.data):p.error('Use new output outside data')
    if a.checkpoint:
        a.checkpoint=a.checkpoint.resolve()
        if not a.checkpoint.is_file():p.error('Checkpoint missing')
        a.init='checkpoint'
    a.lr=a.lr if a.lr is not None else (1e-3 if a.init=='scratch' else 1e-4)
    if min(a.width,a.height)<32 or a.batch<1 or a.workers<0 or a.epochs<=3 or a.patience<1:p.error('Invalid dimensions/training parameters')
    if not np.isfinite([a.lr,a.max_distance,a.weight_decay,a.dropout]).all() or min(a.lr,a.max_distance)<=0 or a.weight_decay<0 or not 0<=a.dropout<1:p.error('Invalid numeric parameters')
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);torch.set_num_threads(4)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    rows=[json.loads(l) for l in (a.data/'tiles.jsonl').read_text().splitlines()]
    classes=sorted({r['label'] for r in rows});counts={s:dict.fromkeys(classes,0) for s in ('train','val','test')}
    seen=set()
    for r in rows:
        path=Path(r['image'])
        if path.is_absolute() or '..' in path.parts or path.parts[:2]!=(r['split'],r['label']) or r['image'] in seen:raise ValueError('Invalid manifest path')
        seen.add(r['image']);counts[r['split']][r['label']]+=1
    if min(counts['train'].values())==0 or any(sum(v.values())==0 for v in counts.values()):raise ValueError('Missing train class or empty split')
    neighbors,centers=contexts(rows,a.context_size,a.max_distance)
    audit={s:dict(sorted(collections.Counter(int((neighbors[i]>=0).sum()) for i,r in enumerate(rows) if r['split']==s).items())) for s in counts}
    print('Available tiles per context (including centre):',json.dumps(audit),flush=True)
    # Validate isolation independently of selection routine.
    for i, ids in enumerate(neighbors):
        for j in ids[ids>=0]:
            assert all(rows[i][key]==rows[j][key] for key in ('split','object_id','hole'))
        assert ids[a.context_size//2]==i and len(set(ids[ids>=0]))==len(ids[ids>=0])
    a.output.mkdir(parents=True)
    np.savez_compressed(a.output/'contexts.npz',neighbors=neighbors,centers_m=centers)
    (a.output/'context_audit.json').write_text(json.dumps(audit,indent=2))
    shutil.copy2(a.data/'tiles.jsonl',a.output/'tiles.jsonl')
    if a.audit_only:return
    if a.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    a.normalization_mean,a.normalization_std=experiment.fit_train_normalization(
        [(str(a.data/r['image']),0) for r in rows if r['split']=='train'],a.width,a.height) if a.init!='imagenet' else ([.485,.456,.406],[.229,.224,.225])
    loaders={}
    for split in counts:
        ids=[i for i,r in enumerate(rows) if r['split']==split]
        ds=ContextDataset(rows,ids,neighbors,centers,classes,a,split=='train');sampler=None
        if split=='train' and a.hole_balanced:
            freq=collections.Counter((rows[i]['label'],rows[i]['object_id'],rows[i]['hole']) for i in ids)
            holes=collections.Counter(key[0] for key in freq)
            weights=[counts['train'][rows[i]['label']]/(holes[rows[i]['label']]*freq[(rows[i]['label'],rows[i]['object_id'],rows[i]['hole'])]) for i in ids]
            sampler=WeightedRandomSampler(weights,len(ids),generator=torch.Generator().manual_seed(a.seed))
        loaders[split]=DataLoader(ds,batch_size=a.batch,shuffle=split=='train' and sampler is None,sampler=sampler,
            num_workers=a.workers,worker_init_fn=experiment.seed_worker,generator=torch.Generator().manual_seed(a.seed))
    a.model='resnet18';a.backbone_checkpoint=None;a.freeze_backbone=False;a.unfreeze_last_block=False;a.warmup_epochs=3
    model=ContextModel(a,len(classes))
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    config.update(classes=classes,counts=counts,transfer=model.transfer,context_audit=audit,
        validation_classes=[c for c in classes if counts['val'][c]],
        manifest_sha256=hashlib.sha256((a.data/'tiles.jsonl').read_bytes()).hexdigest(),
        context_policy='same split/object/hole; continuous coverage; min centre separation .75*max tile length; no labels used',
        augmentation='independent per tile horizontal flip/ColorJitter; optional autocontrast; no GaussianBlur',
        features='CNN only; all backbone layers trainable')
    (a.output/'config.json').write_text(json.dumps(config,indent=2))
    for path in [Path(__file__),REPO/'experiment.py',REPO/'models.py',REPO/'plot_history.py']:shutil.copy2(path,a.output/path.name)
    original=experiment.build_model;experiment.build_model=lambda *args,**kwargs:model
    try:experiment.train(a,loaders,classes,counts)
    finally:experiment.build_model=original


if __name__=='__main__':main()

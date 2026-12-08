"""Frozen ImageNet/DCID descriptors and color-texture ridge baselines."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import binary_erosion, binary_dilation, gaussian_filter
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torchvision
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from torchvision import transforms
from tqdm import tqdm

from models import build_model, transfer_backbone
from experiment import Letterbox, metrics


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def glare_mask(rgb):
    """Conservative heuristic: nearly clipped, weakly colored pixels, plus 1px rim.

    This detects candidate highlights, not their physical cause (white minerals
    and paint can also qualify). Thresholds fixed before validation/test.
    """
    maximum = rgb.max(2)
    saturation = (maximum-rgb.min(2))/np.maximum(maximum,1e-8)
    return binary_dilation((maximum >= .95) & (saturation <= .15), iterations=1)


def handcrafted(image, width, height, masked, exclude_glare=False, diagnostics=False, texture_only=False):
    """107 descriptors, aspect preserved; sRGB -> D65 Lab, uniform LBP + contrast."""
    rgb = np.asarray(Letterbox(width, height)(image), dtype=np.float64) / 255
    content = ImageOps.contain(image, (width, height), method=Image.Resampling.BILINEAR)
    valid = np.zeros((height, width), dtype=bool)
    left, top = (width-content.width)//2, (height-content.height)//2
    valid[top:top+content.height, left:left+content.width] = True
    if masked:
        valid &= rgb.max(2) > 12/255
    eroded = binary_erosion(valid, iterations=2)
    if eroded.sum() >= 30:
        valid = eroded
    if valid.sum() < 30:
        raise ValueError('Less than 30 valid pixels for color/texture')
    removed_fraction, fallback = 0.0, False
    if exclude_glare:
        candidate = glare_mask(rgb) & valid
        removed_fraction = float(candidate.sum()/valid.sum())
        filtered = valid & ~candidate
        # Keep identical samples/splits. Report any fallback rather than dropping
        # difficult images or inventing texture values when no support remains.
        enough = filtered.sum() >= max(30, .1*valid.sum())
        for radius in [1,2,4,8]:
            centers = filtered[radius:-radius,radius:-radius].copy()
            for dy,dx in [(-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1)]:
                centers &= filtered[radius+dy*radius:height-radius+dy*radius,
                                    radius+dx*radius:width-radius+dx*radius]
            enough = enough and bool(centers.any())
        if enough:
            valid = filtered
        else:
            fallback = True
    linear = np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)
    xyz = linear @ np.array([[.4124564,.3575761,.1804375],
                             [.2126729,.7151522,.0721750],
                             [.0193339,.1191920,.9503041]]).T
    xyz /= [.95047, 1., 1.08883]
    f = np.where(xyz > (6/29)**3, np.cbrt(xyz), xyz/(3*(6/29)**2)+4/29)
    lab = np.stack([(116*f[:,:,1]-16)/100,
                    (500*(f[:,:,0]-f[:,:,1])+128)/255,
                    (200*(f[:,:,1]-f[:,:,2])+128)/255], axis=2)
    color = []
    for ch in range(3):
        v = np.clip(lab[:,:,ch][valid], 0, 1)
        color.extend(np.quantile(v, [.1,.25,.5,.75,.9]))
        color.extend(np.histogram(v, bins=12, range=(0,1))[0]/len(v))
    gray = rgb @ np.array([.299,.587,.114])
    texture = []
    for radius in [1,2,4,8]:
        center = gray[radius:-radius,radius:-radius]
        mm = valid[radius:-radius,radius:-radius].copy()
        bits = []
        for dy,dx in [(-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1)]:
            ys = slice(radius+dy*radius, height-radius+dy*radius)
            xs = slice(radius+dx*radius, width-radius+dx*radius)
            bits.append(gray[ys,xs] >= center)
            mm &= valid[ys,xs]
        bits = np.stack(bits)
        transitions = (bits != np.roll(bits,1,axis=0)).sum(0)
        lbp = np.where(transitions <= 2, bits.sum(0), 9)
        if not mm.any():
            raise ValueError('Mask too narrow for radius-8 texture; inspect input')
        texture.extend(np.bincount(lbp[mm], minlength=10)/mm.sum())
        # Mask-normalized blur prevents black background from creating texture.
        smooth = gaussian_filter(gray*valid, radius)/np.maximum(gaussian_filter(valid.astype(float),radius),1e-8)
        texture.extend(np.quantile(np.abs(gray-smooth)[valid],[.25,.5,.75,.9]))
    result = np.array(texture if texture_only else color+texture, dtype=np.float32)
    return (result, removed_fraction, fallback) if diagnostics else result


class Tiles(Dataset):
    def __init__(self, rows, args, hand=False):
        self.rows, self.args, self.hand = rows, args, hand
        self.transform = transforms.Compose([Letterbox(args.width,args.height), transforms.ToTensor(),
            transforms.Normalize((.485,.456,.406),(.229,.224,.225))])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        with Image.open(self.args.data/self.rows[i]['image']) as im:
            im = im.convert('RGB')
            if self.hand:
                return handcrafted(im,self.args.width,self.args.height,self.args.background=='black',
                                   self.args.exclude_glare, diagnostics=True,
                                   texture_only=self.args.texture_only)
            return self.transform(im)


def freeze(model, architecture):
    if architecture == 'resnet18':
        model.fc = nn.Identity()
    else:
        model.classifier = nn.Identity()
    model.requires_grad_(False)
    model.eval()  # BatchNorm statistics and dropout are frozen too.
    return model


def fit_ridge(blocks, y, train, val, classes, alphas, block_weights=None):
    # Each feature block has unit expected squared norm after train-only scaling.
    means = [b[train].mean(0) for b in blocks]
    if block_weights is None:
        block_weights = [1.0] * len(blocks)
    scales = [np.maximum(b[train].std(0),1e-5)*np.sqrt(b.shape[1])/weight
              for b, weight in zip(blocks, block_weights)]
    z = np.concatenate([(b-m)/s for b,m,s in zip(blocks,means,scales)],axis=1).astype(np.float64)
    counts = np.bincount(y[train], minlength=len(classes))
    weights = 1/counts[y[train]]
    weights /= weights.sum()
    x = z[train]
    target = np.eye(len(classes))[y[train]]
    xm, ym = weights@x, weights@target
    xc, yc = x-xm, target-ym
    gram = xc.T@(xc*weights[:,None])
    rhs = xc.T@(yc*weights[:,None])
    eigenvalues, vectors = np.linalg.eigh(gram)
    projected = vectors.T@rhs
    candidates, best = [], None
    for alpha in alphas:
        coef = vectors@(projected/(np.maximum(eigenvalues,0)+alpha)[:,None])
        intercept = ym-xm@coef
        result, _ = metrics(y[val], (z[val]@coef+intercept).argmax(1), classes)
        score = result['macro_f1']
        candidates.append({'alpha':alpha,'val_macro_f1':score})
        if best is None or score > best[0]:
            best = score, alpha, coef, intercept
    _, alpha, coef, intercept = best
    return z@coef+intercept, dict(mean=np.concatenate(means), scale=np.concatenate(scales),
        coef=coef, intercept=intercept, classes=np.array(classes), alpha=alpha), candidates


def plot_embeddings(features, rows, labels, classes, output, source):
    split_labels = np.array([row['split'] for row in rows])
    train_mask = split_labels == 'train'
    pca = PCA(n_components=2)
    pca.fit(features[train_mask])
    coordinates = pca.transform(features)
    split_markers = {'train': '.', 'val': 'x', 'test': '^'}
    palette = plt.get_cmap('tab20', len(classes))
    fig, ax = plt.subplots(figsize=(16, 11))
    for class_index, class_name in enumerate(classes):
        class_mask = labels == class_index
        for split, marker in split_markers.items():
            mask = class_mask & (split_labels == split)
            ax.scatter(coordinates[mask, 0], coordinates[mask, 1], s=12, alpha=.55,
                       color=palette(class_index), marker=marker)
    class_handles = [
        plt.Line2D([], [], linestyle='', marker='o', color=palette(i), label=name)
        for i, name in enumerate(classes)
    ]
    split_handles = [
        plt.Line2D([], [], linestyle='', marker=marker, color='black', label=split)
        for split, marker in split_markers.items()
    ]
    ax.legend(handles=class_handles + split_handles, bbox_to_anchor=(1.02, 1),
              loc='upper left', title='Lithology / split', ncol=1)
    ax.set(title=f'{source} ResNet features — PCA (fit on train)',
           xlabel=f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)',
           ylabel=f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(output/f'{source}_pca_by_class.png', dpi=180, bbox_inches='tight')
    plt.close(fig)
    with (output/f'{source}_pca_coordinates.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['image', 'split', 'label', 'pc1', 'pc2'])
        writer.writerows(
            [row['image'], row['split'], classes[labels[i]], *coordinates[i]]
            for i, row in enumerate(rows)
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--model',choices=['resnet18','densenet121'],default='resnet18')
    parser.add_argument('--dcid-checkpoint',type=Path)
    parser.add_argument('--handcrafted-only',action='store_true',help='Only handcrafted features + ridge; no CNN/GPU needed')
    parser.add_argument('--texture-only',action='store_true',help='Use texture descriptors without color')
    parser.add_argument('--color-weight',type=float,default=1.0,help='Relative weight for the color feature block')
    parser.add_argument('--texture-weight',type=float,default=1.0,help='Relative weight for the texture feature block')
    parser.add_argument('--exclude-glare',action='store_true',help='Exclude bright low-saturation pixels from handcrafted features')
    parser.add_argument('--background',choices=['none','black'],required=True)
    parser.add_argument('--width',type=int,default=256)
    parser.add_argument('--height',type=int,default=256)
    parser.add_argument('--batch',type=int,default=16)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--device',default='cuda:0')
    args = parser.parse_args()
    args.data = args.data.resolve()
    if not args.handcrafted_only and args.dcid_checkpoint is None:
        parser.error('--dcid-checkpoint required unless --handcrafted-only')
    if args.dcid_checkpoint is not None:
        args.dcid_checkpoint = args.dcid_checkpoint.resolve()
    if min(args.width,args.height)<32 or args.batch<1 or args.workers<0:
        parser.error('Dimensions >=32, batch >=1, workers >=0 required')
    if args.color_weight <= 0 or args.texture_weight <= 0:
        parser.error('Feature block weights must be positive')
    if args.output.exists():
        raise FileExistsError('Use a new output directory; existing results are never overwritten')
    manifest = args.data/'tiles.jsonl'
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    classes = sorted({r['label'] for r in rows})
    seen = set()
    for r in rows:
        r['image'] = r.get('image',r.get('file'))
        path = Path(r['image'])
        if path.is_absolute() or '..' in path.parts or r['split'] not in ['train','val','test']:
            raise ValueError('Invalid manifest path/split')
        if path.parts[:2] != (r['split'],r['label']) or r['image'] in seen:
            raise ValueError('Manifest paths must be unique split/class/image paths')
        seen.add(r['image'])
    masks = {s:np.array([r['split']==s for r in rows]) for s in ['train','val','test']}
    y = np.array([classes.index(r['label']) for r in rows])
    for s,mask in masks.items():
        if set(y[mask]) != set(range(len(classes))):
            raise ValueError(f'Every class must be present in {s}')
    torch.manual_seed(42)
    torch.set_num_threads(4)
    if not args.handcrafted_only and args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; use --device cpu')
    # Validate architecture and checkpoint before extracting any features.
    transfer = None
    if not args.handcrafted_only:
        dcid = build_model(args.model,len(classes),pretrained=False)
        transfer = transfer_backbone(dcid,args.model,args.dcid_checkpoint)
        transfer['head'] = 'removed; backbone frozen including BatchNorm'
    args.output.mkdir(parents=True)
    config = {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    config.update(classes=classes,manifest_sha256=digest(manifest),transfer=transfer,
                  torch=torch.__version__,torchvision=torchvision.__version__,
                  alphas=[1e-5,1e-4,.001,.01,.1,1.0],
                  selection='val tile macro-F1; class-balanced ridge; block scaling sqrt(dimension)',
                  color_preprocessing='D65 Lab; aspect-preserving letterbox; no illumination correction',
                  glare_rule='max RGB >=0.95 and HSV saturation <=0.15; dilation 1px at analysis size',
                  glare_fallback='original mask if <30 or <10% valid pixels or no LBP support; recorded per tile',
                  cnn_preprocessing='ImageNet mean/std; eval; no augmentation')
    (args.output/'config.json').write_text(json.dumps(config,indent=2))
    for name in ['frozen_features.py','models.py','experiment.py','plot_history.py']:
        shutil.copy2(Path(__file__).parent/name,args.output/name)
    shutil.copy2(manifest,args.output/'tiles.jsonl')
    # Record actual input hashes; no reuse of potentially stale external caches.
    with (args.output/'inventory.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['image','split','label','sha256'])
        for r in tqdm(rows,desc='Fingerprint inputs'):
            writer.writerow([r['image'],r['split'],r['label'],digest(args.data/r['image'])])
    features = {}
    loader = DataLoader(Tiles(rows,args,hand=True),batch_size=args.batch,num_workers=args.workers)
    hand, fractions, fallbacks = [], [], []
    for batch, fraction, fallback in tqdm(loader,desc='Texture' if args.texture_only else 'Color + texture'):
        hand.append(batch.numpy())
        fractions.extend(fraction.tolist())
        fallbacks.extend(fallback.tolist())
    handcrafted_name = 'texture' if args.texture_only else 'color_texture'
    features[handcrafted_name] = np.concatenate(hand)
    np.save(args.output/f'{handcrafted_name}.npy',features[handcrafted_name])
    if args.exclude_glare:
        with (args.output/'glare_audit.csv').open('w',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(['image','split','candidate_fraction','fallback_unfiltered','excluded_fraction'])
            writer.writerows([r['image'],r['split'],v,b,0 if b else v]
                             for r,v,b in zip(rows,fractions,fallbacks))
        audit = {s:{'tiles':int(mask.sum()),
                    'with_candidates':int(np.count_nonzero(np.asarray(fractions)[mask])),
                    'fallbacks':int(np.asarray(fallbacks)[mask].sum()),
                    'mean_excluded_fraction':float(np.mean([0 if fallbacks[i] else fractions[i]
                                                           for i in np.flatnonzero(mask)]))}
                 for s,mask in masks.items()}
        (args.output/'glare_summary.json').write_text(json.dumps(audit,indent=2))
        preview = args.output/'glare_previews'
        preview.mkdir()
        # Deterministic training examples only: show candidate pixels in red.
        indices = [i for i in np.flatnonzero(masks['train']) if fractions[i]>0][:16]
        for i in indices:
            with Image.open(args.data/rows[i]['image']) as im:
                original = Letterbox(args.width,args.height)(im.convert('RGB'))
            rgb = np.asarray(original,dtype=float)/255
            overlay = rgb.copy()
            candidate = glare_mask(rgb)
            overlay[candidate] = .35*rgb[candidate]+.65*np.array([1.,0.,0.])
            pair=Image.new('RGB',(args.width*2,args.height))
            pair.paste(original,(0,0))
            pair.paste(Image.fromarray((overlay*255).astype('uint8')),(args.width,0))
            pair.save(preview/f'{i:06d}_fallback-{int(fallbacks[i])}.png')
        print('Glare audit:',json.dumps(audit),flush=True)
    for source in ([] if args.handcrafted_only else ['imagenet','dcid']):
        model = build_model(args.model,len(classes),pretrained=True) if source=='imagenet' else dcid
        model = freeze(model,args.model).to(args.device)
        loader = DataLoader(Tiles(rows,args),batch_size=args.batch,num_workers=args.workers,
                            pin_memory=args.device.startswith('cuda'))
        batches=[]
        with torch.inference_mode():
            for batch in tqdm(loader,desc=f'Frozen {source}'):
                batches.append(model(batch.to(args.device)).cpu().numpy())
        features[source] = np.concatenate(batches)
        np.save(args.output/f'{source}.npy',features[source])
        model.cpu()
        del model
    for source in ('imagenet', 'dcid'):
        if source in features:
            plot_embeddings(features[source], rows, y, classes, args.output, source)
    results = []
    variants = {'color_texture':['color_texture'], 'imagenet':['imagenet'], 'dcid':['dcid'],
                'color_texture_imagenet':['color_texture','imagenet'],
                'color_texture_dcid':['color_texture','dcid']}
    if args.texture_only:
        variants = {'texture':['texture'], 'imagenet':['imagenet'], 'dcid':['dcid'],
                    'texture_imagenet':['texture','imagenet'],
                    'texture_dcid':['texture','dcid']}
    if args.handcrafted_only:
        variants = {handcrafted_name:[handcrafted_name]}
    per_class_results = {}
    for name,blocks in variants.items():
        block_weights = None
        ridge_blocks = [features[b].astype(np.float64) for b in blocks]
        ridge_block_names = list(blocks)
        if name.startswith('color_texture') and not args.texture_only:
            handcrafted_features = features['color_texture']
            ridge_blocks = [
                handcrafted_features[:,:51],
                handcrafted_features[:,51:],
                *[features[b].astype(np.float64) for b in blocks[1:]],
            ]
            ridge_block_names = ['color', 'texture', *blocks[1:]]
            block_weights = [args.color_weight,args.texture_weight,*([1.0] * (len(blocks)-1))]
        scores, fitted, candidates = fit_ridge(ridge_blocks,y,masks['train'],masks['val'],
            classes,config['alphas'],block_weights)
        directory = args.output/name
        directory.mkdir()
        np.savez_compressed(directory/'classifier.npz',**fitted,blocks=np.array(ridge_block_names))
        (directory/'selection.json').write_text(json.dumps(candidates,indent=2))
        result={'variant':name,'alpha':float(fitted['alpha'])}
        for split in ['val','test']:
            mask=masks[split]
            evaluation,cm=metrics(y[mask],scores[mask].argmax(1),classes)
            result[split]={k:evaluation[k] for k in ['accuracy','macro_f1','balanced_accuracy']}
            per_class_results[name,split] = evaluation['per_class']
            (directory/f'{split}_metrics.json').write_text(json.dumps(evaluation,indent=2))
            with (directory/f'{split}_confusion.csv').open('w',newline='') as f:
                writer=csv.writer(f);writer.writerow(['true/predicted',*classes])
                writer.writerows([c,*values] for c,values in zip(classes,cm))
            with (directory/f'{split}_predictions.csv').open('w',newline='') as f:
                writer=csv.writer(f);writer.writerow(['file','true','predicted',*[f'score_{c}' for c in classes]])
                for i in np.flatnonzero(mask):
                    writer.writerow([str(args.data/rows[i]['image']),classes[y[i]],classes[scores[i].argmax()],*scores[i]])
        results.append(result)
        print(json.dumps(result),flush=True)
        (args.output/'results.json').write_text(json.dumps(results,indent=2))
    compared_variants = [
        name for name in (
            'imagenet',
            'dcid',
            'color_texture_imagenet',
            'color_texture_dcid',
        )
        if (name, 'test') in per_class_results
    ]
    if 'imagenet' in compared_variants and 'dcid' in compared_variants:
        metrics_to_plot = ['precision','recall','f1-score']
        fig, axes = plt.subplots(len(metrics_to_plot), 1, figsize=(18, 12), sharex=True)
        x = np.arange(len(classes))
        width = 0.8 / len(compared_variants)
        for ax, metric in zip(axes, metrics_to_plot):
            for index, name in enumerate(compared_variants):
                values = [per_class_results[name,'test'][c][metric] for c in classes]
                offset = (index - (len(compared_variants) - 1) / 2) * width
                label = {
                    'imagenet': 'ImageNet ResNet18',
                    'dcid': 'DCID ResNet18',
                    'color_texture_imagenet': 'ImageNet + color/texture',
                    'color_texture_dcid': 'DCID + color/texture',
                }[name]
                ax.bar(x + offset, values, width, label=label)
            ax.set_ylabel(metric)
            ax.set_ylim(0, 1)
            ax.grid(axis='y', alpha=.25)
            ax.legend()
        axes[-1].set_xticks(x, classes, rotation=45, ha='right')
        fig.suptitle('Per-class test metrics: ImageNet vs DCID')
        fig.tight_layout()
        fig.savefig(args.output/'per_class_imagenet_vs_dcid_test.png', dpi=160)
        plt.close(fig)
    print(f'Completed: {args.output}; ridge scores are NOT probabilities',flush=True)


if __name__ == '__main__':
    main()

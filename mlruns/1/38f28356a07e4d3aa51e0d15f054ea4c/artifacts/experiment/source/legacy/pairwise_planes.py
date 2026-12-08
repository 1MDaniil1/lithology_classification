"""Train-only pair-specific PCA planes + RBF SVMs, with multiclass voting."""
import argparse
import csv
import itertools
import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def vote(pairs, x, nclasses):
    votes = np.zeros((len(x), nclasses), dtype=int)
    confidence = np.zeros_like(votes, dtype=float)
    for a, b, scale, pca, svm in pairs:
        margin = svm.decision_function(pca.transform(scale.transform(x)))
        win = np.where(margin > 0, b, a)
        votes[np.arange(len(x)), win] += 1
        confidence[:, a] -= margin
        confidence[:, b] += margin
    # Bounded adjustment breaks ties but cannot overturn a one-vote advantage.
    ranking = votes + confidence / (3 * (np.abs(confidence) + 1))
    return ranking, votes


def metrics(y, ranking):
    pred = ranking.argmax(1)
    return dict(n=len(y), accuracy=float(accuracy_score(y, pred)),
                macro_f1_supported=float(f1_score(y, pred, labels=np.unique(y), average='macro', zero_division=0)),
                top3=float((np.argsort(-ranking, axis=1, kind='stable')[:, :3] == y[:, None]).any(1).mean()))


def predict_image(args):
    import hashlib
    import sys
    from types import SimpleNamespace
    import torch
    from PIL import Image
    from cnn_backbones import feature_backbone
    with args.model.open('rb') as f:
        model = pickle.load(f)
    source = model['provenance']
    run = Path(source['source_run'])
    if not run.is_absolute():
        run = Path('/run/media/nilyamb/SATA/lithology-cnn-experiments') / run
    checkpoint = run / 'best.pt'
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == source['checkpoint_sha256']
    sys.path.insert(0, str(run))
    from experiment import transform
    config = json.loads((run / 'config.json').read_text())
    torch.set_num_threads(4)
    backbone = feature_backbone(config.get('backbone', 'resnet18'))
    ck = torch.load(checkpoint, map_location='cpu', weights_only=True)
    backbone.load_state_dict({k.removeprefix('backbone.'): v for k,v in ck['state_dict'].items() if k.startswith('backbone.')})
    backbone.eval()
    with Image.open(args.image) as image:
        tensor = transform(SimpleNamespace(**config), training=False)(image.convert('RGB'))
    with torch.inference_mode():
        x = backbone(tensor[None]).numpy()
    ranking, votes = vote(model['pairs'], x, len(model['classes']))
    order = np.argsort(-ranking[0], kind='stable')
    print(json.dumps({'prediction':model['classes'][order[0]], 'ranking':[
        {'class':model['classes'][i], 'votes':int(votes[0,i]), 'tie_break_score':float(ranking[0,i])} for i in order]}, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--features', type=Path)
    ap.add_argument('--output', type=Path)
    ap.add_argument('--model', type=Path)
    ap.add_argument('--image', type=Path, help='Masked RGB tile, using the same preparation as training')
    args = ap.parse_args()
    if args.image:
        if not args.model:
            ap.error('--image requires --model')
        predict_image(args)
        return
    if not args.features or not args.output:
        ap.error('Training requires --features and --output')
    args.output.mkdir(parents=True, exist_ok=False)
    rows = [json.loads(s) for s in (args.features/'tiles.jsonl').read_text().splitlines()]
    with np.load(args.features/'features.npz') as cache:
        dimension = int(cache['dimensions'][-1])
        assert 0 < dimension <= cache['raw'].shape[1]
        x = cache['raw'][:, -dimension:]
    assert len(x) == len(rows) and np.isfinite(x).all()
    classes = sorted({r['label'] for r in rows})
    y = np.array([classes.index(r['label']) for r in rows])
    split = np.array([r['split'] for r in rows])
    train, val = split == 'train', split == 'val'
    assert set(y[train]) == set(range(len(classes))) and val.any()
    candidates = {c:[] for c in [.1, 1., 10.]}
    planes = []
    for number, (a,b) in enumerate(itertools.combinations(range(len(classes)),2),1):
        m = train & np.isin(y,[a,b])
        scaler = StandardScaler().fit(x[m])
        z = scaler.transform(x[m])
        pca = PCA(n_components=2, random_state=42).fit(z)
        z = pca.transform(z)
        for c in candidates:
            svm = SVC(C=c, gamma='scale', class_weight='balanced').fit(z, y[m]==b)
            candidates[c].append((a,b,scaler,pca,svm))
        planes.append((a,b,scaler,pca))
        print(f'Pair {number}/136: {classes[a]} / {classes[b]}', flush=True)
    search = []
    for c,pairs in candidates.items():
        ranking,_ = vote(pairs,x[val],len(classes))
        search.append({'C':c, **metrics(y[val],ranking)})
    selected = max(search,key=lambda r:r['macro_f1_supported'])
    pairs = candidates[selected['C']]
    provenance = json.loads((args.features/'provenance.json').read_text())
    model = {'classes':classes,'pairs':pairs,'provenance':provenance,'selection':selected}
    with (args.output/'model.pkl').open('wb') as f:
        pickle.dump(model,f)
    report = {'source':str(args.features), 'provenance':provenance, 'selection':selected,'search':search,
              'method':'Pairwise train-only StandardScaler -> PCA(2) -> balanced RBF SVM; vote with bounded margin tie-break',
              'note':'Votes are not calibrated probabilities. Validation also selected the source backbone checkpoint.'}
    for s in ['train','val','test']:
        m = split == s
        ranking,votes = vote(pairs,x[m],len(classes))
        report[s] = metrics(y[m],ranking)
        np.savez_compressed(args.output/f'{s}_votes.npz',y=y[m],ranking=ranking,votes=votes,classes=classes)
    (args.output/'results.json').write_text(json.dumps(report,indent=2))
    gallery = ['<!doctype html><meta charset="utf-8"><title>Попарные плоскости PCA</title>',
               '<h1>136 пар пород: PCA обучена только на train каждой пары</h1>',
               '<p>Колонки train/val/test используют одну и ту же плоскость и масштаб. Цвет — истинная порода. Фон — решение SVM. Оси разных пар несопоставимы.</p>']
    pair_report=[]
    for index,(a,b,scaler,pca,svm) in enumerate(pairs):
        mask = np.isin(y,[a,b])
        coords=pca.transform(scaler.transform(x[mask])); yy=y[mask]; ss=split[mask]
        lo=coords.min(0);hi=coords.max(0);pad=np.maximum((hi-lo)*.05,.1);lo-=pad;hi+=pad
        gx,gy=np.meshgrid(np.linspace(lo[0],hi[0],100),np.linspace(lo[1],hi[1],100))
        background=svm.predict(np.c_[gx.ravel(),gy.ravel()]).reshape(gx.shape)
        fig,axes=plt.subplots(1,3,figsize=(15,4.5),sharex=True,sharey=True)
        record={'a':classes[a],'b':classes[b],'pca_variance':float(pca.explained_variance_ratio_.sum())}
        for ax,s in zip(axes,['train','val','test']):
            ax.contourf(gx,gy,background,levels=[-.5,.5,1.5],colors=['#e0efff','#ffe9dc'],alpha=.7)
            for k,color in [(a,'#1765b6'),(b,'#e05a13')]:
                mm=(ss==s)&(yy==k)
                ax.scatter(coords[mm,0],coords[mm,1],s=9,alpha=.6,color=color,label=f'{classes[k]} ({mm.sum()})')
            mm=ss==s
            record[s+'_accuracy']=float(accuracy_score(yy[mm]==b,svm.predict(coords[mm]))) if mm.any() else None
            ax.set(title=s,xlabel='PC1',xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]));ax.legend(fontsize=8)
        axes[0].set_ylabel('PC2')
        fig.suptitle(f'{classes[a]} vs {classes[b]} | retained train variance {record["pca_variance"]:.1%}')
        fig.tight_layout();name=f'{classes[a]}__{classes[b]}.png';fig.savefig(args.output/name,dpi=110);plt.close(fig)
        gallery.append(f'<h2>{classes[a]} / {classes[b]}</h2><img loading="lazy" src="{name}" style="max-width:100%">')
        pair_report.append(record)
        if index%20==0:print(f'Plots {index+1}/136',flush=True)
    (args.output/'index.html').write_text('\n'.join(gallery))
    (args.output/'pairs.json').write_text(json.dumps(pair_report,indent=2))
    print(json.dumps(report,indent=2),flush=True)


if __name__ == '__main__':
    main()

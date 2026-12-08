"""Train histogram gradient boosting on archived ResNet features; select on val only."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score


def scores(y, p):
    return {'n': len(y), 'accuracy': float((p.argmax(1) == y).mean()),
            'top3': float((np.argsort(-p, axis=1, kind='stable')[:, :3] == y[:, None]).any(1).mean()),
            'macro_f1_supported': float(f1_score(y, p.argmax(1), labels=np.unique(y), average='macro', zero_division=0))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--features', choices=['cnn', 'fusion'], default='cnn')
    ap.add_argument('--leaves', type=int, nargs='+', default=[7, 15])
    ap.add_argument('--iterations', type=int, nargs='+', default=[25, 50, 100, 150])
    ap.add_argument('--split-manifest', type=Path, help='Reassign cached tiles by SHA256 using another manifest')
    ap.add_argument('--kind', choices=['tree', 'forest'], required=True)
    args = ap.parse_args()
    if min(args.leaves) < 2 or min(args.iterations) < 1:
        ap.error('Leaves must be >=2 and iterations >=1')
    args.leaves = sorted(set(args.leaves))
    args.iterations = sorted(set(args.iterations))
    args.output.mkdir(parents=True, exist_ok=False)
    rows = [json.loads(s) for s in (args.run / 'tiles.jsonl').read_text().splitlines()]
    config = json.loads((args.run / 'config.json').read_text())
    assert hashlib.sha256((args.run / 'tiles.jsonl').read_bytes()).hexdigest() == config['manifest_sha256']
    if args.split_manifest:
        alternate = [json.loads(line) for line in args.split_manifest.read_text().splitlines()]
        lookup = {r['sha256']: r for r in alternate}
        if len(lookup) != len(alternate) or len({r['sha256'] for r in rows}) != len(rows):
            raise ValueError('Split reassignment requires unique tile hashes')
        if set(lookup) != {r['sha256'] for r in rows}:
            raise ValueError('Manifests must contain exactly the same tile hashes')
        for row in rows:
            other = lookup[row['sha256']]
            if row['label'] != other['label'] or other['split'] not in ('train', 'val', 'test'):
                raise ValueError('Label mismatch or invalid split')
        rows = [lookup[r['sha256']] for r in rows]
    cache = np.load(args.run / 'features.npz')
    x = cache['raw']
    assert len(x) == len(rows) and np.isfinite(x).all()
    if args.features == 'cnn':
        assert cache['blocks'][-1] in ['imagenet', 'trained_resnet', 'trained_cnn']
        dimension = int(cache['dimensions'][-1])
        assert 0 < dimension <= x.shape[1]
        x = x[:, -dimension:]
    classes = config['classes']
    y = np.array([classes.index(r['label']) for r in rows])
    masks = {s: np.array([r['split'] == s for r in rows]) for s in ['train', 'val', 'test']}
    assert set(y[masks['train']]) == set(range(len(classes)))
    tr, va, te = [masks[s] for s in ['train', 'val', 'test']]
    best, history = -1, []
    for depth in [5, 10, 20, None]:
        for leaf in [5, 20]:
            options = dict(max_depth=depth, min_samples_leaf=leaf, random_state=42)
            if args.kind == 'tree':
                model = DecisionTreeClassifier(**options)
            else:
                model = RandomForestClassifier(n_estimators=300, n_jobs=4, **options)
            model.fit(x[tr], y[tr])
            result = scores(y[va], model.predict_proba(x[va]))
            history.append({'depth': depth, 'min_samples_leaf': leaf, **result})
            print(history[-1], flush=True)
            if result['macro_f1_supported'] > best:
                best, selected = result['macro_f1_supported'], history[-1]
                with (args.output / 'model.pkl').open('wb') as f:
                    pickle.dump(model, f)
    with (args.output / 'model.pkl').open('rb') as f:
        model = pickle.load(f)
    result = {'kind': args.kind, 'source_run': str(args.run), 'features': args.features, 'classes': classes,
              'selection': selected, 'search': history, 'sklearn_version': __import__('sklearn').__version__}
    if (args.run / 'provenance.json').exists():
        result['feature_provenance'] = json.loads((args.run / 'provenance.json').read_text())
    if args.split_manifest:
        result['split_manifest'] = str(args.split_manifest.resolve())
        result['split_manifest_sha256'] = hashlib.sha256(args.split_manifest.read_bytes()).hexdigest()
        result['split_note'] = 'Only boosting splits reassigned; backbone training and selection unchanged.'
    for split in ['val', 'test']:
        m = masks[split]
        p = model.predict_proba(x[m])
        result[split] = scores(y[m], p)
        np.savez_compressed(args.output / f'{split}_probabilities.npz', y=y[m], probabilities=p, classes=classes)
    (args.output / 'results.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()

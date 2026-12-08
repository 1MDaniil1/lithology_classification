"""Auditable launcher: immutable code/data snapshots, MLflow, original trainers."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
CORE = ('experiment.py', 'frozen_features.py', 'models.py', 'plot_history.py')
DEFAULT_DATA = '/home/nilyamb/backend/artifacts/masked17_holeval_fixedtest_v1'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(data, allow_shared_holes=False):
    rows = [json.loads(s) for s in (data / 'tiles.jsonl').read_text().splitlines()]
    seen, hashes = set(), {}
    counts = {}
    for r in rows:
        p = Path(r['image'])
        if p.is_absolute() or '..' in p.parts or p.parts[:2] != (r['split'], r['label']):
            raise ValueError(f'Invalid path: {p}')
        if r['split'] not in ('train', 'val', 'test') or str(p) in seen:
            raise ValueError(f'Invalid split or duplicate: {p}')
        seen.add(str(p))
        path = data / p
        if not path.is_file():
            raise FileNotFoundError(f'Unavailable image (mount source disk): {path}')
        sha = digest(path)
        if sha != r['sha256']:
            raise ValueError(f'Changed image: {path}')
        if sha in hashes and hashes[sha] != r['split']:
            raise ValueError(f'Identical image across splits: {p}')
        hashes[sha] = r['split']
        counts.setdefault(r['split'], {}).setdefault(r['label'], 0)
        counts[r['split']][r['label']] += 1
    if set(counts) != {'train', 'val', 'test'}:
        raise ValueError('Three nonempty splits required')
    holes = {s: {(str(r['object_id']), r['hole']) for r in rows if r['split'] == s} for s in counts}
    if holes['train'] & holes['val'] and not allow_shared_holes:
        raise ValueError('Expected hole-independent train/val')
    return {'train_val_shared_holes': sorted(holes['train'] & holes['val']), 'counts': counts, 'manifest_sha256': digest(data / 'tiles.jsonl'),
            'test_shared_train_holes': sorted(holes['test'] & holes['train']),
            'test_shared_val_holes': sorted(holes['test'] & holes['val']),
            'image_hashes_verified': len(rows)}


class ConsoleOutput:
    """Collapse tqdm updates carried as separate lines through the subprocess pipe."""
    def __init__(self):
        self.active = False
        self.tty = sys.stdout.isatty()

    def clear(self):
        if self.active:
            print('\r\033[2K', end='', flush=True)
            self.active = False

    def write(self, line):
        text = line.strip()
        if not text:
            return
        if re.search(r'\d+%\|', text):
            if self.tty:
                width = max(10, shutil.get_terminal_size().columns - 1)
                print('\r\033[2K' + text[:width], end='', flush=True)
                self.active = True
            return  # Noninteractive output keeps epoch summaries, not progress spam.
        self.clear()
        try:
            record = json.loads(text)
        except ValueError:
            record = None
        if isinstance(record, dict) and 'epoch' in record and 'train_loss' in record:
            fields = [('train_loss', 'train loss'), ('val_loss', 'val loss'),
                      ('accuracy', 'val acc'), ('macro_f1', 'val F1'),
                      ('balanced_accuracy', 'val bal acc')]
            parts = [f"Epoch {record['epoch']:>3}"]
            parts += [f'{title}: {record[key]:.4f}' for key, title in fields if key in record]
            if 'lr' in record:
                parts.append(f"lr: {record['lr']:.2e}")
            print(' | '.join(parts), flush=True)
        else:
            print(line, end='' if line.endswith('\n') else '\n', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--import-core', type=Path, help='Copy original CNN project sources once; never silently replace')
    p.add_argument('--data', type=Path, help='Override preset dataset path')
    p.add_argument('--dataset', choices=['tiles', 'squares4cm'], default='tiles')
    p.add_argument('--width', type=int)
    p.add_argument('--height', type=int)
    p.add_argument('--allow-shared-holes', action='store_true', help='Explicitly allow historical train/val hole overlap; log it')
    p.add_argument('--name')
    p.add_argument('--backbone', choices=['resnet18', 'resnet50', 'efficientnet_b0'], default='resnet18')
    p.add_argument('--init', choices=['scratch', 'imagenet'], default='scratch')
    p.add_argument('--frozen', action='store_true')
    p.add_argument('--head', choices=['linear', 'mlp'], default='linear')
    p.add_argument('--features', choices=['cnn', 'fusion'], default='cnn')
    p.add_argument('--context', choices=['mean', 'transformer'])
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--patience', type=int, default=25)
    p.add_argument('--lr', type=float)
    p.add_argument('--augment', action='store_true')
    p.add_argument('--balance', action='store_true', help='Class loss balancing AND hole sampling')
    p.add_argument('--boost-and-pairs', action='store_true')
    p.add_argument('--trees-and-boost', action='store_true')
    p.add_argument('--check', action='store_true')
    a = p.parse_args()
    if a.import_core:
        source = a.import_core.resolve()
        for name in CORE:
            if not (source / name).is_file():
                p.error(f'Missing original source: {source / name}')
        target = ROOT / 'legacy/core'
        target.mkdir(exist_ok=False)
        for name in CORE:
            shutil.copy2(source / name, target / name)
        (target / 'provenance.json').write_text(json.dumps({n: digest(target / n) for n in CORE}, indent=2))
        print('Imported core. Commit legacy/core and uv.lock into Git.')
        return
    if not all((ROOT / 'legacy/core' / n).is_file() for n in CORE):
        p.error('Original trainer unavailable. First use --import-core PATH_TO_OLD_CNN_PROJECT')
    if a.init == 'imagenet' and a.backbone != 'resnet18':
        p.error('Historical adapter supports ImageNet only for ResNet18')
    if a.frozen and (a.init != 'imagenet' or a.head != 'linear' or a.context):
        p.error('Frozen preset requires ImageNet and linear single-tile head')
    if a.context and (a.backbone != 'resnet18' or a.features != 'cnn' or a.head != 'linear' or a.boost_and_pairs or a.trees_and_boost):
        p.error('Context requires ResNet18/CNN/linear and no downstream boosting')
    if (a.boost_and_pairs or a.trees_and_boost) and a.frozen:
        p.error('Feature extractor requires a trainable backbone checkpoint')
    if a.data is None:
        a.data = Path(DEFAULT_DATA if a.dataset == 'tiles' else '/run/media/nilyamb/SATA/lithology-training/prepared/squares17_4cm_v1')
    a.width = a.width if a.width is not None else (224 if a.dataset == 'squares4cm' else 498)
    a.height = a.height if a.height is not None else (224 if a.dataset == 'squares4cm' else 222)
    if min(a.width, a.height) < 32:
        p.error('Image dimensions must be at least 32')
    audit = validate(a.data, a.allow_shared_holes)
    print(json.dumps(audit, indent=2))
    if a.check:
        return
    if not a.name or not all(c.isalnum() or c in '-_' for c in a.name):
        p.error('--name must contain letters, numbers, underscores or hyphens')
    run = ROOT / 'runs' / a.name
    run.mkdir(parents=True, exist_ok=False)
    shutil.copytree(ROOT / 'legacy', run / 'source/legacy', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(__file__, run / 'source/run.py')
    shutil.copy2(ROOT / 'pyproject.toml', run / 'source/pyproject.toml')
    if (ROOT / 'uv.lock').exists():
        shutil.copy2(ROOT / 'uv.lock', run / 'source/uv.lock')
    shutil.copy2(a.data / 'tiles.jsonl', run / 'tiles.jsonl')
    (run / 'audit.json').write_text(json.dumps(audit, indent=2))
    (run / 'source_hashes.json').write_text(json.dumps({str(f.relative_to(run)): digest(f) for f in (run / 'source').rglob('*.py')}, indent=2))
    env = dict(os.environ, LITHOLOGY_CNN_REPO=str(run / 'source/legacy/core'),
               OPENBLAS_NUM_THREADS='4', OMP_NUM_THREADS='4')
    scripts = run / 'source/legacy'
    command = [sys.executable, '-u', str(scripts / 'fusion_features_ce.py'),
               '--data', str(a.data.resolve()), '--output', str(run / 'train'),
               '--allow-missing-val-classes', '--backbone', a.backbone, '--init', a.init,
               '--features', a.features, '--head', a.head, '--width', str(a.width), '--height', str(a.height),
               '--batch', str(a.batch), '--workers', str(a.workers), '--device', a.device,
               '--epochs', str(a.epochs), '--patience', str(a.patience),
               '--lr', str(a.lr or (1e-3 if a.init == 'scratch' or a.frozen else 1e-4))]
    if not a.frozen:
        command += ['--train-backbone']
    if a.augment:
        command += ['--illumination-augmentation']
    if a.balance:
        command += ['--class-balanced', '--hole-balanced']
    if a.context:
        command = [sys.executable, '-u', str(scripts / 'context_tiles.py'),
                   '--data', str(a.data.resolve()), '--output', str(run / 'train'),
                   '--method', a.context, '--context-size', '5', '--init', a.init,
                   '--width', str(a.width), '--height', str(a.height), '--batch', str(a.batch),
                   '--workers', str(a.workers), '--device', a.device,
                   '--epochs', str(a.epochs), '--patience', str(a.patience),
                   '--lr', str(a.lr or (1e-3 if a.init == 'scratch' else 1e-4))]
        if a.augment:
            command += ['--illumination-augmentation']
        if a.balance:
            command += ['--class-balanced', '--hole-balanced']
    commands = [command]
    if a.boost_and_pairs or a.trees_and_boost:
        cache = str(run / 'features')
        commands += [[sys.executable, '-u', str(scripts / 'extract_trained_resnet.py'), '--run', str(run / 'train'), '--output', cache, '--device', a.device, '--batch', str(a.batch)],
                     [sys.executable, '-u', str(scripts / 'boost_resnet.py'), '--run', cache, '--output', str(run / 'boost'), '--features', 'cnn', '--leaves', '7', '15', '31', '63', '127', '--iterations', '25', '50', '100', '150', '250', '400'],
                     [sys.executable, '-u', str(scripts / 'pairwise_planes.py'), '--features', cache, '--output', str(run / 'pairs')]]
    if a.trees_and_boost:
        if not a.boost_and_pairs:
            commands.pop()  # Pairwise SVM is optional, not part of the tree comparison.
        for kind in ['tree', 'forest']:
            commands.append([sys.executable, '-u', str(scripts / 'trees.py'), '--run', str(run / 'features'),
                             '--output', str(run / kind), '--kind', kind])
    (run / 'commands.json').write_text(json.dumps(commands, indent=2))
    import mlflow
    mlflow.set_tracking_uri(os.environ.get('MLFLOW_TRACKING_URI', 'sqlite:///' + str(ROOT / 'mlflow.db')))
    mlflow.set_experiment('lithology')
    with mlflow.start_run(run_name=a.name):
        mlflow.log_params({k: str(v) for k, v in vars(a).items()})
        mlflow.set_tag('manifest_sha256', audit['manifest_sha256'])
        try:
            console = ConsoleOutput()
            for stage, cmd in enumerate(commands):
                with (run / f'stage_{stage}.log').open('w') as log:
                    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env) as proc:
                        try:
                            for line in proc.stdout:
                                console.write(line)
                                log.write(line)
                                log.flush()
                                try:
                                    record = json.loads(line)
                                except ValueError:
                                    continue
                                if isinstance(record, dict) and 'epoch' in record:
                                    for k, v in record.items():
                                        if isinstance(v, (int, float)) and k != 'epoch':
                                            mlflow.log_metric(f'stage_{stage}/{k}', v, step=int(record['epoch']))
                            console.clear()
                            if proc.wait():
                                raise RuntimeError(f'Stage {stage} failed; see log')
                        except BaseException:
                            console.clear()
                            proc.terminate()
                            try:
                                proc.wait(timeout=10)
                            except subprocess.TimeoutExpired:
                                proc.kill()
                                proc.wait()
                            raise
            (run / 'SUCCESS').write_text('All stages completed successfully\n')
        finally:
            mlflow.log_artifacts(str(run), artifact_path='experiment')


if __name__ == '__main__':
    main()

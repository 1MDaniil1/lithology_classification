"""Export portable MLflow metadata, or prepare a local DB for viewing. No server starts."""
import argparse
import sqlite3
from pathlib import Path
ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['export', 'prepare'])
    a = p.parse_args()
    source = ROOT / ('mlflow.db' if a.action == 'export' else 'mlflow-history.db')
    target = ROOT / ('mlflow-history.db' if a.action == 'export' else 'mlflow-view.db')
    temp = target.with_suffix('.tmp')
    if not source.is_file():
        p.error(f'Missing {source}')
    src = sqlite3.connect(source.as_uri() + '?mode=ro', uri=True)
    dst = sqlite3.connect(temp)
    try:
        src.backup(dst)
        for table, key, column in [('experiments', 'experiment_id', 'artifact_location'), ('runs', 'run_uuid', 'artifact_uri')]:
            for identity, location in dst.execute(f'SELECT {key}, {column} FROM {table}').fetchall():
                if not location:
                    continue
                if a.action == 'export':
                    path = Path(location)
                    relative = path.relative_to(ROOT) if path.is_absolute() else path
                    if relative.parts[0] != 'mlruns' or '..' in relative.parts:
                        raise ValueError(f'Unsupported artifact location: {location}')
                    replacement = relative.as_posix()
                else:
                    relative = Path(location)
                    if relative.is_absolute() or '..' in relative.parts or relative.parts[0] != 'mlruns':
                        raise ValueError('Expected portable mlruns path')
                    replacement = str(ROOT / relative)
                dst.execute(f'UPDATE {table} SET {column}=? WHERE {key}=?', (replacement, identity))
        dst.commit()
    finally:
        src.close()
        dst.close()
    temp.replace(target)
    print(target)


if __name__ == '__main__':
    main()

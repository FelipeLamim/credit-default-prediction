"""Persistência e identidade de dados/configuração; nenhum caminho da máquina no manifesto."""
from __future__ import annotations
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from credit_default.config import PROJECT_ROOT, RESULTS_DIR, resolve

MODELS_DIR = PROJECT_ROOT / 'models'
PREDICTIONS_DIR = RESULTS_DIR / 'predictions'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                               default=lambda x: x.item() if isinstance(x, np.generic) else str(x)) + '\n')


def identity(cfg):
    return {'data_sha256': digest(resolve(cfg['data']['raw_file'])),
            'splits_sha256': digest(resolve(cfg['split']['file'])) if resolve(cfg['split']['file']).exists() else None,
            'config_sha256': hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
            'lock_sha256': digest(PROJECT_ROOT / 'uv.lock')}


def source_hashes():
    return {str(p.relative_to(PROJECT_ROOT)): digest(p)
            for p in sorted((PROJECT_ROOT / 'src').rglob('*.py'))}


def save_model(name, model, cfg):
    MODELS_DIR.mkdir(exist_ok=True)
    path = MODELS_DIR / f'{name}.joblib'
    joblib.dump(model, path, compress=3)
    write_json(path.with_suffix('.json'), {'identity': identity(cfg), 'sha256': digest(path),
                                         'source_hashes': source_hashes()})


def load_model(name, cfg):
    path = MODELS_DIR / f'{name}.joblib'
    meta = json.loads(path.with_suffix('.json').read_text())
    if meta['identity'] != identity(cfg) or meta['sha256'] != digest(path):
        raise RuntimeError(f'Modelo {name} incompatível com dados, configuração ou lock atuais.')
    return joblib.load(path)


def save_predictions(name, split, y, score, probability=None):
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({'index': y.index, 'y': np.asarray(y), 'score': score})
    if probability is not None:
        frame['probability'] = probability
    frame.to_csv(PREDICTIONS_DIR / f'{name}_{split}.csv', index=False)


@contextmanager
def stage_run(stage, cfg):
    start = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    def git(*args):
        return subprocess.run(['git', *args], cwd=PROJECT_ROOT, text=True,
                              capture_output=True).stdout.strip()
    cpu = next((x.split(':', 1)[1].strip() for x in open('/proc/cpuinfo')
                if x.startswith('model name')), platform.processor())
    record = {'stage': stage, 'started_utc': datetime.now(timezone.utc).isoformat(),
              'identity': identity(cfg), 'configuration': cfg, 'git_commit': git('rev-parse', 'HEAD'),
              'git_dirty': bool(git('status', '--porcelain')), 'source_hashes': source_hashes(),
              'python': platform.python_version(), 'platform': platform.system(),
              'kernel': platform.release(), 'cpu': cpu, 'logical_cpus': os.cpu_count(),
              'packages': {p: importlib.metadata.version(p) for p in
                           ['numpy', 'pandas', 'scikit-learn', 'scipy', 'matplotlib', 'joblib', 'threadpoolctl']}}
    try:
        yield
        record['status'] = 'success'
    except BaseException as exc:
        record['status'] = 'failed'
        record['error'] = repr(exc)
        raise
    finally:
        record['elapsed_seconds'] = time.perf_counter() - start
        record['finished_utc'] = datetime.now(timezone.utc).isoformat()
        stamp = record['started_utc'].replace(':', '').replace('.', '')
        write_json(RESULTS_DIR / 'provenance' / f'{stage}_{stamp}.json', record)

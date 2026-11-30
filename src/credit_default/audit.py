"""Sanidade estrutural e execução da função do notebook oficial no treino."""
import contextlib
import io
import json
from itertools import combinations
import numpy as np
import pandas as pd
from credit_default.artifacts import digest, write_json
from credit_default.config import PROJECT_ROOT, RESULTS_DIR
from credit_default.data import load_dataset, ORDINAL
from credit_default.splits import load_splits, get_partitions


def run_audit(cfg):
    X, y = load_dataset(cfg)
    splits = load_splits(cfg, len(X))
    labels = pd.Series(index=X.index, dtype=str)
    for label, idx in splits.items():
        labels.loc[idx] = label
    out = {'split_sizes': {s: len(i) for s, i in splits.items()},
           'split_positive_counts': {s: int(y.loc[i].sum()) for s, i in splits.items()},
           'identical_patterns_do_not_identify_people': True}
    for name, frame in [('predictors', X), ('complete_without_ID', pd.concat([X, y], axis=1))]:
        codes = pd.util.hash_pandas_object(frame, index=False)
        groups = pd.DataFrame({'pattern': codes, 'split': labels})
        counts = groups.groupby('pattern').size()
        cross = groups.groupby('pattern')['split'].nunique()
        out[name] = {'duplicate_excess_rows': int(frame.duplicated().sum()),
                     'rows_in_repeated_patterns': int(counts[counts > 1].sum()),
                     'patterns_crossing_partitions': int((cross > 1).sum()),
                     'rows_in_crossing_patterns': int(counts[cross > 1].sum()),
                     'pairwise': {f'{a}__{b}': int(len(set(codes.loc[splits[a]]) & set(codes.loc[splits[b]])))
                                  for a, b in combinations(splits, 2)}}
        if name == 'predictors':
            out['validation_rows_matching_train_predictors'] = int(codes.loc[splits['val']].isin(codes.loc[splits['train']]).sum())
    train = X.loc[splits['train']]
    out['negative_bill_customers'] = int((X.filter(like='BILL_AMT') < 0).any(axis=1).sum())
    out['negative_bill_entries'] = int((X.filter(like='BILL_AMT') < 0).sum().sum())
    out['train_pay_amt1_skew'] = float(train['PAY_AMT1'].skew())
    out['train_ranges'] = {c: [int(train[c].min()), int(train[c].max())] for c in X}
    out['train_pay0_rates'] = pd.DataFrame({'code': train.PAY_0, 'y': y.loc[train.index]}).groupby('code')['y'].agg(['count','mean']).reset_index().to_dict('records')
    write_json(RESULTS_DIR / 'data_audit.json', out)
    print(json.dumps(out, ensure_ascii=False, indent=2))


def run_instructor_gate(cfg):
    path = PROJECT_ROOT / 'references/provided_materials/projeto_apoio_gate_sanidade.ipynb'
    notebook = json.loads(path.read_text())
    # Células inspecionadas, mantidas intactas como referência; não executa o exemplo cancer.
    namespace = {}
    exec(compile(''.join(notebook['cells'][1]['source']).replace("warnings.filterwarnings('ignore')", ''), str(path), 'exec'), namespace)
    exec(compile(''.join(notebook['cells'][2]['source']), str(path), 'exec'), namespace)
    original = namespace['cross_validate']
    captured = {}
    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        captured.update({k: np.asarray(v).tolist() for k, v in result.items()})
        return result
    namespace['cross_validate'] = capture
    X, y = get_partitions(*load_dataset(cfg), cfg)['train']
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        result = namespace['check_dataset_gate'](X, y, dataset_name='UCI Default of Credit Card Clients')
    report = {'scope': 'training_only', 'reference_sha256': digest(path), 'official_result': result,
              'fold_results': captured, 'mean_metrics': {k: float(np.mean(v)) for k,v in captured.items() if k.startswith('test_')},
              'stdout': buffer.getvalue(),
              'differences_from_legacy_gate': 'Official: 5 stratified folds and weighted F1; legacy: fixed validation and positive F1. Official function executed on 18,000 training rows to preserve final test.'}
    write_json(RESULTS_DIR / 'instructor_gate.json', report)
    print(buffer.getvalue())
    if not result['passed']:
        raise RuntimeError('Gate oficial reprovado.')

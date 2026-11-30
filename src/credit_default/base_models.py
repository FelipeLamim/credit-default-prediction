"""Logística regularizada, CART e SVM; seleção exclusivamente na validação."""
from __future__ import annotations
import time
import warnings
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import ParameterSampler, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits
from credit_default.artifacts import save_model, save_predictions, load_model, write_json
from credit_default.config import RESULTS_DIR
from credit_default.data import CATEGORICAL, CONTINUOUS, ORDINAL, load_dataset
from credit_default.splits import get_partitions

BASE_NAMES = ['logistic', 'cart', 'svm']


def preprocessing(pay_categorical=True, scale=True):
    cats = CATEGORICAL + (ORDINAL if pay_categorical else [])
    nums = CONTINUOUS + ([] if pay_categorical else ORDINAL)
    return ColumnTransformer([
        ('numeric', StandardScaler() if scale else 'passthrough', nums),
        ('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cats),
    ], verbose_feature_names_out=True)


def make_model(name, params, seed):
    params = dict(params)
    pay_cat = params.pop('pay_categorical', False)
    if name == 'logistic':
        estimator = LogisticRegression(solver='liblinear', max_iter=5000, tol=1e-6,
                                       random_state=seed, **params)
    elif name == 'svm':
        estimator = SVC(kernel='rbf', probability=False, cache_size=512, tol=1e-3,
                        random_state=seed, **params)
    else:
        estimator = DecisionTreeClassifier(random_state=seed, **params)
    return Pipeline([('preprocess', preprocessing(pay_cat, name != 'cart')), ('model', estimator)])


def score(model, X):
    if hasattr(model, 'decision_function'):
        return model.decision_function(X)
    return model.predict_proba(X)[:, 1]


def configurations(name, cfg):
    n, seed = cfg['tuning']['n_iter'], cfg['seed']
    if name == 'cart':
        space = {'max_depth': [2, 3, 4, 5, 8, 12, None], 'min_samples_leaf': [1, 5, 20, 50, 100],
                 'ccp_alpha': [0.0, 0.0001, 0.001, 0.01], 'criterion': ['gini', 'entropy']}
        return list(ParameterSampler(space, n_iter=n, random_state=seed))
    space = ({'C': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0], 'l1_ratio': [0.0, 1.0]}
             if name == 'logistic' else
             {'C': [0.1, 1.0, 10.0, 100.0], 'gamma': [0.001, 0.01, 0.1, 'scale']})
    if n % 2:
        raise ValueError('n_iter deve ser par para comparar representações no mesmo orçamento.')
    sampled = list(ParameterSampler(space, n_iter=n // 2, random_state=seed))
    return [{**p, 'pay_categorical': cat} for p in sampled for cat in [False, True]]


def fit_checked(model, X, y):
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
        warnings.simplefilter('always', ConvergenceWarning)
        model.fit(X, y)
    convergence = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
    estimator = model.named_steps['model'] if hasattr(model, 'named_steps') else model
    iterations = np.asarray(getattr(estimator, 'n_iter_', [])).reshape(-1).tolist()
    status = int(getattr(estimator, 'fit_status_', 0))
    if convergence or status:
        raise RuntimeError(f'Ajuste não convergiu: {convergence}; status={status}')
    return time.perf_counter() - start, iterations


def candidate(name, params, parts, seed, idx):
    Xtr, ytr = parts['train']; Xva, yva = parts['val']
    model = make_model(name, params, seed)
    seconds, iterations = fit_checked(model, Xtr, ytr)
    row = {'candidate': idx, **params, 'fit_seconds': seconds, 'iterations': str(iterations),
           'converged': True, 'ap_train': average_precision_score(ytr, score(model, Xtr)),
           'ap_val': average_precision_score(yva, score(model, Xva))}
    return model, row


def run_base_models(cfg):
    parts = get_partitions(*load_dataset(cfg), cfg)
    # Os trabalhadores recebem apenas treino e validação.
    parts = {s: parts[s] for s in ['train', 'val']}
    summary = {}
    for name in BASE_NAMES:
        params = configurations(name, cfg)
        start = time.perf_counter()
        fitted = Parallel(n_jobs=cfg['execution']['search_jobs'])(
            delayed(candidate)(name, p, parts, cfg['seed'], i) for i,p in enumerate(params))
        wall = time.perf_counter() - start
        rows = pd.DataFrame([row for _, row in fitted])
        rows.to_csv(RESULTS_DIR / f'{name}_search.csv', index=False)
        winner = int(rows.ap_val.idxmax())
        model, row = fitted[winner]
        save_model(name, model, cfg)
        Xva,yva = parts['val']
        probabilities = model.predict_proba(Xva)[:, 1] if hasattr(model,'predict_proba') else None
        save_predictions(name, 'val', yva, score(model,Xva), probabilities)
        summary[name] = {'params': params[winner], 'val_ap': row['ap_val'], 'train_ap': row['ap_train'],
                         'search_wall_seconds': wall, 'search_fit_sum_seconds': float(rows.fit_seconds.sum()),
                         'selected_fit_seconds': row['fit_seconds'], 'converged': True,
                         'transformed_features': len(model.named_steps['preprocess'].get_feature_names_out())}
        if name != 'cart':
            summary[name]['representation_best_ap'] = {str(k):float(v) for k,v in rows.groupby('pay_categorical').ap_val.max().items()}
        write_json(RESULTS_DIR / 'base_best.json', summary)
        print(name, summary[name], flush=True)


def run_diagnostics(cfg):
    parts = get_partitions(*load_dataset(cfg), cfg)
    Xtr,ytr = parts['train']; Xva,yva = parts['val']
    learning, validation = [], []
    for name in BASE_NAMES:
        best = load_model(name,cfg)
        for seed in [42,43,44]:
            for fraction in [0.2,0.4,0.6,0.8,1.0]:
                if fraction < 1:
                    idx,_ = train_test_split(np.arange(len(ytr)), train_size=fraction, stratify=ytr, random_state=seed)
                else:
                    idx = np.arange(len(ytr))
                model = clone(best)
                fit_checked(model, Xtr.iloc[idx],ytr.iloc[idx])
                learning.append({'model':name,'seed':seed,'fraction':fraction,'n':len(idx),
                                 'train':average_precision_score(ytr.iloc[idx],score(model,Xtr.iloc[idx])),
                                 'val':average_precision_score(yva,score(model,Xva))})
        key,values = ('max_depth',[1,2,3,5,8,12,20]) if name=='cart' else ('C',[0.001,0.01,0.1,1,10,100])
        for value in values:
            model = clone(best).set_params(**{f'model__{key}':value})
            fit_checked(model,Xtr,ytr)
            validation.append({'model':name,'parameter':key,'value':value,
                               'train':average_precision_score(ytr,score(model,Xtr)),
                               'val':average_precision_score(yva,score(model,Xva))})
        pd.DataFrame(learning).to_csv(RESULTS_DIR/'learning_curves.csv',index=False)
        pd.DataFrame(validation).to_csv(RESULTS_DIR/'validation_curves.csv',index=False)
        print('Curvas concluídas:',name,flush=True)

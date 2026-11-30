"""Calibração interna ao treino, escolha na validação e congelamento antes do teste."""
import json
import time
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold
from credit_default.artifacts import (MODELS_DIR, digest, identity, load_model, save_model,
                                      save_predictions, write_json)
from credit_default.base_models import BASE_NAMES, score
from credit_default.config import RESULTS_DIR
from credit_default.data import load_dataset
from credit_default.metrics import evaluate, expected_cost, bayes_threshold
from credit_default.splits import get_partitions

FAMILIES = BASE_NAMES + ['random_forest', 'gradient_boosting']
ALL_MODELS = ['majority', 'logistic_naive'] + FAMILIES


def empirical_threshold(y, p, cost_fn=5, cost_fp=1):
    """Avalia todos os cortes distintos sem custo quadrático; desempate próximo de Bayes."""
    y,p=np.asarray(y),np.asarray(p)
    order=np.argsort(p,kind='stable'); ys,ps=y[order],p[order]
    values,first=np.unique(ps,return_index=True)
    positives=np.r_[0,np.cumsum(ys)]
    # Em cada corte, os primeiros `first` elementos são negativos; empate usa >=.
    fn=positives[first];fp=(len(y)-first)-(ys.sum()-fn)
    candidates=np.r_[values,np.nextafter(ps.max(),np.inf)]
    costs=np.r_[(cost_fn*fn+cost_fp*fp)/len(y), cost_fn*ys.sum()/len(y)]
    best=np.flatnonzero(np.isclose(costs,costs.min(),atol=1e-12,rtol=0))
    chosen=best[np.argmin(np.abs(candidates[best]-bayes_threshold(cost_fn,cost_fp)))]
    return float(candidates[chosen]),float(costs[chosen])


def run_calibration(cfg):
    if (RESULTS_DIR/'final_metrics.csv').exists():
        raise RuntimeError('Teste já foi avaliado. Não alterar seleção após exposição ao teste; use outro diretório para uma nova análise identificada.')
    parts=get_partitions(*load_dataset(cfg),cfg)
    Xtr,ytr=parts['train'];Xva,yva=parts['val']
    rows=[];frozen={};raw_aps={}
    for name in FAMILIES:
        base=load_model(name,cfg)
        from sklearn.metrics import average_precision_score
        raw_aps[name]=float(average_precision_score(yva,score(base,Xva)))
        options={}
        if hasattr(base,'predict_proba'):
            options['raw']=(base,0.)
        for method in ['sigmoid','isotonic']:
            start=time.perf_counter()
            model=CalibratedClassifierCV(clone(base),method=method,ensemble=False,n_jobs=1,
                cv=StratifiedKFold(n_splits=cfg['execution']['calibration_folds'],shuffle=True,random_state=cfg['seed']))
            model.fit(Xtr,ytr)
            options[method]=(model,time.perf_counter()-start)
        evaluated=[]
        for method,(model,seconds) in options.items():
            p=model.predict_proba(Xva)[:,1]
            metrics=evaluate(yva,p)
            row={'model':name,'method':method,'calibration_fit_seconds':seconds,**metrics}
            rows.append(row);evaluated.append((metrics['log_loss'],method,model,p))
            save_predictions(name+'_'+method,'val',yva,p,p)
        _,method,model,p=min(evaluated,key=lambda x:x[0])
        threshold,cost=empirical_threshold(yva,p,cfg['costs']['false_negative'],cfg['costs']['false_positive'])
        save_model(name+'_final',model,cfg)
        save_predictions(name+'_final','val',yva,p,p)
        frozen[name]={'method':method,'empirical_threshold':threshold,'validation_empirical_cost':cost,
                      'validation_raw_ap':raw_aps[name],'ranking_model_file':f'models/{name}.joblib',
                      'ranking_model_sha256':digest(MODELS_DIR/f'{name}.joblib'),'validation_probability_metrics':evaluate(yva,p),
                      'model_file':f'models/{name}_final.joblib',
                      'model_sha256':digest(MODELS_DIR/f'{name}_final.joblib')}
        pd.DataFrame(rows).to_csv(RESULTS_DIR/'calibration_validation.csv',index=False)
        print(name,method,'AP original=',raw_aps[name],flush=True)
    for name in ['majority','logistic_naive']:
        base=load_model(name,cfg);p=base.predict_proba(Xva)[:,1]
        threshold,cost=empirical_threshold(yva,p,cfg['costs']['false_negative'],cfg['costs']['false_positive'])
        frozen[name]={'method':'raw','empirical_threshold':threshold,
                      'model_file':f'models/{name}.joblib','model_sha256':digest(MODELS_DIR/f'{name}.joblib')}
    champion=max(raw_aps,key=raw_aps.get)
    record={'identity':identity(cfg),'champion':champion,
            'selection_rule':'max validation AP before calibration; probability method minimizes validation log loss within each family',
            'fit_scope':'training_only; no train+validation refit', 'models':frozen}
    write_json(RESULTS_DIR/'selection_frozen.json',record)
    print('Procedimento congelado:',champion,flush=True)

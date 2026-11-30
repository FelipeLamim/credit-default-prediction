"""Avaliação final explícita e comparações pareadas de previsões fixas."""
import json
import time
from itertools import combinations
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve, precision_recall_curve
from credit_default.artifacts import (PROJECT_ROOT, RESULTS_DIR, MODELS_DIR, PREDICTIONS_DIR,
                                      digest, identity, load_model, save_predictions, write_json)
from credit_default.base_models import score
from credit_default.calibration import ALL_MODELS, FAMILIES
from credit_default.data import load_dataset
from credit_default.metrics import evaluate, expected_cost, bayes_threshold
from credit_default.splits import get_partitions


def bootstrap_comparisons(y, predictions, cfg, split, champion=None):
    y=np.asarray(y);names=list(predictions);n=len(y)
    rounds=cfg['execution']['bootstrap_intervals'];rng=np.random.default_rng(cfg['seed'])
    ap=np.empty((rounds,len(names)));auc=ap.copy();brier=ap.copy();ll=ap.copy()
    cost_half=ap.copy();cost_bayes=ap.copy()
    grid=np.linspace(0,1,101);roc_samples=[];pr_samples=[]
    for b in range(rounds):
        idx=rng.integers(0,n,n);yb=y[idx]
        if len(np.unique(yb)) != 2:
            raise ValueError('Bootstrap com uma classe; amostra insuficiente para ROC.')
        for j,name in enumerate(names):
            p=np.asarray(predictions[name])[idx]
            ap[b,j]=average_precision_score(yb,p);auc[b,j]=roc_auc_score(yb,p)
            brier[b,j]=np.mean((p-yb)**2)
            pc=np.clip(p,np.finfo(float).eps,1-np.finfo(float).eps)
            ll[b,j]=-np.mean(yb*np.log(pc)+(1-yb)*np.log1p(-pc))
            for t,arr in [(0.5,cost_half),(bayes_threshold(cfg['costs']['false_negative'],cfg['costs']['false_positive']),cost_bayes)]:
                decision=p>=t
                arr[b,j]=np.mean(cfg['costs']['false_negative']*((yb==1)&~decision)+cfg['costs']['false_positive']*((yb==0)&decision))
            if name==champion:
                fpr,tpr,_=roc_curve(yb,p);prec,rec,_=precision_recall_curve(yb,p)
                roc_samples.append(np.interp(grid,fpr,tpr))
                positions=np.minimum(np.searchsorted(rec[::-1],grid,side='left'),len(prec)-1)
                pr_samples.append(prec[::-1][positions])
    intervals=[]
    for j,name in enumerate(names):
        row={'model':name}
        for metric,arr in [('ap',ap),('roc_auc',auc),('brier',brier),('log_loss',ll),('cost_05',cost_half),('cost_bayes',cost_bayes)]:
            row[metric+'_low'],row[metric+'_high']=np.percentile(arr[:,j],[2.5,97.5])
        delta=cost_bayes[:,j]-cost_half[:,j]
        row['cost_delta_bayes_minus_05_low'],row['cost_delta_bayes_minus_05_high']=np.percentile(delta,[2.5,97.5])
        intervals.append(row)
    paired=[]
    for a,b in combinations(range(len(names)),2):
        low,high=np.percentile(ap[:,a]-ap[:,b],[2.5,97.5])
        paired.append({'model_a':names[a],'model_b':names[b],
                       'ap_difference':average_precision_score(y,predictions[names[a]])-average_precision_score(y,predictions[names[b]]),
                       'low':low,'high':high})
    pd.DataFrame(intervals).to_csv(RESULTS_DIR/f'{split}_intervals.csv',index=False)
    pd.DataFrame(paired).to_csv(RESULTS_DIR/f'{split}_paired_ap.csv',index=False)
    np.savez_compressed(PREDICTIONS_DIR/f'{split}_bootstrap.npz',ap=ap,roc_auc=auc,brier=brier,log_loss=ll,
                        cost_05=cost_half,cost_bayes=cost_bayes,names=np.array(names))
    if champion:
        np.savez_compressed(PREDICTIONS_DIR/f'{split}_curve_bands.npz',grid=grid,
            roc_low=np.percentile(roc_samples,2.5,axis=0),roc_high=np.percentile(roc_samples,97.5,axis=0),
            pr_low=np.percentile(pr_samples,2.5,axis=0),pr_high=np.percentile(pr_samples,97.5,axis=0))


def run_final(cfg):
    frozen_path=RESULTS_DIR/'selection_frozen.json'
    frozen=json.loads(frozen_path.read_text())
    if frozen['identity']!=identity(cfg):
        raise RuntimeError('Seleção incompatível com dados/configuração/lock.')
    if (RESULTS_DIR/'final_metrics.csv').exists():
        previous=json.loads((RESULTS_DIR/'final_evaluation.json').read_text())
        if previous['selection_sha256']!=digest(frozen_path):
            raise RuntimeError('Seleção alterada após teste.')
        print('Avaliação final já existe com a mesma seleção; use render/verify para conferir sem reajustar.')
        return
    for spec in frozen['models'].values():
        if 'ranking_model_file' in spec and digest(PROJECT_ROOT/spec['ranking_model_file'])!=spec['ranking_model_sha256']:
            raise RuntimeError('Modelo de ranking congelado alterado.')
        if digest(PROJECT_ROOT/spec['model_file'])!=spec['model_sha256']:
            raise RuntimeError('Modelo congelado alterado.')
    X,y=load_dataset(cfg);parts=get_partitions(X,y,cfg)
    Xte,yte=parts['test'];Xva,yva=parts['val']
    final_rows=[];decisions=[];predictions={};raw_predictions={};val_predictions={};sensitivity=[]
    train_hash=pd.util.hash_pandas_object(parts['train'][0],index=False)
    te_hash=pd.util.hash_pandas_object(Xte,index=False);nonmatch=~te_hash.isin(train_hash).to_numpy()
    for name in ALL_MODELS:
        model=load_model(name+'_final' if name in FAMILIES else name,cfg)
        p=model.predict_proba(Xte)[:,1];predictions[name]=p
        raw_model=load_model(name,cfg)
        raw_scores=score(raw_model,Xte);raw_predictions[name]=raw_scores
        save_predictions(name,'test',yte,raw_scores,p)
        val_predictions[name]=model.predict_proba(Xva)[:,1]
        final_rows.append({'model':name,'method':frozen['models'][name]['method'],
                           'raw_average_precision':average_precision_score(yte,raw_scores),
                           'raw_roc_auc':roc_auc_score(yte,raw_scores),**evaluate(yte,p)})
        thresholds={'0.5':0.5,'bayes':bayes_threshold(cfg['costs']['false_negative'],cfg['costs']['false_positive']),
                    'validation_empirical':frozen['models'][name]['empirical_threshold']}
        for label,t in thresholds.items():
            decisions.append({'model':name,'rule':label,**evaluate(yte,p,t,cfg['costs']['false_negative'],cfg['costs']['false_positive'])})
        sensitivity.append({'model':name,'excluded_test_rows':int((~nonmatch).sum()),
                            'ap_all':average_precision_score(yte,p),
                            'ap_without_train_predictor_matches':average_precision_score(yte.to_numpy()[nonmatch],p[nonmatch])})
    ranking_uncertainty(yte,raw_predictions,cfg,'test_raw')
    bootstrap_comparisons(yte,predictions,cfg,'test',frozen['champion'])
    bootstrap_comparisons(yva,val_predictions,cfg,'validation')
    prevalence=float(parts['train'][1].mean())
    write_json(RESULTS_DIR/'constant_probability_reference.json',
        {'training_prevalence':prevalence,'test_probability_metrics':evaluate(yte,np.full(len(yte),prevalence)),
         'always_negative_cost':float(cfg['costs']['false_negative']*yte.mean()),
         'always_positive_cost':float(cfg['costs']['false_positive']*(1-yte.mean()))})
    pd.DataFrame(final_rows).to_csv(RESULTS_DIR/'final_metrics.csv',index=False)
    pd.DataFrame(decisions).to_csv(RESULTS_DIR/'final_decisions.csv',index=False)
    pd.DataFrame(sensitivity).to_csv(RESULTS_DIR/'duplicate_sensitivity.csv',index=False)
    write_json(RESULTS_DIR/'final_evaluation.json',{'selection_sha256':digest(frozen_path),'identity':identity(cfg),
        'bootstrap_rounds':cfg['execution']['bootstrap_intervals'],
        'uncertainty_scope':'paired iid row bootstrap of fixed predictions; conditional on selected fitted procedure; no retraining/selection uncertainty; no multiplicity correction',
        'test_predictions_sha256':{n:digest(PREDICTIONS_DIR/f'{n}_test.csv') for n in ALL_MODELS}})
    print(pd.DataFrame(final_rows)[['model','average_precision','roc_auc','brier','log_loss']].to_string(index=False))


def run_benchmark(cfg):
    """Serial por família: 3 reajustes, warmup e 10 inferências de 6000 linhas; RF 4 threads."""
    parts=get_partitions(*load_dataset(cfg),cfg)
    Xtr,ytr=parts['train'];Xva,_=parts['val'];rows=[]
    for name in FAMILIES:
        base=load_model(name,cfg);final=load_model(name+'_final',cfg)
        fits=[]
        for _ in range(3):
            model=clone(base);start=time.perf_counter();model.fit(Xtr,ytr);fits.append(time.perf_counter()-start)
        for label,model in [('base',base),('selected_probability',final)]:
            predict=model.predict_proba if hasattr(model,'predict_proba') else model.decision_function
            predict(Xva);times=[];single=[]
            for _ in range(10):
                start=time.perf_counter();predict(Xva);times.append(time.perf_counter()-start)
                start=time.perf_counter();predict(Xva.iloc[:1]);single.append(time.perf_counter()-start)
            rows.append({'model':name,'procedure':label,'base_fit_median_seconds':np.median(fits),
                         'base_fit_min_seconds':min(fits),'base_fit_max_seconds':max(fits),
                         'inference_batch_n':len(Xva),'inference_median_seconds':np.median(times),
                         'inference_single_median_seconds':np.median(single),'fit_repeats':3,'inference_repeats':10})
        print('Tempos:',name,flush=True)
        pd.DataFrame(rows).to_csv(RESULTS_DIR/'computational_cost.csv',index=False)


def ranking_uncertainty(y,predictions,cfg,prefix):
    y=np.asarray(y);names=list(predictions);rng=np.random.default_rng(cfg['seed'])
    scores=[]
    for _ in range(cfg['execution']['bootstrap_intervals']):
        idx=rng.integers(0,len(y),len(y))
        scores.append([average_precision_score(y[idx],np.asarray(predictions[n])[idx]) for n in names])
    scores=np.asarray(scores);rows=[];paired=[]
    for j,name in enumerate(names):
        lo,hi=np.percentile(scores[:,j],[2.5,97.5])
        rows.append({'model':name,'average_precision':average_precision_score(y,predictions[name]),'low':lo,'high':hi})
    for i,j in combinations(range(len(names)),2):
        lo,hi=np.percentile(scores[:,i]-scores[:,j],[2.5,97.5])
        paired.append({'model_a':names[i],'model_b':names[j],
            'ap_difference':rows[i]['average_precision']-rows[j]['average_precision'],'low':lo,'high':hi})
    pd.DataFrame(rows).to_csv(RESULTS_DIR/f'{prefix}_intervals.csv',index=False)
    pd.DataFrame(paired).to_csv(RESULTS_DIR/f'{prefix}_paired_ap.csv',index=False)

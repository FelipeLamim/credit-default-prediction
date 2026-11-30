"""Coeficientes expandidos, efeitos centrados por variável e permutação da logística."""
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from credit_default.artifacts import load_model, write_json
from credit_default.config import RESULTS_DIR
from credit_default.data import load_dataset, FEATURES
from credit_default.splits import get_partitions


def run_interpretation(cfg):
    parts=get_partitions(*load_dataset(cfg),cfg)
    Xtr,ytr=parts['train'];Xva,yva=parts['val']
    model=load_model('logistic',cfg);pre=model.named_steps['preprocess']
    coef=model.named_steps['model'].coef_[0];transformed=pre.transform(Xtr)
    names=pre.get_feature_names_out();rows=[];groups={f:[] for f in FEATURES}
    numeric=list(pre.transformers_[0][2]);categorical=list(pre.transformers_[1][2])
    for i,col in enumerate(numeric):
        groups[col].append(i)
        rows.append({'expanded_feature':str(names[i]),'original_feature':col,'coefficient':coef[i],
                     'contrast_to_reference':coef[i],'reference':'one training standard deviation',
                     'kind':'standardized_numeric'})
    offset=len(numeric)
    encoder=pre.named_transformers_['categorical']
    for col,levels in zip(categorical,encoder.categories_):
        indices=list(range(offset,offset+len(levels)));groups[col]=indices
        reference=-1 if col.startswith('PAY_') and -1 in levels else levels[0]
        ref_idx=indices[list(levels).index(reference)]
        for i,level in zip(indices,levels):
            rows.append({'expanded_feature':str(names[i]),'original_feature':col,'level':int(level),
                         'coefficient':coef[i],'contrast_to_reference':coef[i]-coef[ref_idx],
                         'reference':str(reference),'kind':'category'})
        offset+=len(levels)
    pd.DataFrame(rows).to_csv(RESULTS_DIR/'logistic_coefficients.csv',index=False)
    perm=permutation_importance(model,Xva,yva,scoring='average_precision',n_repeats=cfg['ensembles']['permutation_repeats'],random_state=cfg['seed'])
    grouped=pd.DataFrame({'feature':FEATURES,'linear_contribution_sd':
        [float(np.std(transformed[:,groups[f]]@coef[groups[f]])) for f in FEATURES],
        'logistic_mda':perm.importances_mean,'logistic_mda_std':perm.importances_std})
    for name in ['random_forest','gradient_boosting']:
        imp=pd.read_csv(RESULTS_DIR/f'{name}_importances.csv')[['feature','mdi','mda','mda_std']]
        grouped=grouped.merge(imp.rename(columns={c:f'{name}_{c}' for c in ['mdi','mda','mda_std']}),on='feature')
    grouped.sort_values('linear_contribution_sd',ascending=False).to_csv(RESULTS_DIR/'interpretation_comparison.csv',index=False)
    write_json(RESULTS_DIR/'logistic_interpretation.json',{
        'intercept':float(model.named_steps['model'].intercept_[0]),
        'group_magnitude_definition':'training SD of each original variable contribution to the linear logit; dummy groups kept together',
        'warning':'descriptive conditional association, not causal effects or fairness evidence; correlated variables share predictive information'})

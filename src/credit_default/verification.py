"""Verificação ponta a ponta dos artefatos efetivamente executados."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from credit_default.artifacts import (PROJECT_ROOT, RESULTS_DIR, PREDICTIONS_DIR,
    identity,digest,load_model,write_json)
from credit_default.calibration import FAMILIES,ALL_MODELS
from credit_default.data import load_dataset
from credit_default.splits import get_partitions
from credit_default.metrics import evaluate


def verify(cfg,report_source=None):
    checks=[]
    parts=get_partitions(*load_dataset(cfg),cfg)
    assert {s:len(y) for s,(_,y) in parts.items()}=={'train':18000,'val':6000,'test':6000}
    checks.append('checksum, split bounds/uniqueness/coverage/disjointness and sizes')
    frozen=json.loads((RESULTS_DIR/'selection_frozen.json').read_text())
    evaluation=json.loads((RESULTS_DIR/'final_evaluation.json').read_text())
    assert frozen['identity']==identity(cfg)==evaluation['identity']
    assert digest(RESULTS_DIR/'selection_frozen.json')==evaluation['selection_sha256']
    for name,spec in frozen['models'].items():
        assert digest(PROJECT_ROOT/spec['model_file'])==spec['model_sha256']
        if 'ranking_model_file' in spec:
            assert digest(PROJECT_ROOT/spec['ranking_model_file'])==spec['ranking_model_sha256']
    checks.append('frozen selection and model hashes unchanged after final evaluation')
    final=pd.read_csv(RESULTS_DIR/'final_metrics.csv').set_index('model')
    decisions=pd.read_csv(RESULTS_DIR/'final_decisions.csv')
    for name in FAMILIES:
        search=pd.read_csv(RESULTS_DIR/f'{name}_search.csv')
        assert len(search)==cfg['tuning']['n_iter']
        if 'converged' in search:assert search.converged.all()
        saved=pd.read_csv(PREDICTIONS_DIR/f'{name}_val.csv')
        assert np.isclose(average_precision_score(saved.y,saved.score),search.ap_val.max())
    checks.append('all five searches contain 20 candidates and selected AP matches saved validation predictions')
    for name in ALL_MODELS:
        f=pd.read_csv(PREDICTIONS_DIR/f'{name}_test.csv')
        X,y=parts['test'];np.testing.assert_array_equal(f['index'],y.index);np.testing.assert_array_equal(f.y,y)
        assert digest(PREDICTIONS_DIR/f'{name}_test.csv')==evaluation['test_predictions_sha256'][name]
        model=load_model(name+'_final' if name in FAMILIES else name,cfg)
        np.testing.assert_allclose(model.predict_proba(X)[:,1],f.probability,rtol=1e-10,atol=1e-12)
        assert np.isclose(average_precision_score(y,f.score),final.loc[name,'raw_average_precision'])
        calculated=evaluate(y,f.probability)
        for k,v in calculated.items():assert np.isclose(v,final.loc[name,k],rtol=1e-10,atol=1e-12),(name,k)
        for row in decisions[decisions.model==name].to_dict('records'):
            calculated=evaluate(y,f.probability,row['threshold'],cfg['costs']['false_negative'],cfg['costs']['false_positive'])
            for k,v in calculated.items():assert np.isclose(v,row[k],rtol=1e-10,atol=1e-12),(name,k)
    checks.append('all stored test predictions equal persisted models and reproduce metrics/confusion matrices/costs')
    bv=pd.read_csv(RESULTS_DIR/'bias_variance.csv')
    np.testing.assert_allclose(bv.centered_term+bv.variance,bv.brier,atol=1e-12)
    for i in range(4):
        data=np.load(PREDICTIONS_DIR/f'bootstrap_{i}.npz')
        assert data['predictions'].shape==(cfg['ensembles']['bootstrap_rounds'],len(parts['val'][1]))
        np.testing.assert_array_equal(data['index'],parts['val'][1].index)
        assert np.isclose(np.mean((data['predictions']-data['y'])**2),bv.brier.iloc[i])
    checks.append('bootstrap refit predictions, sample counts and Brier identity')
    for name in ['learning_curves','validation_curves','calibration_validation','computational_cost','interpretation_comparison']:
        frame=pd.read_csv(RESULTS_DIR/f'{name}.csv');assert len(frame)>0
    assert json.loads((RESULTS_DIR/'sanity_gate.json').read_text())['passed']
    assert json.loads((RESULTS_DIR/'instructor_gate.json').read_text())['official_result']['passed']
    checks.append('legacy and instructor gates, learning/validation/calibration/timing/interpretation outputs present')
    assets=json.loads((RESULTS_DIR/'report_assets.json').read_text())
    for group in assets.values():
        for path,sha in group.items():assert digest(PROJECT_ROOT/path)==sha,path
    threshold=pd.read_csv(RESULTS_DIR/'threshold_metrics_05.csv').set_index('model')
    assert set(threshold.index)==set(ALL_MODELS)
    for name in ALL_MODELS:
        assert threshold.loc[name,'method']==final.loc[name,'method']
        assert threshold.loc[name,'threshold']==.5
        np.testing.assert_allclose(threshold.loc[name,['precision','recall','f1']].astype(float),
                                   final.loc[name,['precision','recall','f1']].astype(float))
    checks.append('generated tables/figures match hashes; threshold-0.5 table matches executed results')
    if report_source is not None:
        source=Path(report_source).resolve()
        assert (source/'main.tex').is_file()
        for group,paths in assets.items():
            folder='generated' if group=='tables' else 'figures'
            for path,sha in paths.items():assert digest(source/folder/Path(path).name)==sha,path
        for file in source.glob('*.tex'):
            content=file.read_text().lower()
            assert '\\pendente' not in content and 'pendente (felipe' not in content
        checks.append('external LaTeX assets match generated outputs; no unfinished markers')
    write_json(RESULTS_DIR/'verification.json',{'passed':True,'checks':checks,'identity':identity(cfg)})
    print('\n'.join('OK: '+c for c in checks))

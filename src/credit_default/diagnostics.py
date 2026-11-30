"""Decomposição algébrica e incerteza condicional dos reajustes bootstrap."""
import numpy as np


def decompose_predictions(preds, y, seed=42, rounds=1000):
    preds, y = np.asarray(preds), np.asarray(y)
    B,n = preds.shape
    if B < 2 or len(y) != n:
        raise ValueError('São necessários pelo menos dois reajustes e rótulos alinhados.')
    def components(p):
        variance = float(p.var(axis=0, ddof=1).mean())
        centered = float(((p.mean(axis=0)-y)**2).mean() - variance / len(p))
        brier = float(((p-y)**2).mean())
        if not np.isclose(centered+variance,brier,atol=1e-12):
            raise AssertionError('Identidade Brier violada.')
        return centered,variance,brier
    centered,variance,brier = components(preds)
    rng = np.random.default_rng(seed)
    estimates = np.array([components(preds[rng.integers(0,B,B)]) for _ in range(rounds)])
    out = {'centered_term':centered,'variance':variance,'brier':brier}
    for i,k in enumerate(list(out)):
        # Intervalo bootstrap básico: corrige o deslocamento do plug-in da variância
        # ao reamostrar uma distribuição empírica com somente B=20 vetores.
        out[k+'_low'],out[k+'_high'] = (2*out[k]-np.percentile(estimates[:,i],[97.5,2.5])).tolist()
    return out


def run_uncertainty(cfg):
    """Reutiliza os reajustes persistidos; comparação pareada na AP original de validação."""
    import pandas as pd
    from itertools import combinations
    from sklearn.metrics import average_precision_score
    from credit_default.artifacts import RESULTS_DIR, PREDICTIONS_DIR
    from credit_default.calibration import ALL_MODELS
    rows=[]
    labels=['árvore do RF','Random Forest','árvore rasa (comparador)','Gradient Boosting']
    for i,label in enumerate(labels):
        data=np.load(PREDICTIONS_DIR/f'bootstrap_{i}.npz')
        rows.append({'model':label,**decompose_predictions(data['predictions'],data['y'],cfg['seed'])})
    pd.DataFrame(rows).to_csv(RESULTS_DIR/'bias_variance.csv',index=False)
    predictions={n:pd.read_csv(PREDICTIONS_DIR/f'{n}_val.csv') for n in ALL_MODELS}
    y=predictions[ALL_MODELS[0]].y.to_numpy();rng=np.random.default_rng(cfg['seed'])
    for f in predictions.values():
        np.testing.assert_array_equal(f['index'],predictions[ALL_MODELS[0]]['index'])
        np.testing.assert_array_equal(f.y,y)
    samples=[]
    for _ in range(cfg['execution']['bootstrap_intervals']):
        idx=rng.integers(0,len(y),len(y))
        samples.append([average_precision_score(y[idx],predictions[n].score.to_numpy()[idx]) for n in ALL_MODELS])
    scores=np.array(samples);rows=[]
    for i,j in combinations(range(len(ALL_MODELS)),2):
        a,b=ALL_MODELS[i],ALL_MODELS[j]
        lo,hi=np.percentile(scores[:,i]-scores[:,j],[2.5,97.5])
        rows.append({'model_a':a,'model_b':b,'ap_difference':average_precision_score(y,predictions[a].score)-average_precision_score(y,predictions[b].score),'low':lo,'high':hi})
    pd.DataFrame(rows).to_csv(RESULTS_DIR/'validation_raw_paired_ap.csv',index=False)
    print('Intervalos condicionais Brier e diferenças pareadas na validação original calculados.')

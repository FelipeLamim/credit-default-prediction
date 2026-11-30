import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, auc, precision_recall_curve
from credit_default.splits import validate_split_frame
from credit_default.base_models import preprocessing, configurations, make_model, fit_checked, score
from credit_default.data import FEATURES
from credit_default.metrics import bayes_threshold,expected_cost,evaluate
from credit_default.diagnostics import decompose_predictions
from credit_default.calibration import empirical_threshold


def test_split_integrity_rejects_corruption():
    good=pd.DataFrame({'index':[0,1,2,3,4,5],'split':['train','train','train','val','test','test']})
    validate_split_frame(good,6)
    for bad in [good.iloc[:-1],good.assign(index=[0,1,1,3,4,5]),good.assign(index=[0,1,2,3,4,6]),
                good.assign(split=['train']*6),good.assign(index=np.arange(6)+0.5),good.rename(columns={'split':'part'})]:
        with pytest.raises(ValueError):validate_split_frame(bad,6)


def test_preprocessing_only_learns_training():
    train=pd.DataFrame({f:[1.,2.,3.,4.] for f in FEATURES})
    validation=train.copy();validation['LIMIT_BAL']=1e9;validation['EDUCATION']=99
    pre=preprocessing(True).fit(train)
    mean=pre.named_transformers_['numeric'].mean_.copy()
    categories=[v.copy() for v in pre.named_transformers_['categorical'].categories_]
    actual=pre.transform(validation)
    assert np.isfinite(actual).all()
    np.testing.assert_array_equal(mean,pre.named_transformers_['numeric'].mean_)
    assert all(99 not in levels for levels in categories)
    assert pre.transform(train).shape==actual.shape
    assert mean[0]==2.5


def test_costs_metrics_and_empirical_threshold():
    y=np.array([0,0,1,1]);p=np.array([.1,.3,.2,.8])
    assert bayes_threshold(5,1)==1/6
    assert expected_cost(y,p>=.5,5,1)==1.25
    assert expected_cost(y,p>=1/6,5,1)==.25
    out=evaluate(y,p,1/6,5,1)
    assert (out['tn'],out['fp'],out['fn'],out['tp'])==(1,1,0,2)
    assert out['expected_cost']==.25
    threshold,cost=empirical_threshold(y,p)
    assert cost==.25 and expected_cost(y,p>=threshold,5,1)==cost
    for y,p in [(np.array([0,1,0,1]),np.array([.1,.1,.2,.2])),(y,p)]:
        t,cost=empirical_threshold(y,p)
        cuts=np.r_[np.unique(p),np.nextafter(max(p),np.inf)]
        assert cost==min(expected_cost(y,p>=c,5,1) for c in cuts)
    with pytest.raises(ValueError):bayes_threshold(0,0)
    with pytest.raises(ValueError):evaluate([0,1],[.2,1.1])


def test_ap_is_not_trapezoidal_pr_auc():
    y=np.array([1,0,1,0]);p=np.array([.9,.8,.7,.6])
    precision,recall,_=precision_recall_curve(y,p)
    assert not np.isclose(average_precision_score(y,p),auc(recall,precision))
    assert evaluate(y,p)['average_precision']==average_precision_score(y,p)


def test_finite_bootstrap_identity():
    p=np.array([[.1,.9,.3],[.4,.7,.6],[.3,.8,.5]])
    y=np.array([0,1,1]);out=decompose_predictions(p,y,rounds=20)
    assert np.isclose(out['centered_term']+out['variance'],out['brier'],atol=1e-14)
    assert np.isclose(out['variance'],p.var(axis=0,ddof=1).mean())
    assert np.isclose(out['centered_term'],np.mean((p.mean(0)-y)**2)-out['variance']/3)


def test_balanced_search_budget_and_training_smoke():
    cfg={'seed':42,'tuning':{'n_iter':20}}
    for name in ['logistic','svm']:
        params=configurations(name,cfg)
        assert len(params)==20
        assert sum(p['pay_categorical'] for p in params)==10
    rng=np.random.default_rng(42)
    X=pd.DataFrame(rng.normal(size=(120,23)),columns=FEATURES)
    for c in ['SEX','EDUCATION','MARRIAGE','PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6']:
        X[c]=rng.integers(0,3,len(X))
    y=pd.Series((X.LIMIT_BAL+X.AGE>0).astype(int))
    for name,params in [('logistic',{'C':1.,'l1_ratio':0.,'pay_categorical':True}),
                        ('cart',{'max_depth':3}),('svm',{'C':1.,'gamma':'scale','pay_categorical':True})]:
        model=make_model(name,params,42)
        fit_checked(model,X.iloc[:100],y.iloc[:100])
        assert len(score(model,X.iloc[100:]))==20


def test_internal_calibration_refits_preprocessing():
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    means=[]
    class RecordingScaler(StandardScaler):
        def fit(self,X,y=None,sample_weight=None):
            means.append(np.asarray(X).mean(axis=0))
            return super().fit(X,y,sample_weight=sample_weight)
    rng=np.random.default_rng(7)
    X=pd.DataFrame(rng.normal(size=(90,23)),columns=FEATURES)
    for c in ['SEX','EDUCATION','MARRIAGE','PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6']:X[c]=rng.integers(0,3,len(X))
    y=pd.Series(np.tile([0,1],45))
    model=make_model('logistic',{'C':1.,'l1_ratio':0.,'pay_categorical':True},42)
    model.set_params(preprocess__numeric=RecordingScaler())
    cv=StratifiedKFold(3,shuffle=True,random_state=42)
    calibrated=CalibratedClassifierCV(model,method='sigmoid',cv=cv,ensemble=False).fit(X,y)
    from credit_default.data import CONTINUOUS
    expected=[X.iloc[tr][CONTINUOUS].mean().to_numpy() for tr,_ in cv.split(X,y)]+[X[CONTINUOUS].mean().to_numpy()]
    assert len(means)==4
    for exp in expected:assert any(np.allclose(exp,actual) for actual in means)
    assert np.allclose(calibrated.predict_proba(X).sum(axis=1),1)

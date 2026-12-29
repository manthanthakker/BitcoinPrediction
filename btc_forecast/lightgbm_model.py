"""LightGBM log-return and direction forecaster using the shared purged split."""
import numpy as np
from .boosted import fit_boosting
from .technical import TECHNICAL_FEATURES

def fit_lightgbm(dataset,as_of,horizon):
    from lightgbm import LGBMRegressor,LGBMClassifier
    common=dict(random_state=42,n_jobs=1,device_type="cpu",learning_rate=.05,
                verbosity=-1,deterministic=True,force_col_wise=True,
                importance_type="gain",subsample=.85,subsample_freq=1,colsample_bytree=.85)
    grid=[{"num_leaves":leaves,"n_estimators":trees,"min_child_samples":child}
          for leaves,trees,child in ((7,40,10),(15,70,15),(25,100,20))]
    return fit_boosting(dataset,as_of,horizon,"lightgbm",
                        lambda cfg:LGBMRegressor(objective="regression",**common,**cfg),
                        lambda cfg:LGBMClassifier(objective="binary",**common,**cfg),
                        grid,"lightgbm-4.6.0-research-v1")

def explain_lightgbm(fitted,row,top=8):
    """Gain and local TreeSHAP explanations in predicted log-return units."""
    import shap
    x=row.loc[:,TECHNICAL_FEATURES]
    if len(x)!=1: raise ValueError("Exactly one origin is required for explanation")
    gains=np.asarray(fitted.regressor.feature_importances_,dtype=float)
    total=float(gains.sum())
    gain={name:float(value/total if total else 0) for name,value in zip(TECHNICAL_FEATURES,gains)}
    explainer=shap.TreeExplainer(fitted.regressor)
    values=np.asarray(explainer.shap_values(x),dtype=float).reshape(-1)
    base=float(np.asarray(explainer.expected_value).reshape(-1)[0])
    prediction=float(fitted.regressor.predict(x)[0])
    if len(values)!=len(TECHNICAL_FEATURES) or not np.isfinite(values).all() or not np.isclose(base+values.sum(),prediction,atol=1e-5):
        raise ValueError("TreeSHAP decomposition failed")
    contributions=sorted(zip(TECHNICAL_FEATURES,values),key=lambda item:abs(item[1]),reverse=True)
    return {"gain_importance":dict(sorted(gain.items(),key=lambda item:item[1],reverse=True)[:top]),
            "shap_log_return_contributions":{name:float(value) for name,value in contributions[:top]},
            "shap_base_log_return":base,"shap_all_contributions_sum":float(values.sum()),
            "model_log_return":prediction,
            "notice":"Model association only; correlated indicators redistribute importance. Not causal or a trading rationale."}

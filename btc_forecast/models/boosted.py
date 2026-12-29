"""Purged chronological tuning and calibration for boosted tree models."""
from dataclasses import dataclass
import math
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error,brier_score_loss

LEVEL=.90

@dataclass(frozen=True)
class ChronologicalSplit:
    train: pd.DataFrame
    tune: pd.DataFrame
    fit: pd.DataFrame
    calibration: pd.DataFrame

def split_settled(labels, as_of, minimum=90):
    """Only labels settled by as_of; purge any labels crossing split boundaries."""
    eligible=labels[labels.target_date<=as_of].sort_index()
    if len(eligible)<minimum: raise ValueError(f"Need at least {minimum} settled historical observations")
    tune_start=eligible.index[int(len(eligible)*.60)]
    calibration_start=eligible.index[int(len(eligible)*.80)]
    train=eligible[(eligible.index<tune_start)&(eligible.target_date<tune_start)]
    tune=eligible[(eligible.index>=tune_start)&(eligible.index<calibration_start)&
                  (eligible.target_date<calibration_start)]
    fit=eligible[eligible.target_date<calibration_start]
    calibration=eligible[eligible.index>=calibration_start]
    if min(len(train),len(tune),len(calibration))<10:
        raise ValueError("Insufficient observations after horizon purge")
    return ChronologicalSplit(train,tune,fit,calibration)

class PriorClassifier:
    def fit(self,x,y):
        self.p=(float(np.sum(y))+1)/(len(y)+2)
        return self
    def predict_proba(self,x):
        return np.tile([1-self.p,self.p],(len(x),1))

def _fit_classifier(factory,config,x,y):
    return (PriorClassifier() if len(np.unique(y))<2 else factory(config)).fit(x,y)

def _probability(classifier,x):
    return np.clip(classifier.predict_proba(x)[:,1],1e-5,1-1e-5)

def _logit(p):
    return np.log(p/(1-p)).reshape(-1,1)

@dataclass
class FittedBoosting:
    name: str
    horizon: int
    version: str
    regressor: object
    classifier: object
    calibrator: object
    radius: float
    metadata: dict
    feature_names: tuple[str, ...]

    def predict(self,features,close):
        features=features.loc[:,self.feature_names]
        if not np.isfinite(features.to_numpy(dtype=float)).all():
            raise ValueError("Nonfinite model features")
        close=np.asarray(close,dtype=float)
        lr=np.asarray(self.regressor.predict(features),dtype=float)
        p=_probability(self.classifier,features)
        if self.calibrator is not None:
            p=self.calibrator.predict_proba(_logit(p))[:,1]
        forecasts=close*np.exp(lr)
        lower=close*np.exp(lr-self.radius)
        upper=close*np.exp(lr+self.radius)
        if not np.isfinite(np.c_[lr,p,forecasts,lower,upper]).all():
            raise ValueError("Nonfinite boosted forecast")
        return pd.DataFrame({"model":self.name,"model_version":self.version,
                             "horizon":self.horizon,"origin":features.index,
                             "target_date":features.index+pd.Timedelta(days=self.horizon),
                             "origin_close":close,"forecast":forecasts,"forecast_log_return":lr,
                             "probability_up":p,"lower":lower,"upper":upper,
                             "interval_level":LEVEL,"uncertainty_method":"held-out absolute log-return residual",
                             "probability_method":self.metadata["probability_method"]})

def fit_boosting(dataset,as_of,horizon,name,regression_factory,classification_factory,grid,version):
    """Tune on chronological validation; fit before an untouched calibration phase."""
    split=split_settled(dataset.labels,as_of)
    x=dataset.features
    names=dataset.feature_names
    if not names or len(set(names))!=len(names) or set(names)&set(dataset.labels.columns):
        raise ValueError("Invalid or leaking feature schema")
    def split_x(frame): return x.loc[frame.index,names]
    x_train,x_tune,x_fit,x_cal=map(split_x,(split.train,split.tune,split.fit,split.calibration))
    scores=[]
    for config in grid:
        reg=regression_factory(config).fit(x_train,split.train.target_log_return)
        cls=_fit_classifier(classification_factory,config,x_train,split.train.target_up)
        scores.append((mean_absolute_error(split.tune.target_log_return,reg.predict(x_tune)),
                       brier_score_loss(split.tune.target_up,_probability(cls,x_tune)),config))
    reg_config=min(scores,key=lambda s:s[0])[2];cls_config=min(scores,key=lambda s:s[1])[2]
    reg=regression_factory(reg_config).fit(x_fit,split.fit.target_log_return)
    cls=_fit_classifier(classification_factory,cls_config,x_fit,split.fit.target_up)
    raw=_probability(cls,x_cal)
    calibrator=None
    method="raw probability; calibration requires both classes"
    if len(np.unique(split.calibration.target_up))==2 and not isinstance(cls,PriorClassifier):
        calibrator=LogisticRegression(C=1,random_state=42).fit(_logit(raw),split.calibration.target_up)
        method="Platt logistic on chronological calibration observations"
    residual=np.abs(split.calibration.target_log_return-reg.predict(x_cal))
    radius=float(np.quantile(residual,LEVEL,method="higher"))
    metadata={"regression_config":reg_config,"classification_config":cls_config,
              "fit_cutoff":pd.Timestamp(as_of).isoformat(),"train_count":len(split.train),
              "tune_count":len(split.tune),"fit_count":len(split.fit),"calibration_count":len(split.calibration),
              "last_fit_target":split.fit.target_date.max().isoformat(),
              "first_calibration_origin":split.calibration.index.min().isoformat(),
              "last_calibration_target":split.calibration.target_date.max().isoformat(),
              "probability_method":method,"interval_radius_log_return":radius,"feature_names":list(names),
              "notice":"Empirical residual interval; no guaranteed coverage"}
    return FittedBoosting(name,horizon,version,reg,cls,calibrator,radius,metadata,names)

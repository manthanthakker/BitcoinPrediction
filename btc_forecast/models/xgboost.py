"""CPU-only XGBoost daily/weekly direction and return model."""
from .boosted import fit_boosting

def fit_xgboost(dataset,as_of,horizon,*,seed=42):
    from xgboost import XGBRegressor,XGBClassifier
    common=dict(random_state=seed,n_jobs=1,tree_method="hist",device="cpu",learning_rate=.05,subsample=.85,colsample_bytree=.85,verbosity=0)
    grid=[{"max_depth":depth,"n_estimators":n} for depth,n in ((2,40),(3,70),(4,100))]
    fitted=fit_boosting(dataset,as_of,horizon,"xgboost",
                        lambda cfg:XGBRegressor(objective="reg:squarederror",**common,**cfg),
                        lambda cfg:XGBClassifier(objective="binary:logistic",eval_metric="logloss",**common,**cfg),
                        grid,"xgboost-2.1.4-research-v1")
    fitted.metadata["seed"]=seed
    return fitted

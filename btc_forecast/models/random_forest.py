"""Random Forest one-day and frozen multi-horizon forecasters."""
from sklearn.ensemble import RandomForestRegressor
from ..dataset import FEATURES,make_dataset
from .boosted import fit_boosting

class RandomForest:
    name="random_forest"
    version="random-forest-v1"
    def __init__(self,seed=42):
        self.seed=seed
        self.version=f'random-forest-v1-seed{seed}'
    def forecast(self,history,features=None):
        data=features if features is not None else make_dataset(history)
        model=RandomForestRegressor(n_estimators=50,min_samples_leaf=3,
                                    random_state=self.seed,n_jobs=1)
        model.fit(data.rows[FEATURES],data.rows.target_return)
        forecast_return=float(model.predict(data.latest[FEATURES])[0])
        return float(history.Close.iloc[-1]*(1+forecast_return))

def fit_random_forest(ds,as_of,horizon):
    name="random_forest"
    from sklearn.ensemble import RandomForestRegressor,RandomForestClassifier
    grid=[{"max_depth":d,"n_estimators":n} for d,n in ((4,50),(8,100))]
    common=dict(random_state=42,n_jobs=1,min_samples_leaf=5)
    return fit_boosting(ds,as_of,horizon,name,lambda cfg:RandomForestRegressor(**common,**cfg),
                        lambda cfg:RandomForestClassifier(**common,**cfg),grid,"rf-research-frozen-v1")

"""Offline, config-driven research with aligned targets and immutable run artifacts."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tempfile
import os
from time import perf_counter

import numpy as np
import pandas as pd

from .data import validate_ohlcv
from .features import augment_dataset
from .registry import IDENTIFIER, FitContext, BuiltinAdapter, default_registries
from .technical import ResearchDataset, HORIZONS, make_research_dataset

DAY=pd.Timedelta(days=1)
SCHEMA_VERSION=1


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False,default=lambda x:x.isoformat()).encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _clip_dataset(ds,cutoff):
    features=ds.features.loc[:cutoff].copy()
    labels=ds.labels.loc[(ds.labels.index<=cutoff)&(ds.labels.target_date<=cutoff)].copy()
    return ResearchDataset(features,labels,ds.close.loc[features.index].copy())


def _normalize(rows,run_model,adapter_name,horizon,origins,close):
    rows=rows.copy().reset_index(drop=True)
    if len(rows)!=len(origins) or "forecast" not in rows or "model_version" not in rows:
        raise ValueError("Adapter must return one forecast and model version per origin")
    if "origin" in rows and not pd.DatetimeIndex(pd.to_datetime(rows.origin,utc=True,format="mixed")).equals(origins):
        raise ValueError("Misaligned prediction origins")
    dates=origins+horizon*DAY
    if "target_date" in rows and not pd.DatetimeIndex(pd.to_datetime(rows.target_date,utc=True,format="mixed")).equals(dates):
        raise ValueError("Misaligned prediction target dates")
    if rows.model_version.isna().any():
        raise ValueError("Missing model version")
    values=pd.to_numeric(rows.forecast,errors="raise").to_numpy()
    if not np.isfinite(values).all() or (values<=0).any():
        raise ValueError("Nonpositive or nonfinite forecast")
    rows["model"]=run_model;rows["adapter"]=adapter_name;rows["horizon"]=horizon
    rows["origin"]=origins;rows["target_date"]=dates
    rows["origin_close"]=close.to_numpy();rows["forecast_log_return"]=np.log(values/close.to_numpy())
    for field in ("probability_up","lower","upper","interval_level"):
        if field not in rows: rows[field]=np.nan
        rows[field]=pd.to_numeric(rows[field],errors="raise")
        if not np.isfinite(rows[field].dropna()).all():
            raise ValueError("Invalid optional forecast field")
    if not rows.probability_up.dropna().between(0,1).all():
        raise ValueError("Invalid probability")
    present=rows[["lower","upper","interval_level"]].notna()
    if not (present.all(axis=1)|~present.any(axis=1)).all():
        raise ValueError("Incomplete uncertainty interval")
    bounds=rows[present.all(axis=1)]
    if not ((bounds.lower>0)&(bounds.lower<=bounds.forecast)&(bounds.upper>=bounds.forecast)&
            (bounds.interval_level>0)&(bounds.interval_level<1)).all():
        raise ValueError("Invalid uncertainty interval")
    return rows


def _run_fit(adapter,spec,bars,ds,cutoff,h,origins):
    """Trusted built-ins have audited causal internal operations; plugins get clipped contexts."""
    start=perf_counter()
    opts=spec.get("options",{})
    if isinstance(adapter,BuiltinAdapter):
        fitted=adapter.fit_batch(FitContext(bars,ds,cutoff,h),opts)
        fit_time=perf_counter()-start;tick=perf_counter()
        raw=adapter.predict_batch(fitted,ds.features.loc[origins],ds.close.loc[origins])
    else:
        fitted=adapter.fit(FitContext(bars.loc[:cutoff].copy(),_clip_dataset(ds,cutoff),cutoff,h),opts)
        fit_time=perf_counter()-start;tick=perf_counter()
        parts=[]
        for origin in origins:
            # Prediction context never includes target labels, even if historical.
            history=ds.features.loc[:origin].copy()
            frame=ResearchDataset(history,ds.labels.iloc[0:0].copy(),ds.close.loc[history.index].copy())
            parts.append(adapter.predict(fitted,FitContext(bars.loc[:origin].copy(),frame,origin,h)))
        raw=pd.concat(parts,ignore_index=True)
    elapsed=perf_counter()-tick
    rows=_normalize(raw,spec["id"],spec["adapter"],h,origins,ds.close.loc[origins])
    rows["fit_cutoff"]=cutoff
    return rows,{"model":spec["id"],"adapter":spec["adapter"],"horizon":h,
                  "cutoff":cutoff.isoformat(),"fit_seconds":fit_time,"predict_seconds":elapsed,
                  "feature_names":list(ds.feature_names),"metadata":getattr(fitted,"metadata",{})}


def run_experiment(config,registries=None):
    registry=registries or default_registries()
    from importlib.metadata import version, PackageNotFoundError
    versions={}
    for package in ("numpy","pandas","scikit-learn","xgboost","lightgbm","statsmodels","tensorflow-cpu","arch","chronos-forecasting"):
        try: versions[package]=version(package)
        except PackageNotFoundError: versions[package]=None
    source_root=Path(__file__).parent
    code_hash=digest(b"".join(p.relative_to(source_root).as_posix().encode()+p.read_bytes() for p in sorted(source_root.rglob("*.py"))))
    name=config["experiment_id"]
    if not IDENTIFIER.fullmatch(name): raise ValueError("Invalid experiment id")
    data=config["data"]
    snapshot=registry.data.get(data["provider"])(data["options"])
    bars=validate_ohlcv(snapshot.bars)
    datasets=config.get("feature_sets",{"price":[]})
    specs=config["models"]
    if not specs or len({x["id"] for x in specs})!=len(specs):
        raise ValueError("Choose unique model ids")
    if any(not IDENTIFIER.fullmatch(x["id"]) for x in specs):
        raise ValueError("Invalid model id")
    horizons=config.get("horizons",[1,7])
    if not horizons or len(set(horizons))!=len(horizons) or any(h not in HORIZONS for h in horizons):
        raise ValueError("Invalid horizons")
    months=config.get("holdout_months",12)
    if not isinstance(months,int) or months<1: raise ValueError("Invalid holdout months")
    end=bars.index[-1];start=end+DAY-pd.DateOffset(months=months)
    dates=pd.date_range(start,end,freq="D",tz="UTC")
    refit=config.get("refit_every_days")
    if refit is not None and (not isinstance(refit,int) or refit<1): raise ValueError("Invalid refit interval")
    scorers=config.get("scorers",["forecast","paper"])
    if not scorers or len(set(scorers))!=len(scorers): raise ValueError("Choose unique scorers")
    groups={key:[registry.features.get(block["provider"])(block["options"]) for block in blocks]
            for key,blocks in datasets.items()}
    # No data-dependent variant exclusion: all variants must support exact same dates.
    predictions=[];metrics=[];paper=[];equity=[];training=[];prospective=[]
    for h in horizons:
        base=make_research_dataset(bars,h)
        origins=dates-h*DAY
        for spec in specs:
            feature_set=spec.get("features","price")
            if feature_set not in groups: raise ValueError("Unknown feature set")
            blocks=groups[feature_set]
            adapter=registry.models.get(spec["adapter"])
            if blocks and not adapter.accepts_external:
                raise ValueError(f"{spec['adapter']} does not consume external features")
            ds=augment_dataset(base,blocks) if blocks else base
            if not origins.isin(ds.labels.index).all():
                raise ValueError(f"Incomplete aligned targets for {spec['id']}; correct coverage")
            chunks=[]
            step=refit if refit is not None else len(origins)
            for offset in range(0,len(origins),step):
                batch=origins[offset:offset+step]
                rows,meta=_run_fit(adapter,spec,bars,ds,batch[0],h,batch)
                training.append(meta);chunks.append(rows)
            rows=pd.concat(chunks,ignore_index=True)
            labels=ds.labels.loc[origins]
            rows["actual"]=labels.target_close.to_numpy()
            rows["actual_log_return"]=labels.target_log_return.to_numpy()
            rows["realized_volatility"]=labels.realized_volatility.to_numpy()
            rows["data_name"]=data.get("name",data["provider"]);rows["feature_set"]=feature_set
            predictions.append(rows)
            context={"holdout_start":start,"horizon":h,"fee_bps":config.get("fee_bps",10.),
                     "slippage_bps":config.get("slippage_bps",5.)}
            for scorer in scorers:
                result=registry.scorers.get(scorer)(rows.copy(),bars.copy(),context.copy())
                common={"model":spec["id"],"horizon":h,"scorer":scorer,"feature_set":feature_set}
                if "metrics" in result: metrics.append({**result["metrics"],**common})
                if "paper" in result: paper.append({**result["paper"],**common})
                if "equity" in result: equity.append(result["equity"].assign(**common))
            if config.get("prospective",True):
                latest=bars.index[-1:]
                if not latest.isin(ds.features.index).all():
                    raise ValueError("No complete as-of feature row for prospective forecast")
                future,meta=_run_fit(adapter,spec,bars,ds,latest[0],h,latest)
                generated=datetime.now(timezone.utc).isoformat()
                prospective.append(future.assign(data_name=data.get("name",data["provider"]),feature_set=feature_set,
                    generated_at=generated,
                    target_status=np.where(future.target_date+DAY<=pd.Timestamp(generated),"already ended at generation","unsettled at generation")))
                training.append({**meta,"prospective":True})
    report={"schema_version":SCHEMA_VERSION,"experiment_id":name,"data_name":data.get("name",data["provider"]),
            "data":snapshot.provenance,"data_start":bars.index[0].isoformat(),"data_end":end.isoformat(),
            "bars_sha256":digest(bars.to_csv().encode()),"config_sha256":digest(canonical(config)),
            "holdout_target_start":start.isoformat(),"holdout_target_end":end.isoformat(),"holdout_days":len(dates),
            "horizons":horizons,"refit_every_days":refit,"code_sha256":code_hash,"package_versions":versions,
            "trusted_plugins":registry.trusted_plugins,"feature_provenance":{key:[b.provenance for b in blocks] for key,blocks in groups.items()},
            "notice":"Historical research and prospective estimates only, no trading or guaranteed returns."}
    return report,{"predictions":pd.concat(predictions,ignore_index=True),"metrics":metrics,"paper":paper,
                   "equity":pd.concat(equity,ignore_index=True) if equity else pd.DataFrame(),
                   "prospective":pd.concat(prospective,ignore_index=True) if prospective else pd.DataFrame(),
                   "training":training,"config":config}


def save_run(root,report,tables):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_id=f"{report['experiment_id']}-{stamp}-{report['config_sha256'][:8]}"
    manifest={**report,"run_id":run_id,"files":{}}
    with tempfile.TemporaryDirectory(dir=root,prefix=".staging-") as staging:
        stage=Path(staging)/run_id;stage.mkdir()
        for name,table in tables.items():
            path=stage/(name+(".csv" if isinstance(table,pd.DataFrame) else ".json"))
            raw=table.to_csv(index=False).encode() if isinstance(table,pd.DataFrame) else canonical(table)
            path.write_bytes(raw)
            manifest["files"][name]={"name":path.name,"sha256":digest(raw),"rows":len(table)}
        (stage/"manifest.json").write_bytes(canonical(manifest))
        target=root/run_id
        if target.exists(): raise ValueError("Run id already exists")
        os.rename(stage,target)
    return target


def read_run(directory):
    directory=Path(directory)
    manifest=json.loads((directory/"manifest.json").read_text())
    if manifest["schema_version"]!=SCHEMA_VERSION or manifest["run_id"]!=directory.name:
        raise ValueError("Incompatible artifact schema")
    tables={}
    for name,entry in manifest["files"].items():
        expected={name+".csv",name+".json"}
        if entry["name"] not in expected or not IDENTIFIER.fullmatch(name):
            raise ValueError("Unsafe artifact path")
        raw=(directory/entry["name"]).read_bytes()
        if digest(raw)!=entry["sha256"]: raise ValueError("Artifact checksum mismatch")
        if entry["name"].endswith(".json"):
            table=json.loads(raw)
        else:
            import io
            try: table=pd.read_csv(io.BytesIO(raw))
            except pd.errors.EmptyDataError: table=pd.DataFrame()
        if len(table)!=entry["rows"]: raise ValueError("Artifact row count mismatch")
        tables[name]=table
    return manifest,tables


def list_runs(root):
    root=Path(root)
    if not root.exists(): return []
    runs=[]
    for directory in sorted(root.iterdir(),reverse=True):
        if directory.is_dir() and not directory.name.startswith(".") and (directory/"manifest.json").exists():
            manifest,_=read_run(directory);runs.append(manifest)
    return runs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plugin",action="append",default=[],help="Explicitly trusted local Python module")
    sub=parser.add_subparsers(dest="command",required=True)
    sub.add_parser("list-plugins")
    launch=sub.add_parser("run")
    launch.add_argument("--config",required=True);launch.add_argument("--out",default="artifacts/experiments")
    listing=sub.add_parser("list-runs");listing.add_argument("--out",default="artifacts/experiments")
    args=parser.parse_args()
    registry=default_registries()
    for module in args.plugin: registry.load_trusted_module(module)
    if args.command=="list-plugins":
        print(json.dumps({name:getattr(registry,name).names() for name in ("data","features","models","scorers")},indent=2));return
    if args.command=="list-runs":
        print(json.dumps(list_runs(args.out),indent=2));return
    config=json.loads(Path(args.config).read_text())
    report,tables=run_experiment(config,registry)
    print(save_run(args.out,report,tables))


if __name__=="__main__": main()

"""Run the preregistered research protocol or issue/settle prospective receipts."""
import argparse
from pathlib import Path
import pandas as pd
from ..data import read_cache
from ..experiment import save_run,digest,canonical
from .protocol import load_protocol,protocol_hash
from .evaluate import retrospective,score
from .ledger import issue,settle,code_hash

def save_study(p,bars,cache,rows,tables,out,source,kind):
    rows=rows.copy()
    rows["family"]=rows.model
    rows["model"]=rows.model+"-s"+rows.seed.astype(str)
    rows["feature_set"]=rows.group
    start,end=rows.target_date.min(),rows.target_date.max()
    meta={"schema_version":1,"experiment_id":p["protocol_id"]+"-"+kind,"data_name":"BTC-USD",
          "data":{"provider":"csv","source":source,"sha256":digest(Path(cache).read_bytes())},
          "config_sha256":protocol_hash(p),"code_sha256":code_hash(),"holdout_target_start":start.isoformat(),
          "holdout_target_end":end.isoformat(),"holdout_days":int(rows.origin.nunique()),"study_kind":kind,
          "notice":("Prospective locally timestamped receipts; external timestamp witness not verified." if kind=="prospective"
                    else "Exploratory historical evaluation; reused data, not confirmatory."),
          "horizons":p["horizons"],"purpose":p["purpose"]}
    defaults={"predictions":rows,"prospective":pd.DataFrame(),"training":[],"config":p}
    return save_run(out,meta,{**defaults,**tables})

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["retrospective","issue","settle"])
    parser.add_argument("--protocol",default="examples/research_protocol.json")
    parser.add_argument("--cache",required=True);parser.add_argument("--source",required=True)
    parser.add_argument("--checkpoint",help="Path to pinned, hash-verified local Chronos-2-Synth")
    parser.add_argument("--private-root",default="artifacts/study/checkpoints")
    parser.add_argument("--ledger",default="artifacts/study/ledger")
    parser.add_argument("--out",default="artifacts/experiments")
    args=parser.parse_args();p=load_protocol(args.protocol);bars=read_cache(args.cache)
    if args.command=="issue":
        path,sha=issue(bars,p,args.checkpoint,args.private_root,args.ledger)
        print(path);print("Receipt SHA-256:",sha);return
    if args.command=="retrospective":
        rows,selected,sensitivity=retrospective(bars,p,args.checkpoint,args.private_root)
        tables=score(rows,bars,p);tables.update(selections=selected,sensitivity=sensitivity)
    else:
        rows,tables=settle(bars,p,args.ledger)
    output=save_study(p,bars,args.cache,rows,tables,args.out,args.source,"retrospective" if args.command=="retrospective" else "prospective")
    print(output);print(pd.DataFrame(tables["paired"]).to_string(index=False))

if __name__=="__main__":main()

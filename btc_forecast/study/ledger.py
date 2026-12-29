"""Append-only local prospective receipts. No historical backfill or trading."""
from pathlib import Path
from datetime import datetime,timezone
import json
import os
import pandas as pd
from ..experiment import canonical,digest
from .protocol import DAY,MODELS,Fold,day,protocol_hash
from .evaluate import forecast_fold,_batch,attach_actual,score

def code_hash():
    root=Path(__file__).resolve().parents[1]
    return digest(b"".join(p.relative_to(root).as_posix().encode()+p.read_bytes() for p in sorted(root.rglob("*.py"))))

def _now(): return pd.Timestamp(datetime.now(timezone.utc))

def _receipt_path(root,origin): return Path(root)/f"{origin.date()}.json"

def _origin_allowed(p,origin):
    start=day(p["prospective_origin_start"])
    return start<=origin<start+p["prospective_origins"]*DAY

def issue(bars,p,checkpoint,private_root,ledger,*,runner=forecast_fold,clock=_now):
    """Issue only for the most recent closed UTC day, never a missed historical date."""
    if p["purpose"]!="research": raise ValueError("Smoke protocol cannot issue prospective receipts")
    started=clock()
    origin=started.normalize()-DAY
    if not _origin_allowed(p,origin): raise ValueError("Outside prospective issuance window")
    path=_receipt_path(ledger,origin)
    if path.exists(): raise FileExistsError("Receipt already exists; no overwrite")
    bars=bars.loc[:origin]
    if bars.index[-1]!=origin: raise ValueError("Latest completed daily bar not available")
    fold=Fold(origin,origin,origin-DAY)
    rows=[]
    for h in p["horizons"]:
        for m in MODELS:
            rows.append(_batch(bars,fold,m,p["prospective_candidates"][m],h,p,checkpoint,private_root,runner))
    frame=pd.concat(rows,ignore_index=True)
    finished=clock()
    if finished<started or finished>=origin+(min(p["horizons"])+1)*DAY or finished.normalize()!=started.normalize():
        raise ValueError("Issuance too late; no historical backfill")
    payload={"schema":1,"protocol_sha256":protocol_hash(p),"code_sha256":code_hash(),
             "bars_sha256":digest(bars.to_csv().encode()),"origin":origin.isoformat(),
             "started_at":started.isoformat(),"issued_at":finished.isoformat(),
             "notice":"Locally timestamped receipt; independently timestamp its digest for external audit.",
             "predictions":json.loads(frame.to_json(orient="records",date_format="iso",double_precision=15))}
    wrapper={"payload":payload,"sha256":digest(canonical(payload))}
    path.parent.mkdir(parents=True,exist_ok=True)
    # Atomic exclusive creation via link; interrupted writes cannot masquerade as a valid receipt.
    import tempfile
    fd,name=tempfile.mkstemp(dir=path.parent,prefix=".receipt-")
    try:
        with os.fdopen(fd,"wb") as f:
            f.write(canonical(wrapper));f.flush();os.fsync(f.fileno())
        os.link(name,path)
    finally:
        os.unlink(name)
    return path,wrapper["sha256"]

def settle(bars,p,ledger,*,clock=_now):
    """Complete fixed cohort only; source revision or receipt mismatch stops evaluation."""
    if p["purpose"]!="research": raise ValueError("Smoke protocol cannot be scored prospectively")
    now=clock()
    origins=pd.date_range(day(p["prospective_origin_start"]),periods=p["prospective_origins"],freq="D")
    if now<origins[-1]+(max(p["horizons"])+1)*DAY: raise ValueError("Prospective test is not yet mature")
    records=[]
    for origin in origins:
        path=_receipt_path(ledger,origin)
        wrapper=json.loads(path.read_text());payload=wrapper["payload"]
        if wrapper["sha256"]!=digest(canonical(payload)) or payload["protocol_sha256"]!=protocol_hash(p):
            raise ValueError("Receipt/protocol hash mismatch")
        if payload["code_sha256"]!=code_hash(): raise ValueError("Frozen research implementation changed")
        if payload["bars_sha256"]!=digest(bars.loc[:origin].to_csv().encode()): raise ValueError("Historical source revised; preserve original snapshot and review")
        issued=pd.Timestamp(payload["issued_at"]);started=pd.Timestamp(payload["started_at"])
        if day(payload["origin"])!=origin or not origin+DAY<=started<=issued<origin+2*DAY:
            raise ValueError("Late or mismatched prospective receipt")
        frame=pd.DataFrame(payload["predictions"])
        if not pd.to_datetime(frame.origin,utc=True,format="mixed").eq(origin).all(): raise ValueError("Receipt origin mismatch")
        if any(set(g.group)!={p["prospective_candidates"][m]} for m,g in frame.groupby("model")):
            raise ValueError("Prospective configuration changed")
        if not pd.to_datetime(frame.fit_cutoff,utc=True,format="mixed").eq(origin-DAY).all():
            raise ValueError("Prospective fit cutoff changed")
        records.append(frame)
    rows=attach_actual(pd.concat(records,ignore_index=True),bars)
    return rows,score(rows,bars,p,confirmatory=True)

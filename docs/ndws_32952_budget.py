"""Preserve the AP-new selection at the last full epoch below 28,080 updates."""
from pathlib import Path
import time, json, shutil
import torch
from hashlib import sha256
import sys
p=Path(sys.argv[1])
out=Path("runs/ndws_32952_audit")
out.mkdir(exist_ok=True)
limit=30*(14979//16)
epoch=limit//(32952//16)
for i in range(480):
    try:
        ck=torch.load(p/"last.pt",map_location="cpu",weights_only=True)
    except (OSError,RuntimeError,EOFError):
        time.sleep(6)
        continue
    n=len(ck["history"])
    if n==epoch:
        best=p/"selected_by_ap_new"/"best.pt"
        raw=best.read_bytes()
        check=torch.load(p/"last.pt",map_location="cpu",weights_only=True)
        assert len(check["history"])==epoch
        assert ck["best_new_epoch"]==check["best_new_epoch"]
        (out/"budget_apnew.pt").write_bytes(raw)
        digest=sha256(raw).hexdigest()
        result=dict(limit=limit,epoch=epoch,updates=epoch*(32952//16),selected=ck["best_new_epoch"],sha256=digest)
        (out/"budget.json").write_text(json.dumps(result,indent=2))
        print(result)
        break
    if n>epoch:
        raise ValueError(n)
    del ck
    time.sleep(15)
else:
    raise TimeoutError("Training has not reached the planned epoch")

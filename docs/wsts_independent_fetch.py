"""Freeze unused original WSTS 2020 incidents before inference."""
from pathlib import Path
from itertools import groupby
import re
import json
import zipfile
import hashlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from .wsts_archive import RangeReader, interval_for, URL, selected_rasters
from .wsts_fetch_hours import session
from .wsts_wind_replication import read_wind

OUT = Path("runs/wsts_independent_2020")
DATA = Path("data/raw/wsts_independent_2020")
PLAN = OUT/"manifest.json"


def prior_ids():
    used = set()
    for root in ("data","runs","docs","results"):
        for p in Path(root).rglob("*"):
            if OUT in p.parents or DATA in p.parents or not p.is_file():
                continue
            used.update(re.findall(r"fire_[0-9]+",p.name))
            if p.suffix in (".json",".csv",".md",".txt",".py") and p.stat().st_size<50000000:
                used.update(re.findall(r"fire_[0-9]+",p.read_text(encoding="utf8",errors="ignore")))
    return used


def freeze():
    if PLAN.exists():
        return json.loads(PLAN.read_text())
    used = prior_ids()
    old = {p.stem[5:] for p in Path("data/raw").rglob("2020_fire_*.npz") if DATA not in p.parents}
    assert len(old)==72 and old<=used
    with session() as client, zipfile.ZipFile(RangeReader(client)) as archive:
        items = sorted((i for i in archive.infolist() if re.fullmatch(
            r"2020/fire_[0-9]+/[0-9-]+\.tif",i.filename)),key=lambda i:i.filename)
        groups = {k:interval_for(list(g)) for k,g in groupby(items,lambda i:i.filename.split("/")[1])}
        eligible = {k for k,v in groups.items() if v}
        assert old<=eligible
        tasks = {"2020_"+k:[i.filename for i in groups[k]] for k in sorted(eligible-used)}
        print(len(groups),len(eligible),len(eligible&used),len(tasks),
              sum(i.compress_size for k in eligible-used for i in groups[k])/1e9,"GB",flush=True)
        assert tasks
    plan = dict(url=URL,events=len(groups),eligible=len(eligible),excluded=sorted(eligible&used),
                prior_ids=sorted(used),tasks=tasks,models=["archive","13.3","14.1","14.4"],
                seeds=[[42,43,44],[45,46,47]],primary="mean of two group APs on all eligible pixels, >5 px, no previous four-day detection",
                budget="top 1% globally",bootstrap="paired incident resampling 2000, seed 42")
    OUT.mkdir(parents=True,exist_ok=True)
    PLAN.write_text(json.dumps(plan,indent=2))
    return plan


def fetch(batch):
    with session() as client:
        reader = RangeReader(client)
        with zipfile.ZipFile(reader) as archive:
            for key,paths in batch:
                path = DATA/(key+".npz")
                if path.exists():
                    continue
                frames = {}
                for item,raster in selected_rasters(reader,archive,[archive.getinfo(p) for p in paths]):
                    assert raster.count==23
                    raw = raster.read(23)
                    active = np.isfinite(raw)&(raw>0)
                    v = raw[active]
                    assert ((v==np.floor(v)) & (v<2400) & (v%100<60)).all()
                    frames[item.filename] = (active,np.where(active,raw,0).astype(np.int16),read_wind(raster)["wind"])
                fire,hour,wind = map(np.stack,zip(*(frames[p] for p in paths)))
                hour[:4] = hour[-1] = 0
                temp = path.with_suffix(".tmp.npz")
                np.savez_compressed(temp,dates=[Path(p).stem for p in paths],fire=fire,wind=wind,hhmm=hour)
                temp.replace(path)
                print(key,flush=True)


if __name__=="__main__":
    plan = freeze()
    print("manifest",hashlib.sha256(PLAN.read_bytes()).hexdigest(),flush=True)
    DATA.mkdir(exist_ok=True)
    tasks = [(k,v) for k,v in plan["tasks"].items() if not (DATA/(k+".npz")).exists()]
    if tasks:
        with ThreadPoolExecutor(5) as pool:
            list(pool.map(fetch,[tasks[i::5] for i in range(min(5,len(tasks)))]))

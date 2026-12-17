"""Expand both original training years by ten new events per stage."""
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
from pathlib import Path
import zipfile
import numpy as np
from .wsts_archive import ROOT, RangeReader, selected_rasters, interval_for
from .wsts_fetch_hours import CACHE, session, SOURCE_SETS, EXPANSION_SET, source_paths
from .wsts_wind_replication import read_wind

STAGES = [ROOT/"learning_curve"/f"v1_plus_{n}" for n in (20,40)]


def select(archive):
    used = {p.stem for spec in (*SOURCE_SETS,EXPANSION_SET) for p in source_paths(*spec)}
    assert len(used)==96
    rng = np.random.default_rng(2026)
    result = []
    for year in (2019,2021):
        items = sorted((i for i in archive.infolist() if i.filename.startswith(f"{year}/fire_")
                        and i.filename.endswith(".tif")),key=lambda i:i.filename)
        groups = [(key,interval_for(list(g))) for key,g in groupby(items,
                  lambda i:i.filename.rsplit("/",1)[0].replace("/","_"))]
        candidates = [(key,[i.filename for i in entries]) for key,entries in groups
                      if entries and key not in used]
        print(year,len(candidates),flush=True)
        for j,i in enumerate(rng.permutation(len(candidates))[:20]):
            key,paths = candidates[i]
            result.append((STAGES[j//10]/(key+".npz"),paths))
    assert len(result)==40
    return result


def fetch(tasks):
    with session() as client:
        reader = RangeReader(client)
        with zipfile.ZipFile(reader) as archive:
            for path,paths in tasks:
                cache = CACHE/path.name
                if path.exists() and cache.exists():
                    continue
                frames = {}
                for item,raster in selected_rasters(reader,archive,[archive.getinfo(p) for p in paths]):
                    assert raster.count==23
                    raw = raster.read(23)
                    active = np.isfinite(raw)&(raw>0)
                    v = raw[active]
                    assert ((v==np.floor(v)) & (v<2400) & (v%100<60)).all()
                    frames[item.filename] = (active,np.where(active,raw,0).astype(np.int16),
                                             read_wind(raster)["wind"],int((raw==0).sum()))
                fire,hour,wind,zeros = map(np.stack,zip(*(frames[p] for p in paths)))
                dates = [Path(p).stem for p in paths]
                hour[:4] = hour[-1] = 0
                for target,fields in [(cache,dict(hhmm=hour,zeros=zeros[4:-1].sum())),
                                      (path,dict(fire=fire,wind=wind))]:
                    temp = target.with_suffix(".tmp.npz")
                    np.savez_compressed(temp,dates=dates,**fields)
                    temp.replace(target)
                print(path.stem,flush=True)


if __name__=="__main__":
    with session() as client, zipfile.ZipFile(RangeReader(client)) as archive:
        tasks = select(archive)
    CACHE.mkdir(exist_ok=True)
    for folder in STAGES:
        folder.mkdir(exist_ok=True,parents=True)
        batch = [t for t in tasks if t[0].parent==folder]
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(fetch,[batch[i::6] for i in range(6)]))
        print(folder,"ready",flush=True)

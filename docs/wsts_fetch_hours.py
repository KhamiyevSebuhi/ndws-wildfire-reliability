"""Recover band 23 on input days only, cross-checking against cached event detections."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import zipfile
import numpy as np
from .wsts_archive import ARCHIVE_SIZE, URL, ROOT, RangeReader, selected_rasters
from .wsts_plus_external import ARCHIVE_SIZE as PLUS_SIZE, URL as PLUS_URL, session, DATA
from .wsts_wind_transfer import SOURCE_SETS, EXPANSION_SET, VALIDATION, source_paths
from .wsts_land_cover_confirmation import verify_sample

CACHE = ROOT / "input_hhmm"


def recover(paths, plus):
    url, size, prefix = (PLUS_URL, PLUS_SIZE, "WSTSPlus/") if plus else (URL, ARCHIVE_SIZE, "")
    with session() as client:
        reader = RangeReader(client,url=url,size=size)
        with zipfile.ZipFile(reader) as archive:
            for path in paths:
                with np.load(path) as event:
                    dates,fire = event["dates"],event["fire"]
                year,name = path.stem.split("_",1)
                entries = {f"{prefix}{year}/{name}/{dates[t]}.tif":t for t in range(4,len(fire)-1) if fire[t].any()}
                hhmm = np.zeros_like(fire,dtype=np.int16)
                zeros = 0
                for item,src in selected_rasters(reader,archive,[archive.getinfo(k) for k in entries]):
                    t = entries[item.filename]
                    raw = src.read(23)
                    assert src.count==23 and src.descriptions[22] in (None,"active fire")
                    assert np.array_equal(np.isfinite(raw)&(raw>0),fire[t])
                    v = raw[fire[t]]
                    if not ((v==np.floor(v)) & (v<2400) & (v%100<60)).all():
                        raise ValueError((path.name,np.unique(v)[:50]))
                    zeros += int((raw==0).sum())
                    hhmm[t][fire[t]] = v
                out = CACHE/path.name
                with out.with_suffix(".tmp").open("wb") as f:
                    np.savez_compressed(f,hhmm=hhmm,dates=dates,zeros=zeros)
                out.with_suffix(".tmp").replace(out)
                print(path.stem,len(entries),np.unique(hhmm)[1:6],zeros,flush=True)


if __name__=="__main__":
    CACHE.mkdir(exist_ok=True)
    original = [p for spec in (*SOURCE_SETS,EXPANSION_SET,VALIDATION) for p in source_paths(*spec)]
    plus = verify_sample()[1]+[p for year,d in [(2016,"wsts_plus_2016_wind"),(2022,DATA.name),
        (2023,"wsts_plus_2023_wind")] for p in sorted((ROOT.parent/d).glob(f"{year}_fire_*.npz"))]
    with ThreadPoolExecutor(max_workers=12) as pool:
        jobs = []
        for group,flag in [(original,False),(plus,True)]:
            todo = [p for p in group if not (CACHE/p.name).exists()]
            print("Events",len(group),"missing",len(todo),flush=True)
            jobs.extend(pool.submit(recover,todo[i::6],flag) for i in range(min(6,len(todo))))
        for job in jobs:
            job.result()

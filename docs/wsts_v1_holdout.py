"""Preselect 24 disjoint 2022 events with the existing WSTS+ sampling rule."""
import json
import numpy as np
from .wsts_plus_external import DATA, fetch
from .wsts_wind_replication import read_wind
from .wsts_fetch_hours import CACHE

FRESH = DATA.with_name("wsts_plus_2022_v1")


def extra(raster):
    v = raster.read(23)
    active = np.isfinite(v) & (v>0)
    if not ((v[active] <= 23) & (v[active] == np.floor(v[active]))).all():
        raise ValueError("Unrecognized hour encoding")
    return dict(**read_wind(raster),hhmm=np.where(active,v,0).astype(np.int16))


def verify():
    original = set(json.loads((DATA/"manifest.json").read_text())["sample"])
    manifest = json.loads((FRESH/"manifest.json").read_text())
    selected = set(manifest["sample"])
    assert len(original)==len(selected)==24 and not selected.intersection(original)
    assert set(manifest["excluded"])==original and manifest["year"]==2022
    assert {p.stem for p in FRESH.glob("2022_fire_*.npz")}=={"2022_"+s for s in selected}
    return manifest


if __name__=="__main__":
    original = set(json.loads((DATA/"manifest.json").read_text())["sample"])
    fetch(year=2022,data_dir=FRESH,excluded=original,sample_size=24,read_extra=extra)
    verify()
    CACHE.mkdir(exist_ok=True)
    for p in FRESH.glob("2022_fire_*.npz"):
        with np.load(p) as event:
            hours = event["hhmm"]
            assert np.array_equal(hours>0,event["fire"])
            hours[:4] = 0
            hours[-1] = 0
            np.savez_compressed(CACHE/p.name,hhmm=hours,dates=event["dates"])

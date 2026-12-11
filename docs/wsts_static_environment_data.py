"""Extract aligned terrain and annual MODIS land cover for the fixed WSTS samples."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import zipfile

import numpy as np

from .wsts_archive import ARCHIVE_SIZE, ROOT, URL, RangeReader, selected_rasters, terrain_features
from .wsts_plus_external import ARCHIVE_SIZE as PLUS_SIZE, URL as PLUS_URL, session
from .wsts_wind_transfer import EXPANSION_SET, SOURCE_SETS, source_paths


DATA = Path("data/raw/wsts_static_environment")
TERRAIN_CHANNELS = 5
COVER_CLASSES = tuple(range(1, 18))
BANDS = {"slope": 13, "aspect": 14, "elevation": 15, "LC_Type1": 17, "active fire": 23}
WORKERS = 6


def extract_group(paths, *, plus):
    url, size, prefix = (PLUS_URL, PLUS_SIZE, "WSTSPlus/") if plus else (URL, ARCHIVE_SIZE, "")
    with session() as client:
        reader = RangeReader(client, url=url, size=size)
        with zipfile.ZipFile(reader) as archive:
            for path in paths:
                out = DATA / path.name
                if out.is_file():
                    continue
                with np.load(path) as event:
                    day, fire = event["dates"][0], event["fire"][0]
                year, name = path.stem.split("_", 1)
                entry = archive.getinfo(f"{prefix}{year}/{name}/{day}.tif")
                for item, raster in selected_rasters(reader, archive, [entry]):
                    if raster.count != 23 or any(raster.descriptions[i - 1] not in (None, name)
                                                for name, i in BANDS.items()):
                        raise ValueError(f"Unexpected band layout in {item.filename}.")
                    active = raster.read(BANDS["active fire"])
                    if not np.array_equal(np.isfinite(active) & (active > 0), fire):
                        raise ValueError(f"Fire grid differs in {item.filename}.")
                    elevation, slope, aspect, cover = raster.read(
                        [BANDS[k] for k in ("elevation", "slope", "aspect", "LC_Type1")],
                        out_dtype="float32", masked=True,
                    ).filled(np.nan)
                    terrain = terrain_features(elevation, slope, aspect)
                    known = np.isin(cover, COVER_CLASSES)
                    if not known.any() or not terrain[-1].any():
                        raise ValueError(f"No valid terrain or cover in {item.filename}.")
                    cover = np.where(known, cover, 0).astype(np.uint8)
                temp = out.with_suffix(".tmp")
                with temp.open("wb") as file:
                    np.savez_compressed(file, terrain=terrain, cover=cover, day=day)
                temp.replace(out)
                print(f"{path.stem}: terrain {terrain[-1].mean():.1%}, cover {known.mean():.1%}", flush=True)


def fetch():
    original = [path for source in (*SOURCE_SETS, EXPANSION_SET, (ROOT, (2018,), 12))
                for path in source_paths(*source)]
    external = [path for year in (2016, 2022, 2023)
                for path in source_paths(Path(f"data/raw/wsts_plus_{year}{'_wind' if year != 2022 else ''}"),
                                         (year,), 24)]
    paths = original + external
    if len({p.name for p in paths}) != len(paths):
        raise ValueError("The selected event files contain duplicate names.")
    DATA.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for plus, group in ((False, original), (True, external)):
            missing = [p for p in group if not (DATA / p.name).is_file()]
            if missing:
                jobs = [pool.submit(extract_group, missing[i::WORKERS], plus=plus)
                        for i in range(min(len(missing), WORKERS))]
                for job in jobs:
                    job.result()
    if any(not (DATA / p.name).is_file() for p in paths):
        raise ValueError("The static environment cache is incomplete.")


if __name__ == "__main__":
    fetch()

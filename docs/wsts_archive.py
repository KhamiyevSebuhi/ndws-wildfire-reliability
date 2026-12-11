"""Read selected records from the public WildfireSpreadTS ZIP via HTTP ranges."""

import io
from itertools import groupby
from datetime import date
from pathlib import Path
import re
import sys
import zipfile

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry


URL = "https://zenodo.org/records/8006177/files/WildfireSpreadTS.zip?download=1"
ARCHIVE_SIZE = 48_359_369_821
ROOT = Path("data/raw/wsts_pilot")
VEGETATION = ROOT / "daily_vegetation"
TERRAIN = ROOT / "terrain"
TEST_EVENTS = 24
EXTRA_TEST = ROOT / "test_2020_extra"
CONFIRM_TEST = ROOT / "test_2020_confirmation"
CURVE_48 = ROOT / "learning_curve" / "additional_48"
CURVE_96 = ROOT / "learning_curve" / "additional_96"


class RangeReader(io.RawIOBase):
    def __init__(self, session, *, url=URL, size=ARCHIVE_SIZE):
        self.session = session
        self.url = url
        self.size = size
        self.position = 0
        self.cache = (0, b"")

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        self.position = base + offset
        if self.position < 0:
            raise ValueError("Seek before the start of the archive.")
        return self.position

    def read(self, size=-1):
        start = self.position
        end = self.size if size < 0 else min(start + size, self.size)
        if end <= start:
            return b""
        if end - start > 64 * 1024**2:
            raise ValueError("Requested range exceeds 64 MiB.")
        cached_offset, cached = self.cache
        if not (cached_offset <= start and end <= cached_offset + len(cached)):
            self.prefetch(start, max(end, min(start + 256 * 1024, self.size)))
            cached_offset, cached = self.cache
        self.position = end
        return cached[start - cached_offset:end - cached_offset]

    def prefetch(self, start, end):
        if not 0 <= start < end <= self.size or end - start > 64 * 1024**2:
            raise ValueError("Invalid or oversized archive range.")
        with self.session.get(self.url, headers={"Range": f"bytes={start}-{end - 1}"},
                              timeout=(15, 90), stream=True) as response:
            if (response.status_code != 206
                    or response.headers.get("Content-Range") != f"bytes {start}-{end - 1}/{self.size}"):
                raise RuntimeError(f"Zenodo returned an unexpected range response (HTTP {response.status_code}).")
            content = response.content
            if len(content) != end - start:
                raise RuntimeError("Zenodo returned an incomplete range.")
        self.cache = start, content


def interval_for(entries):
    dates = np.array([date.fromisoformat(Path(item.filename).stem).toordinal() for item in entries])
    starts = [i for i in range(len(entries) - 13) if dates[i + 13] - dates[i] == 13]
    if not starts:
        return []
    middle = min(starts, key=lambda i: abs(i + 6.5 - (len(entries) - 1) / 2))
    return entries[middle:middle + 14]


def selected_rasters(reader, archive, entries):
    from rasterio.io import MemoryFile

    values = sorted(entries, key=lambda item: item.header_offset)
    reference = None
    for position, item in enumerate(values):
        start = item.header_offset
        end = min(reader.size, start + item.compress_size + 1024)
        cached_offset, cached = reader.cache
        if not (cached_offset <= start and end <= cached_offset + len(cached)):
            for following in values[position + 1:]:
                following_end = min(reader.size, following.header_offset + following.compress_size + 1024)
                if following_end - start > 32 * 1024**2:
                    break
                end = following_end
            reader.prefetch(start, end)
        with MemoryFile(archive.read(item)) as memory, memory.open() as raster:
            grid = (raster.crs, raster.transform, raster.shape)
            if reference is not None and grid != reference:
                raise ValueError(f"Misaligned observation: {item.filename}")
            reference = grid
            yield item, raster


def extract(reader, archive, years, events_per_year, *, destination=ROOT, offset=0):
    rasters = sorted((item for item in archive.infolist() if re.fullmatch(
        r"(2018|2019|2020|2021)/fire_[0-9]+/[0-9-]+\.tif", item.filename)), key=lambda item: item.filename)
    groups = [(name, interval_for(list(items))) for name, items in
              groupby(rasters, key=lambda item: str(Path(item.filename).parent).replace("\\", "/"))]
    rng = np.random.default_rng(2026)
    for year in years:
        candidates = [(name, entries) for name, entries in groups if name.startswith(f"{year}/") and entries]
        if len(candidates) < offset + events_per_year:
            raise ValueError(f"Not enough eligible events for {year}.")
        for index in rng.permutation(len(candidates))[offset:offset + events_per_year]:
            name, entries = candidates[index]
            output = destination / f"{name.replace('/', '_')}.npz"
            if output.exists():
                continue
            grids = {}
            for item, raster in selected_rasters(reader, archive, entries):
                fire = raster.read(raster.count)
                grids[item.filename] = np.isfinite(fire) & (fire > 0)
            temp = output.with_suffix(".tmp")
            with temp.open("wb") as file:
                np.savez_compressed(file, fire=np.stack([grids[item.filename] for item in entries]),
                                    dates=[Path(item.filename).stem for item in entries])
            temp.replace(output)
            print(f"{name}: {len(entries)} days, {sum(mask.sum() for mask in grids.values()):,} detections", flush=True)


def vegetation_indices(red, nir):
    valid = ((red >= 0) & (red <= 1.6) & (nir >= 0) & (nir <= 1.6) & (nir + red > 0))
    denominator = np.where(valid, nir + red, 1)
    ndvi = np.divide(nir - red, denominator, out=np.zeros_like(red), where=valid)
    evi2 = np.divide(2.5 * (nir - red), 1 + nir + 2.4 * red,
                     out=np.zeros_like(red), where=valid)
    return np.stack((ndvi, evi2, valid.astype(np.float32)))


def extract_daily_vegetation(reader, archive):
    paths = [path for year in (2019, 2021, 2018) for path in sorted(ROOT.glob(f"{year}_fire_*.npz"))]
    extract_vegetation_paths(reader, archive, paths)


def vegetation_change(current, earlier):
    """Return current minus earlier index values, with a joint validity channel."""
    valid = (current[2] > 0) & (earlier[2] > 0)
    return np.concatenate((np.where(valid, current[:2] - earlier[:2], 0), valid[None]), axis=0)


def vegetation_daywise(history):
    """Encode the four adjacent changes in chronological order."""
    if len(history) != 5:
        raise ValueError("Four daily changes require five observations.")
    return np.concatenate([vegetation_change(current, earlier)
                           for earlier, current in zip(history[:-1], history[1:], strict=True)], axis=0)


def extract_vegetation_paths(reader, archive, paths, *, prefix="", destination=VEGETATION, lag=0, fill_history=False):
    if lag < 0 or lag > 4 or ((lag or fill_history) and destination == VEGETATION) or (lag and fill_history):
        raise ValueError("Use a separate destination for vegetation changes up to four days.")
    bands = {"I2": 2, "I1": 3, "active fire": 23}
    destination.mkdir(parents=True, exist_ok=True)
    for event_path in paths:
        output = destination / event_path.name
        if output.is_file():
            continue
        with np.load(event_path) as event:
            dates, fire = event["dates"], event["fire"]
        witnesses = [i for i in range(4, len(dates) - 1) if fire[i].any()]
        year, event_name = event_path.stem.split("_", 1)
        shape = (len(dates), 3, *fire.shape[-2:])
        if lag or fill_history:
            with np.load(VEGETATION / event_path.name) as cached:
                if not np.array_equal(dates, cached["dates"]):
                    raise ValueError(f"Daily vegetation dates differ in {event_path.name}.")
                features = cached["vegetation"]
            if features.shape != shape:
                raise ValueError(f"Daily vegetation grid differs in {event_path.name}.")
            offsets = range(1, 5) if fill_history else (lag,)
            needed = sorted({i - offset for i in witnesses for offset in offsets}.difference(witnesses))
        else:
            needed = witnesses
            features = np.zeros(shape, dtype=np.float32)
        entries = {f"{prefix}{year}/{event_name}/{dates[i]}.tif": i for i in needed}
        for item, raster in selected_rasters(reader, archive, [archive.getinfo(key) for key in entries]):
            index = entries[item.filename]
            if raster.count != 23 or any(raster.descriptions[i - 1] not in (None, name) for name, i in bands.items()):
                raise ValueError(f"Unexpected band layout in {item.filename}.")
            active = raster.read(bands["active fire"])
            if not np.array_equal(np.isfinite(active) & (active > 0), fire[index]):
                raise ValueError(f"Fire-mask alignment check failed for {item.filename}.")
            red, nir = raster.read([bands["I1"], bands["I2"]], out_dtype="float32", masked=True).filled(np.nan)
            features[index] = vegetation_indices(red * 0.0001, nir * 0.0001)
        if lag:
            changes = np.zeros_like(features)
            for i in witnesses:
                changes[i] = vegetation_change(features[i], features[i - lag])
            features = changes
        with output.with_suffix(".tmp").open("wb") as file:
            np.savez_compressed(file, vegetation=features, dates=dates)
        output.with_suffix(".tmp").replace(output)
        coverage = features[witnesses, 2].mean() if witnesses else 0
        print(f"{event_path.stem}: {len(witnesses)} days, {coverage:.1%} valid reflectance", flush=True)


def terrain_features(elevation, slope, aspect):
    valid = (np.isfinite(elevation) & np.isfinite(slope) & (slope >= 0) & (slope <= 90)
             & np.isfinite(aspect) & (aspect >= 0) & (aspect <= 360))
    oriented = valid & (slope > 0)
    radians = np.deg2rad(np.where(oriented, aspect, 0))
    return np.stack((np.where(valid, elevation / 2000, 0), np.where(valid, slope / 45, 0),
                     np.sin(radians), np.where(oriented, np.cos(radians), 0),
                     valid.astype(np.float32))).astype(np.float32)


def extract_terrain(reader, archive):
    TERRAIN.mkdir(parents=True, exist_ok=True)
    for year in (2019, 2021, 2018):
        for event_path in sorted(ROOT.glob(f"{year}_fire_*.npz")):
            output = TERRAIN / event_path.name
            if output.is_file():
                continue
            with np.load(event_path) as event:
                day = str(event["dates"][0])
                fire = event["fire"][0]
            event_name = event_path.stem.split("_", 1)[1]
            entry = archive.getinfo(f"{year}/{event_name}/{day}.tif")
            for item, raster in selected_rasters(reader, archive, [entry]):
                band = {name: i for i, name in enumerate(raster.descriptions, 1)}
                active = raster.read(band["active fire"])
                if not np.array_equal(np.isfinite(active) & (active > 0), fire):
                    raise ValueError(f"Fire-mask alignment check failed for {item.filename}.")
                elevation, slope, aspect = raster.read(
                    [band["elevation"], band["slope"], band["aspect"]],
                    out_dtype="float32", masked=True,
                ).filled(np.nan)
                fields = terrain_features(elevation, slope, aspect)
                temp = output.with_suffix(".tmp")
                with temp.open("wb") as file:
                    np.savez_compressed(file, terrain=fields, first_date=day,
                                        crs=raster.crs.to_string(), transform=tuple(raster.transform)[:6])
                temp.replace(output)
            print(f"{event_path.stem}: {fields[4].mean():.1%} valid terrain", flush=True)


def main():
    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=Retry(
            total=3, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504))))
        reader = RangeReader(session)
        with zipfile.ZipFile(reader) as archive:
            if "--fetch-learning-curve" in sys.argv:
                CURVE_48.mkdir(parents=True, exist_ok=True)
                extract(reader, archive, (2019, 2021), 12, destination=CURVE_48, offset=12)
                CURVE_96.mkdir(parents=True, exist_ok=True)
                extract(reader, archive, (2019, 2021), 24, destination=CURVE_96, offset=24)
            elif "--fetch-test-confirmation" in sys.argv:
                CONFIRM_TEST.mkdir(parents=True, exist_ok=True)
                extract(reader, archive, (2020,), TEST_EVENTS, destination=CONFIRM_TEST, offset=2 * TEST_EVENTS)
            elif "--fetch-test-extra" in sys.argv:
                EXTRA_TEST.mkdir(parents=True, exist_ok=True)
                extract(reader, archive, (2020,), TEST_EVENTS, destination=EXTRA_TEST, offset=TEST_EVENTS)
            elif "--fetch-terrain" in sys.argv:
                extract_terrain(reader, archive)
            elif "--fetch-vegetation" in sys.argv:
                extract_daily_vegetation(reader, archive)
            elif "--fetch-test" in sys.argv:
                ROOT.mkdir(parents=True, exist_ok=True)
                extract(reader, archive, (2020,), TEST_EVENTS)
            elif "--fetch" in sys.argv:
                ROOT.mkdir(parents=True, exist_ok=True)
                extract(reader, archive, (2019, 2021, 2018), 12)
            else:
                rasters = [item for item in archive.infolist() if item.filename.endswith(".tif")]
                print(f"{len(rasters):,} raster files")
                for item in rasters[:12]:
                    print(item.filename, item.file_size, item.header_offset)


if __name__ == "__main__":
    main()

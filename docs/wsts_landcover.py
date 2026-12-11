"""Fetch static NLCD 2011 coverage on the existing WildfireSpreadTS pilot grids."""

from pathlib import Path

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry


ROOT = Path("data/raw/wsts_pilot")
LANDCOVER = ROOT / "landcover"
CLASSES = (11, 12, 21, 22, 23, 24, 31, 41, 42, 43, 51, 52, 71, 72, 73, 74, 81, 82, 90, 95)
URL = "https://www.mrlc.gov/geoserver/mrlc_display/NLCD_2011_Land_Cover_L48/wcs"


def one_hot_landcover(classes):
    one_hot = np.asarray(CLASSES, dtype=np.uint8)[:, None, None] == classes
    return np.concatenate((one_hot, one_hot.any(axis=0, keepdims=True)), axis=0).astype(np.float32)


def aligned_crop(session, shape, transform, crs):
    from rasterio.io import MemoryFile
    from rasterio.transform import array_bounds
    from rasterio.warp import Resampling, reproject, transform_bounds

    height, width = shape
    west, south, east, north = transform_bounds(crs, "EPSG:3857", *array_bounds(height, width, transform))
    bbox = (west - 600, south - 600, east + 600, north + 600)
    params = {
        "service": "WCS", "version": "1.0.0", "request": "GetCoverage",
        "coverage": "mrlc_display:NLCD_2011_Land_Cover_L48", "format": "GeoTIFF",
        "bbox": ",".join(map(str, bbox)), "crs": "EPSG:3857", "width": width * 2, "height": height * 2,
    }
    response = session.get(URL, params=params, timeout=(15, 60))
    response.raise_for_status()
    if "tiff" not in response.headers.get("Content-Type", "").lower():
        raise ValueError(f"Expected raw NLCD GeoTIFF, got {response.headers.get('Content-Type')}.")
    with MemoryFile(response.content) as memory, memory.open() as raster:
        if raster.count != 1 or raster.crs is None:
            raise ValueError("NLCD response must have one georeferenced classification band.")
        labels = raster.read(1)
        known = np.isin(labels, (0, 255, *CLASSES))
        if not known.all():
            raise ValueError(f"Invalid NLCD codes: {np.unique(labels[~known]).tolist()}.")
        if not np.isin(labels, CLASSES).any():
            raise ValueError("No NLCD classes were returned for this event.")
        destination = np.zeros(shape, dtype=np.uint8)
        reproject(labels, destination, src_transform=raster.transform, src_crs=raster.crs,
                  src_nodata=raster.nodata, dst_transform=transform, dst_crs=crs, dst_nodata=0,
                  resampling=Resampling.nearest)
    return destination


def main():
    from rasterio.transform import Affine

    paths = sorted(path for year in (2019, 2021, 2018)
                   for path in (ROOT / "terrain").glob(f"{year}_fire_*.npz"))
    if len(paths) != 36:
        raise ValueError(f"Expected 36 grids, found {len(paths)}.")
    LANDCOVER.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=Retry(
            total=3, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504))))
        for path in paths:
            output = LANDCOVER / path.name
            if output.is_file():
                continue
            with np.load(path) as grid:
                metadata = {key: grid[key] for key in ("first_date", "transform", "crs")}
                shape = grid["terrain"].shape[-2:]
            classes = aligned_crop(session, shape, Affine(*metadata["transform"]), metadata["crs"].item())
            coverage = np.isin(classes, CLASSES).mean()
            temporary = output.with_suffix(".tmp")
            with temporary.open("wb") as file:
                np.savez_compressed(file, landcover=classes, **metadata)
            temporary.replace(output)
            print(f"{path.stem}: {coverage:.1%} NLCD coverage", flush=True)


if __name__ == "__main__":
    main()

"""Downloader logic tested offline with a local fake zip (file:// URL)."""

import zipfile

import numpy as np
import pytest

from src import download_data
from src.fake_data import fake_example
from src.tfrecord_io import write_examples


def test_download_and_extract(tmp_path, monkeypatch):
    rec = tmp_path / "next_day_wildfire_spread_eval_00.tfrecord"
    write_examples(rec, [fake_example(np.random.default_rng(0))])
    zpath = tmp_path / "src.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        z.write(rec, rec.name)
    monkeypatch.setattr(download_data, "URL", zpath.as_uri())
    monkeypatch.setattr(download_data, "credentials", lambda: None)
    out = tmp_path / "raw"
    download_data.main(["--out", str(out)])
    assert (out / rec.name).read_bytes() == rec.read_bytes()
    assert not (out / "ndws.zip").exists()
    download_data.main(["--out", str(out)])  # second run: files exist -> nothing to do


def test_rejects_zip_slip(tmp_path):
    zpath = tmp_path / "evil.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        z.writestr("../outside.txt", "x")
    with pytest.raises(ValueError):
        download_data.safe_extract(zpath, tmp_path / "raw")
    assert not (tmp_path / "outside.txt").exists()

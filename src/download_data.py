"""Download the NDWS TFRecords from Kaggle into data/raw/ (no extra packages needed).

    python -m src.download_data

The dataset is public and currently downloads without login (~2.2 GB zip, 19 TFRecord files).
If Kaggle starts asking for a login (HTTP 401/403), create an API token at
https://www.kaggle.com/settings -> "Create New Token" and save it as ~/.kaggle/kaggle.json
(Windows: C:\\Users\\<you>\\.kaggle\\kaggle.json) or set KAGGLE_USERNAME / KAGGLE_KEY.
Never commit the token.
"""

import argparse
import base64
import hashlib
import json
import os
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

DATASET = "fantineh/next-day-wildfire-spread"
URL = f"https://www.kaggle.com/api/v1/datasets/download/{DATASET}"
TRAIN_VAL_VERSION = 2


def credentials():
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return os.environ["KAGGLE_USERNAME"], os.environ["KAGGLE_KEY"]
    path = Path(os.environ.get("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle")) / "kaggle.json"
    if path.exists():
        d = json.loads(path.read_text())
        return d["username"], d["key"]
    return None


def download(url, dest, creds):
    req = urllib.request.Request(url, headers={"User-Agent": "ndws-course-project"})
    if creds:
        token = base64.b64encode(f"{creds[0]}:{creds[1]}".encode()).decode()
        req.add_header("Authorization", f"Basic {token}")
    with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total and (done == total or done % (64 << 20) == 0):
                print(f"\r  {done / 2**20:,.0f} / {total / 2**20:,.0f} MB", end="", flush=True)
    print()


def safe_extract(zip_path, out_dir, *, train_val_only=False):
    out_dir = out_dir.resolve()
    with zipfile.ZipFile(zip_path) as z:
        members = z.infolist()
        if train_val_only:
            members = [m for m in members if not m.is_dir() and
                       Path(m.filename).name.startswith(("next_day_wildfire_spread_train_",
                                                         "next_day_wildfire_spread_eval_")) and
                       ".tfrecord" in Path(m.filename).name]
            counts = [sum(f"_{split}_" in Path(m.filename).name for m in members)
                      for split in ("train", "eval")]
            if counts != [15, 2]:
                raise ValueError(f"Expected 15 train and 2 eval TFRecords, found {counts}")
        for m in members:
            target = (out_dir / m.filename).resolve()
            if not target.is_relative_to(out_dir):
                raise ValueError(f"unsafe path in zip: {m.filename}")
        z.extractall(out_dir, members=members)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data/raw")
    p.add_argument("--keep-zip", action="store_true")
    p.add_argument("--train-val-only", action="store_true",
                   help="Extract only the original train and eval TFRecords from the archive.")
    a = p.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    existing = list(out.rglob("*.tfrecord*"))
    if existing:
        if a.train_val_only:
            counts = [sum(f"_{split}_" in path.name for path in existing) for split in ("train", "eval")]
            if counts != [15, 2]:
                p.error(f"incomplete train/eval directory ({counts}); choose a fresh --out directory")
        print(f"[download] {len(existing)} TFRecord files already in {out} - nothing to do.")
        return
    creds = credentials()  # optional: this public dataset downloads without a token (checked 2026-12-02)

    zip_path = out / "ndws.zip"
    print(f"[download] {DATASET} -> {zip_path}  (~2.2 GB zip, ~3.8 GB extracted)")
    try:
        if not zip_path.is_file():
            partial = zip_path.with_suffix(".zip.part")
            url = f"{URL}?datasetVersionNumber={TRAIN_VAL_VERSION}" if a.train_val_only else URL
            download(url, partial, creds)
            partial.replace(zip_path)
    except urllib.error.HTTPError as e:
        partial.unlink(missing_ok=True)
        fix = ("create a Kaggle API token (https://www.kaggle.com/settings -> 'Create New Token'), "
               "save it as ~/.kaggle/kaggle.json and run again") if creds is None else \
              "token is wrong or expired, or the dataset terms must be accepted on kaggle.com"
        hint = {401: fix, 403: fix,
                404: "dataset name changed - search Kaggle for 'Next Day Wildfire Spread'"}.get(e.code, "")
        sys.exit(f"[download] HTTP {e.code}: {hint}")
    print("[download] extracting ...")
    safe_extract(zip_path, out, train_val_only=a.train_val_only)
    if a.train_val_only:
        with zip_path.open("rb") as stream:
            archive_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        (out / "archive.json").write_text(json.dumps({
            "dataset": DATASET, "bytes": zip_path.stat().st_size, "sha256": archive_hash,
            "extracted_splits": ["train", "val"],
        }, indent=2) + "\n", encoding="utf-8")
    if not a.keep_zip:
        zip_path.unlink()
    files = sorted(out.rglob("*.tfrecord*"))
    print(f"[download] {len(files)} TFRecord files, {sum(f.stat().st_size for f in files) / 2**30:.2f} GB")
    if not files:
        sys.exit("[download] the archive contained no .tfrecord files - check the dataset page")
    print("Next: python -m src.prepare_data")


if __name__ == "__main__":
    main()

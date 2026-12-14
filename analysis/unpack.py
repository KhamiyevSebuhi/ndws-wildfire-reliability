"""Verify the team's Phase 6A ZIP and read only the validation probability files."""

import argparse
import json
import shutil
from pathlib import Path
from zipfile import ZipFile

from .inputs import MANIFEST, digest


def unpack(path, out):
    receipt = json.loads(MANIFEST.with_name("verification_receipt.json").read_text(encoding="utf-8"))
    if path.stat().st_size != receipt["bytes"] or digest(path) != receipt["sha256"]:
        raise ValueError("Expected the original ndws_validation_v2_25runs.zip. Check the sender's SHA-256.")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    with ZipFile(path) as archive:
        if json.loads(archive.read("manifest.json")) != manifest:
            raise ValueError("Archive manifest differs from the repository")
        for run in manifest["runs"]:
            member = run["artifacts"]["val_pred.npy"]
            dest = out / member
            if not dest.resolve().is_relative_to(out.resolve()):
                raise ValueError("Unexpected output path")
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                with archive.open(member) as src, dest.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
            if digest(dest) != run["artifact_sha256"]["val_pred.npy"]:
                raise ValueError(f"{dest} failed verification. Inspect the existing file.")
    print(f"Verified {len(manifest['runs'])} validation files in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    args = parser.parse_args()
    unpack(args.zip, Path("handoff/validation_v2"))

"""Verify an extracted validation handoff using Python's standard library."""
import hashlib
import json
import sys
from pathlib import Path


def verify(root):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["scope"] == "validation"
    checked = set()
    for rel, info in manifest["files"].items():
        path = root / rel
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Invalid archive path: {rel}")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if path.stat().st_size != info["bytes"] or digest != info["sha256"]:
            raise ValueError(f"Integrity check failed: {rel}")
        checked.add(rel)
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if actual != checked | {"manifest.json"}:
        raise ValueError("The extracted file inventory differs from the manifest.")
    return len(checked)


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    print(f"Verified {verify(root)} files.")

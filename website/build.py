"""Build a static, offline copy of the interactive official test study."""

import argparse
import json
import os
import tempfile
import zipfile
from pathlib import Path

from .export import datasets

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DIST = HERE / "dist"
PDFS = {
    "assets/paper.pdf": "report/report.pdf",
    "assets/slides.pdf": "presentation/presentation.pdf",
    "assets/contributions.pdf": "contribution_report.pdf",
}
# Only these files and the generated charts can enter a release.
STATIC = """
_headers
assets/academy.png assets/flame.png assets/poster.jpg
assets/fire.mp4 assets/fire-mobile.mp4
assets/three.min.js assets/three-LICENSE.txt
assets/fonts.css assets/anton.woff2 assets/anton-OFL.txt
assets/ibmplexmono.woff2 assets/ibmplexmono-OFL.txt
assets/spacegrotesk.woff2 assets/spacegrotesk-OFL.txt
assets/inter.woff2 assets/inter-ext.woff2 assets/inter-OFL.txt
source/agreement.css source/layout.css source/style.css
source/agreement.js source/labs.js source/map.js
source/models.js source/plots.js source/ui.js
""".split()

# Match the published assets on every OS, regardless of core.autocrlf.
CRLF = {
    "index.html", "_headers", "assets/fonts.css", "assets/anton-OFL.txt",
    "assets/ibmplexmono-OFL.txt", "assets/spacegrotesk-OFL.txt",
}


def asset(name, source, root):
    path = root / source
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"Missing or linked source: {source}")
    data = path.read_bytes()
    if not data:
        raise ValueError(f"Empty asset: {source}")
    if name.endswith(".pdf") and not data.startswith(b"%PDF-"):
        raise ValueError(f"Expected a PDF: {source}")
    if name == "_headers" or name.endswith((".js", ".html", ".css", ".txt")):
        data = data.replace(b"\r\n", b"\n")
        if name in CRLF:
            data = data.replace(b"\n", b"\r\n")
    return data


def render():
    files = {name: asset(name, name, HERE) for name in STATIC}
    files["index.html"] = asset("index.html", "source/index.html", HERE)
    for name, source in PDFS.items():
        files[name] = asset(name, source, ROOT)
    for name, obj in datasets().items():
        value = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        files[f"assets/{name}.js"] = f"window.{name.upper()}={value};\r\n".encode("utf-8")
    return files


def sync(files, check=False, dest=DIST):
    """Refuse stray files and linked output paths. Never clean an unrelated tree."""
    if dest.resolve() != dest:
        raise ValueError(f"Linked output directory: {dest}")
    for path in dest.rglob("*"):
        name = path.relative_to(dest).as_posix()
        if path.resolve() != path or (name not in files and name not in {"assets", "source"}):
            raise ValueError(f"Unexpected output path: {path}")
    changed = []
    for name, data in files.items():
        path = dest / name
        if path.is_file() and path.read_bytes() == data:
            continue
        changed.append(name)
        if not check:
            path.parent.mkdir(parents=True, exist_ok=True)
            # Replace files rather than writing through a possible hard link.
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
                f.write(data)
            Path(f.name).replace(path)
    if check and changed:
        raise ValueError("Missing or stale files: " + ", ".join(changed))


def package(files, path):
    """Produce a deterministic, root-level Cloudflare Pages upload."""
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        archive = Path(folder) / path.name
        with zipfile.ZipFile(archive, "w") as z:
            for name in sorted(files):
                info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                z.writestr(info, files[name], compress_type=zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(archive) as z:
            if set(z.namelist()) != set(files) or any(z.read(k) != v for k, v in files.items()):
                raise ValueError("Archive verification failed")
        os.replace(archive, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify dist without writing")
    mode.add_argument("--zip", action="store_true", help="Also create a local upload ZIP")
    args = parser.parse_args()
    files = render()
    sync(files, check=args.check)
    print(f"{'Verified' if args.check else 'Built'} {len(files)} files in {DIST}")
    if args.zip:
        path = HERE / "Wildfire-Cloudflare.zip"
        package(files, path)
        print(f"Verified local archive: {path}")


if __name__ == "__main__":
    main()

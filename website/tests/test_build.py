"""Offline regression tests for the static study. Run with unittest from the repo root."""

import hashlib
import re
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from website import build
from website.export import allocate, curve


class Decisions(unittest.TestCase):
    def test_thresholds_include_ties(self):
        rows = curve(np.array([0.0, .5, .5, 1.0]), np.array([False, True, False, True]))
        self.assertEqual(len(rows), 1001)
        self.assertEqual(rows[0], [2, 2])
        self.assertEqual(rows[500], [2, 1])
        self.assertEqual(rows[501], [1, 0])
        self.assertEqual(rows[-1], [1, 0])

    def test_allocation_shares_ties_and_excludes_unknowns(self):
        q = np.array([1., .8, .4, .4, .1])
        valid = np.array([False, True, True, True, True])
        np.testing.assert_allclose(allocate(q, valid, 1.5), [0, 1, .25, .25, 0])
        with self.assertRaises(ValueError):
            allocate(q, valid, 5)


class Release(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = build.render()

    def test_published_chart_payloads(self):
        # Exact release bytes, including the original order of runs and FP32 score pairs.
        for key, digest in {
            "study": "e5b45c83d2af7a7b3b7ff7cc2118248ae07ad0bb33ed3cfce30bc11ed010b3b0",
            "tiles": "879aca5a2f82808363672e594e5bc4b47e949357a40f7c0b59368b4cbc588e8d",
            "joint": "c61470db1e0d945d12e6c2a5e305659b061f1893a12261cfc6a75325a26c2a02",
        }.items():
            self.assertEqual(hashlib.sha256(self.files[f"assets/{key}.js"]).hexdigest(), digest, key)

    def test_offline_assets_and_documents(self):
        html = self.files["index.html"].decode()
        for link in re.findall(r'(?:src|poster|href)="([^"]+)"', html):
            if not link.startswith(("#", "https://")):
                self.assertIn(link, self.files)
        for font in re.findall(r"url\(([^)]+)\)", self.files["assets/fonts.css"].decode()):
            self.assertIn("assets/" + font, self.files)
        for name, source in build.PDFS.items():
            self.assertIn(f'href="{name}"', html)
            self.assertEqual(self.files[name], (build.ROOT / source).read_bytes())
        self.assertEqual(len(self.files), 34)
        self.assertTrue(all(k in ("index.html", "_headers") or k.startswith(("assets/", "source/"))
                            for k in self.files))
        self.assertFalse(any(k.endswith((".py", ".cjs", ".npz", ".npy", ".env")) for k in self.files))

    def test_verify_rejects_stale_and_unknown_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp).resolve() / "dist"
            build.sync(self.files, dest=dest)
            build.sync(self.files, check=True, dest=dest)
            doc = dest / "assets/slides.pdf"
            doc.write_bytes(b"obsolete")
            with self.assertRaisesRegex(ValueError, "slides.pdf"):
                build.sync(self.files, check=True, dest=dest)
            self.assertEqual(doc.read_bytes(), b"obsolete")
            stray = dest / "notes.txt"
            stray.write_bytes(b"local")
            with self.assertRaisesRegex(ValueError, "notes.txt"):
                build.sync(self.files, dest=dest)
            self.assertEqual(stray.read_bytes(), b"local")

    def test_reproducible_zip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "release.zip"
            build.package(self.files, path)
            first = path.read_bytes()
            build.package(self.files, path)
            self.assertEqual(first, path.read_bytes())
            with zipfile.ZipFile(path) as archive:
                self.assertEqual(archive.namelist(), sorted(self.files))
                self.assertIsNone(archive.testzip())


if __name__ == "__main__":
    unittest.main()

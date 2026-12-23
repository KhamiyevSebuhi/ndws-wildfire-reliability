"""Offline regression tests for the static study. Run with unittest from the repo root."""

import hashlib
import json
import re
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from website import build
from website.export import datasets
from website.prepare import allocate, curve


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
            "study": "93c6ac64444d6ef3263b3654395ed790c027a073140fdf590390917a67266e32",
            "tiles": "bfae71b6e950ada01ecd0ea5d85a62636ca38b2644a705093b19d07256148045",
            "joint": "5576d80cac84f73dc31189e537dc4bdec1b834cdc6232d00282c49b5b582bb53",
        }.items():
            self.assertEqual(hashlib.sha256(self.files[f"assets/{key}.js"]).hexdigest(), digest, key)

    def test_official_test_claims(self):
        payload = datasets()
        study = payload["study"]
        self.assertEqual(study["test"], dict(tiles=1689, known=6727699, fires=84331,
                                             distant=25328, outer=7324))
        u, f = study["models"]
        self.assertEqual(study["seeds"], [42, 43, 44, 101, 202, 303])
        self.assertEqual([len(r["ap"]) for r in study["results"]], [1, 1, 1, 1, 1, 6, 6, 1, 1])
        self.assertEqual([round(m["assessment"]["ap"], 5) for m in (u, f)], [.37176, .38207])
        self.assertEqual([r["counts"] for r in payload["joint"]["checks"]],
                         [[38132, 3958, 4020, 38221], [36952, 2666, 3338, 17802],
                          [19384, 1551, 129, 4264]])
        html = self.files["index.html"].decode()
        for n in (u["strata"]["all"]["fp"] - f["strata"]["all"]["fp"],
                  f["strata"]["all"]["tp"] - u["strata"]["all"]["tp"],
                  u["strata"]["distance/over_5px"]["tp"] - f["strata"]["distance/over_5px"]["tp"],
                  sum(payload["joint"]["checks"][0]["counts"][1:3])):
            self.assertIn(f"{n:,}", html)
        # The position results on the page come from the retraining records.
        moved = json.loads((build.ROOT / "results/reliability/offcenter.json").read_text())["windows"]
        for kind in ("unet", "segformer"):
            for frame in ("tile", "shift"):
                ap = moved[kind]["test"][frame]["ap"]
                best = [' class="best"' if ap[a] == max(ap["tile"], ap["crop"]) else "" for a in ("tile", "crop")]
                self.assertIn(f'<td{best[0]}>{ap["tile"]:.3f}</td><td{best[1]}>{ap["crop"]:.3f}</td>', html)
        for interval in study["intervals"].values():
            self.assertLess(interval["lo"], 0)
            self.assertGreater(interval["hi"], 0)

    def test_offline_assets_and_documents(self):
        html = self.files["index.html"].decode()
        for link in re.findall(r'(?:src|poster|href)="([^"]+)"', html):
            if not link.startswith(("#", "https://")):
                self.assertIn(link, self.files)
        for font in re.findall(r"url\(([^)]+)\)", self.files["assets/fonts.css"].decode()):
            self.assertIn("assets/" + font, self.files)
        for name, source in build.PDFS.items():
            if name == "assets/paper.pdf":
                url = "https://github.com/KhamiyevSebuhi/ndws-wildfire-reliability/blob/main/" + source
                self.assertEqual(html.count(f'data-paper href="{url}"'), 2)
            else:
                self.assertIn(f'href="{name}"', html)
            self.assertEqual(self.files[name], (build.ROOT / source).read_bytes())
        self.assertEqual(len(self.files), 33)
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

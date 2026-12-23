"""The four-page IGARSS paper: numbers against the saved records, and the rules of the paper kit."""

import json
import re

import numpy as np
import pytest

from analysis import igarss, paper

HERE = paper.REPORT/"igarss"
RECORDS = igarss.JSON.parent


def record(name):
    return json.loads((RECORDS/f"{name}.json").read_bytes())


@pytest.fixture(scope="module")
def tex():
    return " ".join((HERE/"hajiyev.tex").read_text(encoding="utf8").split())


def test_tables():
    assert (HERE/"tables.tex").read_text(encoding="utf8") == igarss.tables()


def test_example(tex):
    d = json.loads(igarss.JSON.read_bytes())
    fire, scores = np.array(d["matched"], bool), np.array(d["scores"])
    assert d["positives"] == fire.sum() and d["center"]-d["outer"] <= d["center_only"]
    assert "finds {center} of the {positives} pixels, and outside it only {outer}.".format(**d) in tex
    hits, center = [], []
    for p, (r, c) in zip(scores, d["corner"]):
        box = np.s_[r:r+fire.shape[0], c:c+fire.shape[1]]
        middle = np.zeros((64, 64), bool)
        middle[16:48, 16:48] = True
        hits.append(p[box] >= d["cutoff"])
        center.append(middle[box])
    inner = sum((h & m & fire).sum() for h, m in zip(hits, center))
    assert (center[0] ^ center[1])[fire].all() and inner == d["center"]
    assert sum((h & fire).sum() for h in hits)-inner == d["outer"]


def test_text(tex):
    """Every result in the running text, written from the raw records."""
    ctx = {k: igarss.context.load(m)["test"] for k, m in (("u", igarss.source.UNET), ("f", igarss.source.TRIO))}
    val = {k: igarss.context.load(m)["val"] for k, m in (("u", igarss.source.UNET), ("f", igarss.source.TRIO))}
    n = ctx["f"]["positives"]
    base = {k: d["conditions"]["released"] for k, d in ctx.items()}
    r = {k: [100*m[v]/n for v in ("center_tp", "outer_tp")] for k, m in base.items()}
    ci = {k: [100*x for x in m["gap_ci"]] for k, m in base.items()}
    pct = lambda x: [100*v for v in x]
    edge = [igarss.padding.load()[m]["test"]["modes"]["replicate"]["equal_alerts"] for m in (igarss.source.UNET, igarss.source.TRIO)]
    edge = [v for m in edge for v in (100*(m["center_tp"]-m["outer_tp"])/n, *pct(m["gap_ci"]))]
    place = {k: [100*o["tp"]/d["placement"]["positives"] for o in d["placement"]["offsets"]] for k, d in ctx.items()}
    place = {k: (v[4], min(v[:4]+v[5:]), max(v[:4]+v[5:])) for k, v in place.items()}
    arms = {k: record(name)["ensembles"]["test"] for k, name in (("u", "shift_training"), ("s", "segformer_training"))}
    distance = record("window_average")["test"]["distance"]
    moved = {k: record("offcenter")["windows"][v]["test"] for k, v in (("u", "unet"), ("s", "segformer"))}
    checks, seg = record("retraining_checks"), record("segformer_training")["checks"]["test"]
    dep, prior = record("dependence"), record("position_prior")["models"]["all_targets"]
    exposure = [checks["exposure"][k]["ratio"] for k in ("tile", "shift", "crop")]
    u, s = checks["retrained"]["test"], arms["s"]
    grid = igarss.spatial.load()["positions"]["grid"]
    middle = [100*np.array(grid[m])[3:5, 3:5].sum()/np.array(grid["positives"])[3:5, 3:5].sum() for m in (igarss.source.UNET, igarss.source.TRIO)]
    model = {k: igarss.spatial.load()["matched"]["models"][m] for k, m in (("u", igarss.source.UNET), ("f", igarss.source.TRIO))}
    f = base["f"]
    drop = [a["tile"]["ap"]-a["crop"]["ap"] for a in arms.values()]
    ap = lambda k, w, a: moved[k][w]["ap"][a]
    pad = dep["padding"]
    for text in (
        "detects {:.1f}\\% of new fire pixels in the central part of a tile and {:.1f}\\% of the same".format(*r["f"]),
        "Over all pairs, recall is {:.1f}\\% and {:.1f}\\%".format(*r["f"]),
        "a gap of {:.1f} points ({:.1f} to {:.1f}). For proximity".format(r["f"][0]-r["f"][1], *ci["f"]),
        "falls from {:.1f}\\% to {:.1f}\\%, a gap of {:.1f} points ({:.1f} to {:.1f})".format(*r["u"], r["u"][0]-r["u"][1], *ci["u"]),
        "finds {center_only} only in the central view and {outer_only} only in the outer".format(**model["f"]),
        "views ({:.1f}\\% and {:.1f}\\%)".format(*(100*f[v+"_tp"]/(f[v+"_tp"]+f[v+"_fp"]) for v in ("center", "outer"))),
        "raises {:.1f} times as many alerts".format((f["center_tp"]+f["center_fp"])/(f["outer_tp"]+f["outer_fp"])),
        "The {:,} matched pixels of the validation".format(val["f"]["positives"]),
        "gaps of {:.1f} points (four-model) and {:.1f} points (proximity)".format(*(
            100*(v["conditions"]["released"]["center_tp"]-v["conditions"]["released"]["outer_tp"])/v["positives"] for v in (val["f"], val["u"]))),
        "recall is {:.0f}\\% (proximity) and {:.0f}\\% (four-model) in the middle".format(*middle),
        "gaps of {:.1f} ({:.1f} to {:.1f}) and {:.1f} points ({:.1f} to {:.1f}) remain".format(*edge).replace("-", "\u2212"),
        "detects {:.1f}\\% of the new fires when the crop lies in the middle of the blank tile and {:.1f}\\% to {:.1f}\\%".format(*place["f"]),
        "For proximity it is {:.1f}\\% against {:.1f}\\% to {:.1f}\\%".format(*place["u"]),
        "already reaches {:.3f} AP".format(prior["overall"]),
        "costs {:.2f} and {:.2f} average precision".format(*drop), "cost {:.2f} AP in the U-Net and {:.2f} in".format(*drop),
        "reaches {:.2f} when trained on crops and {:.2f} when".format(ap("u", "shift", "crop"), ap("u", "shift", "tile")),
        "New-fire AP falls even more, from {:.3f} to {:.3f} and from {:.3f} to {:.3f}, both below the {:.3f}".format(
            *(a[k]["new_ap"] for a in arms.values() for k in ("tile", "crop")), prior["new_fire"]),
        "keeps {:.3f} and {:.3f} AP".format(*(dep["moved"][k]["tile"]["ap"]["fewer"] for k in ("unet", "segformer"))),
        "full-tile U-Net from {:.3f} to {:.3f} and".format(u["tile"]["scores"]["ap"], u["tile"]["repeat"]["ap"]),
        "leaves a gap of {:.1f} points ({:.1f} to {:.1f}) and lowers AP from {:.3f} to {:.3f}".format(
            100*pad["gap"], *pct(pad["gap_ci"]), s["tile"]["ap"], seg["tile"]["repeat"]["ap"]),
        "raises its AP from {:.3f} to {:.3f}".format(u["crop"]["scores"]["ap"], u["crop"]["prior"]["ap"]),
        "varies by a factor of {:,.0f} for full tiles, but only {:.1f} for shifts and {:.1f} for crops".format(*exposure),
        "({:.3f} and {:.3f} in the U-Net, {:.3f} and {:.3f} in SegFormer)".format(*(ap(k, "shift", a) for k in "us" for a in ("crop", "shift"))),
        "come from only {} clusters, and the lower limits fall to {:.3f} and {:.3f}".format(
            dep["away"]["clusters"], *(dep["away"][k]["ap_change_ci"]["crop"][0] for k in ("unet", "segformer"))),
        "gaps of {:.1f} to {:.1f} points for proximity and {:.1f} to {:.1f} for the".format(
            *(x for m in (igarss.source.UNET, igarss.source.TRIO) for x in pct(dep["matched"][m]["terrain"]["gap_ci"]))),
        "form only {} terrain clusters".format(dep["matched"][igarss.source.UNET]["terrain"]["units"]),
        "Resampling the {} terrain clusters".format(dep["clusters"]),
        "exceeds the distance ranking by {:.2f} AP".format(arms["u"]["tile"]["ap"]-distance["tile"]["ap"]),
        "on crops only by {:.2f}.".format(arms["u"]["crop"]["ap"]-distance["tile"]["ap"]),
        "lowers U-Net AP from {:.2f} to {:.2f} on fire-centered tiles and raises it from {:.2f} to {:.2f}".format(
            *(ap("u", w, a) for w in ("tile", "shift") for a in ("tile", "crop"))),
        "gives {} pairs".format(ctx["f"]["pairs"]), "In {} of the pairs we find {:,} new fire".format(ctx["f"]["positive_pairs"], n),
    ):
        assert text in tex, text
    assert (u["crop"]["prior"]["ap"]-u["crop"]["scores"]["ap"])/(u["tile"]["scores"]["ap"]-u["crop"]["scores"]["ap"]) > 1/3
    q = moved["s"]["quarter"]["ap"]
    assert (q["fewer"]-q["tile"])/(q["crop"]-q["tile"]) > .5                     # more than half of the SegFormer gain
    for k in "us":                                                                # below distance, no other input favors full tiles
        assert ap(k, "shift", "tile") < distance["shift"]["ap"]
        assert all(moved[k][w]["ap_change_ci"]["crop"][1] > 0 for w in ("shift", "quarter", "away"))


def test_every_number_is_in_the_extended_report(tex):
    """Each decimal in the running text is a rounding of a value printed in the long paper, or is derived above."""
    long = (paper.REPORT/"report.tex").read_text(encoding="utf8")+(paper.REPORT/paper.TEX).read_text(encoding="utf8")
    long = [float(v.replace(",", "")) for v in re.findall(r"\d[\d,]*\.?\d*", long) if v.strip(",")]
    body = tex[tex.index(r"\begin{document}"):tex.index(r"\section*{Acknowledgment}")]
    derived = {"2.4", "0.07", "0.17", "0.06", "0.10"}
    missing = [v for v in re.findall(r"(?<![\d.])\d+\.\d+(?![\d.]*[a-z])", body) if v not in derived
               and not any(abs(x-float(v)) <= .5*10**-len(v.split(".")[1])+1e-9 for x in long)]
    counts = [v for v in re.findall(r"\d{1,3}(?:,\d{3})+", body) if float(v.replace(",", "")) not in long+[14979+1877+1689]]
    assert not missing and not counts, (missing, counts)


def test_paper_kit(tex):
    """IGARSS 2027 kit: 178 x 229 mm area, margins of 19 and 25 mm (35 on the title page), text of 10 to 12 points,
    Times, embedded fonts, no page numbers, at most four pages before the references."""
    fitz = pytest.importorskip("pymupdf")
    path, mm = HERE/"hajiyev.pdf", 25.4/72
    assert path.stat().st_size < 15e6
    with fitz.open(path) as d:
        assert not d.is_encrypted and (d[0].rect.width, d[0].rect.height) == (612, 792)
        pages = [p.get_text() for p in d]
        assert sum("REFERENCES" in p for p in pages) == 1 and "REFERENCES" in "".join(pages[:4])
        assert len("".join(pages).split("REFERENCES")[0].split()) >= 800
        for i, page in enumerate(d):
            spans = [s for b in page.get_text("dict")["blocks"] for l in b.get("lines", []) for s in l["spans"] if s["text"].strip()]
            assert all(9.99 <= s["size"] <= 12.01 and "TimesNewRoman" in s["font"] for s in spans)
            top = min(s["origin"][1]-.68*s["size"] for s in spans)*mm
            bottom = max(s["origin"][1]+.21*s["size"] for s in spans)*mm
            assert top >= (34.9 if i == 0 else 25) and bottom-top <= 229 and bottom <= 255
            assert min(s["bbox"][0] for s in spans)*mm >= 18.9 and max(s["bbox"][2] for s in spans)*mm <= 197.1
            assert not re.search(r"^\s*\d\s*$", pages[i].strip().splitlines()[-1])
            assert all(f[2] != "Type3" and "+" in f[3] for f in page.get_fonts())

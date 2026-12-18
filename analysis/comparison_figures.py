"""Vector figures for the frozen model comparison. All positions use the source scores."""

import io
from functools import lru_cache

from fontTools.ttLib import TTFont as Font
from fontTools.varLib.instancer import instantiateVariableFont
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from .inputs import ROOT
from .official_test import TRIO, UNET

W, H = 1440, 900
INK, SUB, LINE = "#10253F", "#435C75", "#CFDAE6"
BLUE, ORANGE, PLUM = "#1D57C4", "#C33F0B", "#863172"
ICE, EMBER, WHITE = "#85C1FF", "#FF935B", "#FFFFFF"
DARK, MID, SOFT = "#0B1D33", "#AEC6DB", "#334962"
LABELS = {
    UNET: "Proximity U-Net", TRIO: "Four-model ensemble", "hist42": "Historical U-Net",
    "density": "Density projection", "direct": "Direct features", "expanded_best": "SegFormer-B0",
}


@lru_cache
def register_fonts():
    """Embed static instances of the project's OFL typefaces without installing fonts."""
    for alias, name, weight in [("Display", "spacegrotesk", 700), ("Body", "inter", 450),
                                ("Bold", "inter", 700), ("Mono", "ibmplexmono", None)]:
        f = Font(ROOT / "website/assets" / (name + ".woff2"), recalcTimestamp=False)
        if weight:
            instantiateVariableFont(f, {"wght": weight}, inplace=True)
        # ReportLab indexes dynamic subsets by their internal PostScript name.
        for entry in f["name"].names:
            if entry.nameID == 6:
                entry.string = ("NDWS-" + alias).encode(entry.getEncoding())
        f.flavor = None
        buf = io.BytesIO()
        f.save(buf)
        pdfmetrics.registerFont(TTFont(alias, io.BytesIO(buf.getvalue())))


def scale(v, lo, hi, x0, x1):
    if not lo <= v <= hi:
        raise ValueError(f"{v} outside plotted range [{lo}, {hi}]")
    return x0 + (v - lo) / (hi - lo) * (x1 - x0)


def signed(x, digits=5):
    return f"{x:+.{digits}f}".replace("-", "−")


class Sheet:
    """Use a top-left origin and fail on overlong text instead of clipping labels."""

    def __init__(self, canvas, number, topic, heading, note, dark=False, total=5):
        self.c = canvas
        self.paper, self.ink = (DARK, WHITE) if dark else (WHITE, INK)
        self.muted, self.grid = (MID, SOFT) if dark else (SUB, LINE)
        self.blue, self.red = (ICE, EMBER) if dark else (BLUE, ORANGE)
        self.page = number
        self.rect(0, 0, W, H, self.paper)
        canvas.setLineCap(1)
        canvas.setLineJoin(1)
        canvas.bookmarkPage(f"p{number}")
        canvas.addOutlineEntry(topic.title(), f"p{number}")
        self.flame(61, 42)
        self.text(91, 48, "NDWS", 19, "Display")
        self.line(164, 33, 164, 51, self.grid)
        self.text(183, 48, topic.upper(), 16, "Mono", self.muted)
        self.text(1384, 48, f"{number:02d}   /   {total:02d}", 16, "Mono", self.muted, "r")
        self.text(56, 110, heading, 48, "Display", limit=1320)
        self.text(58, 151, note, 20, color=self.muted, limit=1320)

    def flame(self, x, y):
        c = self.c
        c.saveState()
        c.translate(x, H-y)
        p = c.beginPath()
        p.moveTo(3, 17)
        p.curveTo(8, 6, -10, 5, -3, -9)
        p.curveTo(0, -15, 6, -16, 10, -14)
        p.curveTo(5, -8, 14, -4, 11, 3)
        p.curveTo(18, -1, 20, -9, 15, -14)
        p.curveTo(31, -4, 18, 11, 3, 17)
        p.close()
        c.setFillColor(HexColor("#FF6934"))
        c.drawPath(p, stroke=0, fill=1)
        c.restoreState()

    def text(self, x, y, label, size=18, face="Body", color=None, align="l", limit=None):
        width = pdfmetrics.stringWidth(label, face, size)
        left = x - {"l": 0, "r": width, "c": width/2}[align]
        if left < 0 or left + width > W or (limit and width > limit) or not size <= y < H:
            raise ValueError(f"Text exceeds page {self.page} ({width:.0f} pt): {label}")
        self.c.setFillColor(HexColor(color or self.ink))
        self.c.setFont(face, size)
        self.c.drawString(left, H-y, label)

    def line(self, x, y, x2, y2, color=None, width=1, dash=None):
        self.c.setStrokeColor(HexColor(color or self.grid))
        self.c.setLineWidth(width)
        self.c.setDash(dash or [])
        self.c.line(x, H-y, x2, H-y2)
        self.c.setDash([])

    def rect(self, x, y, width, height, color):
        self.c.setFillColor(HexColor(color))
        self.c.rect(x, H-y-height, width, height, fill=1, stroke=0)

    def mark(self, x, y, r, color, shape="circle", fill=None, width=2):
        c = self.c
        c.setLineWidth(width)
        c.setStrokeColor(HexColor(color))
        c.setFillColor(HexColor(fill or color))
        if shape == "circle":
            c.circle(x, H-y, r, fill=1, stroke=1)
        elif shape == "square":
            c.rect(x-r, H-y-r, 2*r, 2*r, fill=1, stroke=1)
        else:
            p = c.beginPath()
            p.moveTo(x, H-y+r)
            p.lineTo(x+r, H-y)
            p.lineTo(x, H-y-r)
            p.lineTo(x-r, H-y)
            p.close()
            c.drawPath(p, fill=1, stroke=1)

    def finish(self, note, ref):
        self.line(56, 818, W-56, 818)
        self.text(57, 850, note, 17, "Body", self.ink, limit=1320)
        self.text(57, 878, ref, 14, "Mono", self.muted, limit=1320)
        self.c.showPage()


def ensemble(c, data):
    p = Sheet(c, 1, "Final ensembles",
              "The lead changes for distant new fires",
              "The four-model ensemble leads overall. Proximity U-Net ranks distant new fires better on the official test.",
              dark=True)
    p.line(56, 183, W-56, 183)
    p.text(56, 220, "GROUP", 16, "Mono", MID)
    p.text(316, 220, "SPLIT", 16, "Mono", MID)
    p.text(661, 220, "PROXIMITY AP", 16, "Mono", ICE, "r")
    p.text(821, 220, "FOUR-MODEL AP", 16, "Mono", EMBER, "r")
    p.text(1122, 220, "AP GAP   /   FOUR MODELS MINUS PROXIMITY", 16, "Mono", MID, "c")
    zero = 1122
    for i in range(-2, 3):
        x = zero + i*117
        p.line(x, 278, x, 704, "#8094AC" if i == 0 else SOFT, 1.5 if i == 0 else 1)
        p.text(x, 265, signed(i/100, 2) if i else "0", 16, "Mono", MID, "c")
    p.line(56, 278, 1384, 278)
    for i, (group, label) in enumerate([("overall", "All observed"), ("new_fire", "New fire"),
                                        ("distant_new", "Distant new fire")]):
        top = 278 + 142*i
        p.text(56, top+79, label, 25, "Display")
        for j, (scope, title) in enumerate([("assessment", "Validation"), ("test", "Official test")]):
            row = data["ensemble_ap"][scope][group]
            y = top + 45 + 52*j
            col = WHITE if j else MID
            p.text(316, y+7, title, 18, "Bold" if j else "Body", col)
            for x, model in ((661, UNET), (821, TRIO)):
                p.text(x, y+7, f"{row[model]:.5f}", 22, "Mono", col, "r")
            d = row["four_minus_proximity"]
            end = scale(d, -.02, .02, zero-234, zero+234)
            tint = EMBER if d > 0 else ICE
            p.line(zero, y, end, y, tint, 6 if j else 2.2, None if j else [5, 5])
            p.mark(end, y, 8, tint, "diamond" if j else "circle", tint if j else DARK, 2.8)
            p.rect(zero-124 if d > 0 else zero+16, y-15, 108, 30, DARK)
            p.text(zero + (-22 if d > 0 else 22), y+7, signed(d), 20, "Mono",
                   tint if j else MID, "r" if d > 0 else "l")
        p.line(56, top+142, 1384, top+142)
    p.mark(66, 748, 7, MID, fill=DARK, width=2.5)
    p.text(86, 755, "625 validation assessment tiles", 19)
    p.mark(437, 748, 8, WHITE, "diamond")
    p.text(458, 755, "1,689 official test tiles", 19)
    p.text(1384, 755, "Higher average precision (AP) means better ranking.", 18, "Body", MID, "r")
    p.finish("New fire means clear today and burning tomorrow. Distant pixels are over five pixels from the nearest fire visible in the tile.",
             "Sources   comparison.json  /  official_test.json     •     The test split was reused. Comparisons are descriptive.")


def overview(c, data):
    p = Sheet(c, 2, "Model benchmark",
              "All 18 predictors on validation and test",
              "The first two rows show the final ensembles. The next four are members of the four-model ensemble. Six seed pairs follow.")
    p.line(56, 179, 1384, 179)
    p.text(57, 212, "MODEL", 16, "Mono", SUB)
    p.mark(353, 206, 6, BLUE, fill=WHITE, width=2.3)
    p.text(370, 212, "Validation AP", 17, "Bold", BLUE)
    p.mark(921, 206, 7, ORANGE, "diamond")
    p.text(940, 212, "Test AP", 17, "Bold", ORANGE)
    p.text(1206, 212, "New-fire AP", 17, "Bold", INK, "r")
    p.text(1384, 212, "Recall at 1%", 17, "Bold", INK, "r")
    p.text(1206, 237, "TEST", 14, "Mono", SUB, "r")
    p.text(1384, 237, "TEST", 14, "Mono", SUB, "r")
    p.text(707, 203, "OVERALL AP", 15, "Mono", SUB, "c")

    def coord(value):
        return scale(value, .25, .39, 512, 902)

    p.rect(56, 249, 1328, 60, "#EAF2FF")
    for i in (0, 2, 4):
        p.rect(56, 444+i*60, 1328, 60, "#F1F5FA")
    for t in (.25, .28, .31, .34, .37, .39):
        x = coord(t)
        p.line(x, 249, x, 804, "#D9E1EB", .9)
        p.text(x, 237, f"{t:.2f}", 14, "Mono", SUB, "c")
    for i, name in enumerate(data["predictors"]):
        y = 264 + i*30 + (8 if i >= 2 else 0) + (7 if i >= 6 else 0)
        if i in (0, 2, 6):
            p.rect(56, y-15, 4, (2 if i == 0 else 4 if i == 2 else 12)*30,
                   BLUE if i == 0 else "#95A8BF" if i == 2 else ORANGE)
        if name in LABELS:
            label = LABELS[name]
            p.text(75, y+6, label, 18, "Bold" if i < 2 else "Body")
        else:
            arm, seed = name.split("_seed")
            if arm == "T0":
                p.text(75, y+20, f"Seed {seed}", 17, "Bold")
            p.text(190, y+6, "NDWS only" if arm == "T0" else "FireComp first",
                   17, "Body", INK)
        val = data["scores"]["validation"][name]["ap"]
        row = data["scores"]["test"][name]
        a, b = coord(val), coord(row["ap"])
        p.line(a, y, b, y, "#A4B5CC", 2)
        p.mark(a, y, 4.8, BLUE, fill=WHITE, width=2.3)
        p.mark(b, y, 6, ORANGE, "diamond")
        for x, text, color in [(480, f"{val:.5f}", BLUE), (1011, f"{row['ap']:.5f}", ORANGE),
                               (1206, f"{row['new_ap']:.5f}", INK),
                               (1384, f"{row['recall_1pct']:.2%}", INK)]:
            p.text(x, y+6, text, 17.4, "Mono", color, "r")
    p.finish("Validation uses all 1,877 tiles. Test uses 1,689 different tiles. A gap between splits does not measure a training effect.",
             "Sources   fp32.csv  /  comparison.json  /  official_test.json     •     Test recall uses the 67,276 highest scores.")


def scatter(c, data):
    p = Sheet(c, 3, "Ranking performance",
              "Overall AP and new-fire AP move together",
              "One point per predictor on the official test. The zoom shows the 17 points clustered in the upper right.")
    p.line(56, 180, 1384, 180)
    p.text(57, 219, "All 18 predictors", 24, "Display")
    p.text(576, 219, "Closer view of the cluster", 24, "Display")
    p.text(1384, 218, "OFFICIAL TEST   /   1,689 TILES", 15, "Mono", SUB, "r")
    scores = data["scores"]["test"]

    def panel(x0, x1, y0, y1, xt, yt, digits):
        def x(value):
            return scale(value, xt[0], xt[-1], x0, x1)

        def y(value):
            return scale(value, yt[0], yt[-1], y1, y0)

        p.text(x0, y0-21, "New-fire AP", 16, "Bold", SUB)
        for value in xt:
            u = x(value)
            p.line(u, y0, u, y1)
            p.text(u, y1+24, f"{value:.{digits}f}", 15, "Mono", SUB, "c")
        for value in yt:
            v = y(value)
            p.line(x0, v, x1, v)
            p.text(x0-13, v+5, f"{value:.{digits}f}", 15, "Mono", SUB, "r")
        p.text((x0+x1)/2, y1+54, "Overall AP", 16, "Bold", SUB, "c")
        return x, y

    p.line(535, 207, 535, 791)
    xsmall, ysmall = panel(124, 493, 286, 565, (.29,.31,.33,.35,.37,.39),
                           (.19,.21,.23,.25,.27,.29,.31), 2)
    xbig, ybig = panel(648, 1353, 286, 730, (.354,.359,.364,.369,.374,.379,.384),
                       (.256,.264,.272,.280,.288,.296), 3)
    x0, x1 = xsmall(.354), xsmall(.384)
    y0, y1 = ysmall(.296), ysmall(.256)
    for a, b, d, e in [(x0,y0,x1,y0), (x1,y0,x1,y1), (x1,y1,x0,y1), (x0,y1,x0,y0)]:
        p.line(a, b, d, e, SUB, 1.3, [4,3])
    p.text(x0, y1+23, "Zoom", 15, "Bold", SUB)
    small, large = {}, {}
    for name, m in scores.items():
        small[name] = xsmall(m["ap"]), ysmall(m["new_ap"])
        if name != "expanded_best":
            large[name] = xbig(m["ap"]), ybig(m["new_ap"])
    for seed in data["seeds"]:
        start, end = large[f"T0_seed{seed}"], large[f"T2_seed{seed}"]
        p.line(*start, *end, "#A1B2C8", 2.1)
    types = ((UNET, BLUE, "diamond", "Proximity ensemble"),
             (TRIO, ORANGE, "diamond", "Four-model ensemble"),
             ("component", "#506986", "square", "Individual member"),
             ("T0", "#374D69", "circle", "T0   NDWS only"),
             ("T2", PLUM, "circle", "T2   FireComp first"))
    for i, (key, color, shape, caption) in enumerate(types):
        y = 657+i*31
        p.mark(68, y, 6, color, shape, WHITE if key == "T0" else color)
        p.text(89, y+6, caption, 17)
        for name, coord in small.items():
            kind = name if name in (UNET, TRIO) else (name[:2] if "_seed" in name else "component")
            if kind != key:
                continue
            p.mark(*coord, 3.5 if shape != "diamond" else 5, color, shape,
                   WHITE if kind == "T0" else color, 1.4)
            if name in large:
                r = 10 if shape == "diamond" else 8 if key == "T0" else 5
                p.mark(*large[name], r, color, shape, WHITE if key == "T0" else color, 2.5)
    x, y = small["expanded_best"]
    p.text(x+15, y-5, "SegFormer-B0", 16, "Bold", SUB)
    p.text(x+15, y+16, "FireComp", 15, "Body", SUB)
    a, b = large["T0_seed303"]
    p.line(a-4, b+12, a-16, b+31, SUB, 1.2)
    for name, label, dx, dy, tint in [
        (TRIO, "Four-model ensemble", -17, 5, ORANGE), (UNET, "Proximity U-Net", -19, -7, BLUE),
        ("T0_seed43", "43", 0, -18, INK), ("T0_seed44", "44", -15, -12, INK),
        ("T0_seed101", "101", -9, -20, INK), ("T0_seed42", "42", 15, 24, INK),
        ("T0_seed202", "202", 18, 1, INK), ("T0_seed303", "303", -9, 51, INK),
    ]:
        x, y = large[name]
        w = pdfmetrics.stringWidth(label, "Bold", 17)
        p.rect(x+dx-(w if dx < 0 else 0)-2, y+dy-15, w+4, 19, WHITE)
        p.text(x+dx, y+dy, label, 17, "Bold", tint, "r" if dx < 0 else "l")
    p.finish("Lines join runs with the same seed. The test scores for T0 seed 303 and T2 seed 43 nearly overlap. Labels identify T0 seeds.",
             "Source   official_test.json     •     The zoom uses a narrower scale on both axes. AP is average precision.")


def firecomp(c, data):
    paired = data["firecomp_t2_minus_t0"]
    test = paired["test"]["ap"]
    p = Sheet(c, 4, "FireComp transfer",
              f"Test AP rose in {test['wins']} of 6 FireComp pairs",
              "Each pair uses the same seed and 6,552 training updates. T2 starts with FireComp, then trains on NDWS.")
    p.mark(64, 195, 7, BLUE, fill=WHITE, width=3)
    p.text(84, 202, "T0   NDWS only", 18, "Bold", BLUE)
    p.mark(296, 195, 8, ORANGE, "diamond")
    p.text(316, 202, "T2   FireComp first", 18, "Bold", ORANGE)
    p.text(1384, 202, "Paired change = T2 AP minus T0 AP", 18, "Body", SUB, "r")
    p.line(56, 230, 1384, 230)
    p.line(719, 249, 719, 793)
    for index, (split, heading, lo) in enumerate([("validation", "Validation", .29),
                                                   ("test", "Official test", .35)]):
        base = 56 + index*688
        stats = paired[split]["ap"]
        p.text(base, 280, heading, 28, "Display")
        p.text(base, 309, f"{data['tiles'][split]:,} tiles", 17, "Body", SUB)
        p.text(base+637, 279, signed(stats["mean"]), 33, "Mono", ORANGE, "r")
        p.text(base+637, 309, "Mean AP change", 17, "Body", SUB, "r")
        x0, x1 = base+97, base+488

        def xpos(value):
            return scale(value, lo, lo+.03, x0, x1)

        p.text(base, 357, "SEED", 15, "Mono", SUB)
        p.text(base+637, 357, "CHANGE", 15, "Mono", SUB, "r")
        for i, delta in enumerate(stats["delta"]):
            if delta < 0:
                p.rect(base-6, 373+54*i, 649, 51, "#F9EDF6")
        for j in range(4):
            tick = lo + .01*j
            x = xpos(tick)
            p.line(x, 372, x, 695)
            p.text(x, 357, f"{tick:.2f}", 16, "Mono", SUB, "c")
        for i, seed in enumerate(data["seeds"]):
            y = 399+54*i
            delta = stats["delta"][i]
            values = data["scores"][split]
            a = xpos(values[f"T0_seed{seed}"]["ap"])
            b = xpos(values[f"T2_seed{seed}"]["ap"])
            tint = PLUM if delta < 0 else INK
            p.text(base+47, y+7, str(seed), 19, "Mono", tint, "r")
            p.line(a, y, b, y, PLUM if delta < 0 else "#9AAEC5", 3.8)
            # A hollow ring leaves the second endpoint visible for near ties.
            p.mark(a, y, 10.5 if abs(b-a) < 17 else 7.8, BLUE, fill=WHITE, width=3)
            p.mark(b, y, 6 if abs(b-a) < 17 else 8.7, ORANGE, "diamond")
            p.text(base+637, y+7, signed(delta), 20, "Mono", tint, "r")
        p.line(base, 714, base+637, 714)
        p.text(base, 758, "Mean AP", 19, "Bold")
        p.mark(base+210, 751, 6, BLUE, fill=WHITE, width=2.5)
        p.text(base+230, 758, f"{stats['t0_mean']:.5f}", 22, "Mono", BLUE)
        p.mark(base+426, 751, 8, ORANGE, "diamond")
        p.text(base+446, 758, f"{stats['t2_mean']:.5f}", 22, "Mono", ORANGE)
    p.finish("Seed 202 was the only test pair with lower AP after transfer. The average gain was smaller on test than on validation.",
             "Sources   fp32.csv  /  official_test.json     •     Equal axis spans. Changes use full precision before rounding.")


def stability(c, data):
    paired = data["firecomp_t2_minus_t0"]
    omit = paired["test"]["ap"]["leave_one_out"]
    p = Sheet(c, 5, "Seed sensitivity",
              "No single seed explains the test AP gain",
              f"Leaving out any one of the six pairs keeps the mean test AP gain between {signed(min(omit))} and {signed(max(omit))}.",
              dark=True)
    p.line(56, 182, 1384, 182)
    p.mark(64, 216, 4.2, MID, fill=DARK)
    p.text(81, 222, "One seed pair", 17)
    p.line(274, 216, 324, 216, EMBER, 3)
    p.line(274, 210, 274, 222, EMBER, 2)
    p.line(324, 210, 324, 222, EMBER, 2)
    p.mark(299, 216, 7, EMBER, "diamond")
    p.text(338, 222, "Mean ± 1 sample SD", 17)
    p.text(1384, 222, "Positive values favor FireComp first.", 17, "Body", MID, "r")
    p.text(56, 274, "METRIC", 15, "Mono", MID)
    p.text(263, 274, "SPLIT", 15, "Mono", MID)
    p.text(645, 274, "PAIRED CHANGE   /   T2 MINUS T0", 15, "Mono", MID, "c")
    p.text(1060, 274, "MEAN", 15, "Mono", MID, "r")
    p.text(1217, 274, "SD", 15, "Mono", MID, "r")
    p.text(1384, 274, "GAINS", 15, "Mono", MID, "r")
    for i, (key, name) in enumerate([("ap", "Overall AP"), ("new_ap", "New-fire AP"),
                                      ("recall_1pct", "Recall at 1%")]):
        top = 294 + 166*i
        recall = key == "recall_1pct"
        scale_by, dec = (100, 3) if recall else (1, 5)
        p.line(56, top, 1384, top)
        p.text(56, top+80, name, 23, "Display")
        p.text(56, top+108, "Percentage points" if recall else "AP units", 16, "Body", MID)
        step = .2 if recall else .005

        def xpos(value):
            return scale(value, -step, 5*step, 402, 906)

        for j in range(-1, 6):
            tick = j*step
            x = xpos(tick)
            p.line(x, top+37, x, top+155, "#91A6BE" if j == 0 else SOFT, 1.6 if j == 0 else 1)
            label = signed(tick, 1 if recall else 3) if j else "0"
            p.text(x, top+25, label, 14, "Mono", MID, "c")
        for j, (split, title, color) in enumerate([("validation", "Validation", ICE),
                                                    ("test", "Test", EMBER)]):
            stats = paired[split][key]
            y = top + 69 + 61*j
            mean, sd = stats["mean"]*scale_by, stats["sd"]*scale_by
            p.text(263, y+6, title, 17, "Bold", color)
            ends = xpos(mean-sd), xpos(mean+sd)
            for x in ends:
                p.line(x, y-12, x, y+2, color, 2.5)
            p.line(ends[0], y-5, ends[1], y-5, color, 3)
            p.mark(xpos(mean), y-5, 8, color, "diamond")
            # Offset overlapping points vertically only, leaving horizontal values exact.
            lanes = []
            for delta in sorted(stats["delta"]):
                x = xpos(delta * scale_by)
                lane = next((i for i, last in enumerate(lanes) if x-last >= 10), len(lanes))
                if lane == len(lanes):
                    lanes.append(x)
                lanes[lane] = x
                p.mark(x, y+14+lane*9, 3.5, color, fill=DARK, width=1.8)
            p.text(1060, y+6, signed(mean, dec), 20, "Mono", color, "r")
            p.text(1217, y+6, f"{sd:.{dec}f}", 19, "Mono", WHITE, "r")
            p.text(1384, y+6, f"{stats['wins']} / 6", 19, "Mono", WHITE, "r")
    p.finish("SD measures variation across six training seeds on shared scenes. It does not measure uncertainty across fires or locations.",
             "Sources   fp32.csv  /  official_test.json     •     Gains count positive pairs. The recall axis uses percentage points.")


def render(data):
    register_fonts()
    target = io.BytesIO()
    c = Canvas(target, pagesize=(W, H), invariant=1, pageCompression=1)
    c.setTitle("Next-day wildfire spread | Model comparison and FireComp transfer")
    c.setAuthor("NDWS research team")
    c.setSubject("Frozen validation and official test results")
    c.setCreator("NDWS model comparison")
    for page in (ensemble, overview, scatter, firecomp, stability):
        page(c, data)
    c.save()
    return target.getvalue()

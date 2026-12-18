"""Print-size vector panels, generated from the numerical record used by the tables."""

import io
from reportlab.lib.colors import HexColor
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen.canvas import Canvas

from .comparison_figures import BLUE, INK, ORANGE, SUB, WHITE, register_fonts, scale
from .spatial_figures import heat
from .calibration_study import MODELS

RULE = "#CED9E4"
TEAL = "#006A72"
TITLES = ("Proximity U-Net", "Four-model ensemble")


class Panel:
    """Coordinates in points, measured from the upper left corner of a printed panel."""
    def __init__(self, c, height):
        self.c, self.h = c, height
        c.setPageSize((520, height))
        c.setLineJoin(1)

    def text(self, x, y, s, font="Body", size=8.3, color=INK, align=0):
        left = x-align*stringWidth(s, font, size)
        if left < 0 or left+stringWidth(s, font, size) > 520 or not size <= y < self.h:
            raise ValueError(f"Out of bounds: {s}")
        self.c.setFont(font, size)
        self.c.setFillColor(HexColor(color))
        self.c.drawString(left, self.h-y, s)

    def line(self, x, y, x2, y2, color=RULE, width=.55, dashed=False):
        self.c.setLineWidth(width)
        self.c.setStrokeColor(HexColor(color))
        self.c.setDash([2.5, 1.9] if dashed else [])
        self.c.line(x, self.h-y, x2, self.h-y2)
        self.c.setDash([])

    def box(self, x, y, w, h, fill):
        self.c.setFillColor(HexColor(fill))
        self.c.rect(x, self.h-y-h, w, h, fill=1, stroke=0)

    def dot(self, x, y, color, square=False, hollow=False, radius=2.2):
        c = self.c
        c.setLineWidth(.85)
        c.setStrokeColor(HexColor(color))
        c.setFillColor(HexColor(WHITE if hollow else color))
        if square:
            c.rect(x-radius, self.h-y-radius, 2*radius, 2*radius, fill=1, stroke=1)
        else:
            c.circle(x, self.h-y, radius, fill=1, stroke=1)


def transfer(c, data):
    p = Panel(c, 143)
    p.text(1, 11, "A   Paired change in overall AP", "Bold", 10)
    for j, title in enumerate(("Validation", "Test")):
        p.dot(167+77*j, 8, (SUB, TEAL)[j], not j, not j)
        p.text(174+j*77, 11, title, size=8.2)
    p.text(315, 11, "B   Overall AP on test", "Bold", 10)
    p.line(302, 1, 302, 142)
    for x, title in ((3, "Seed"), (353, "T0"), (421, "T2"), (512, "T2 minus T0")):
        p.text(x, 30, title, "Bold", 8.2, SUB, int(x>10))
    def x(a):
        return scale(a, -.002, .018, 46, 282)
    for a in (0, .005, .010, .015):
        p.text(x(a), 30, f"{a:.3f}", "Mono", 7.8, SUB, .5)
        p.line(x(a), 35, x(a), 141, SUB if not a else RULE, .8 if not a else .45)
    d = data["comparison"]
    for i, seed in enumerate(d["seeds"]):
        y = 45+i*17.9
        p.text(26, y+3, str(seed), "Mono", align=1)
        a, b = [d["firecomp_t2_minus_t0"][split]["ap"]["delta"][i] for split in ("validation", "test")]
        p.line(x(a), y, x(b), y, "#9CB1C8", 1.2)
        p.dot(x(a), y, SUB, True, True, 2.4)
        p.dot(x(b), y, TEAL, radius=2.55)
        for j, arm in enumerate(("T0", "T2")):
            score = d["scores"]["test"][f"{arm}_seed{seed}"]["ap"]
            p.text(353+68*j, y+3, f"{score:.5f}", "Mono", 8.4, INK, 1)
        p.text(512, y+3, f"{b:+.5f}".replace("-", "−"), "Mono", 8.4, TEAL if b>0 else ORANGE, 1)
    c.showPage()


def reliability(c, data):
    p = Panel(c, 180)
    stats = data["calibration"]["models"]
    for j, x0 in enumerate((28, 203, 378)):
        title = ("A   Proximity U-Net", "B   Four-model ensemble", "C   Overall F1")[j]
        p.text(x0-22, 11, title, "Bold", 9.4)
        if j < 2:
            for i, s in enumerate(("Raw", "Calibrated")):
                xx = x0+5+50*i
                p.dot(xx, 24, (ORANGE, TEAL)[i], not i, not i, 1.9)
                p.text(xx+6, 27, s, size=8.1)
        else:
            for i, s in enumerate(("Proximity", "Four models")):
                xx = x0+62*i
                p.line(xx-4, 24, xx+5, 24, (BLUE, ORANGE)[i], 1.4, bool(i))
                p.text(xx+8, 27, s, size=7.8)
        def x(t):
            return scale(t, 0, 1, x0, x0+131) if j < 2 else scale(t, .1, .7, x0, x0+131)
        def y(v):
            return scale(v, 0, 1 if j<2 else .5, 144, 38)
        for a in ((0, .25, .5, .75, 1) if j<2 else (0, .1, .2, .3, .4, .5)):
            p.line(x0, y(a), x0+131, y(a))
            p.text(x0-5, y(a)+2.7, f"{a:g}", "Mono", 7.5, SUB, 1)
        for t in ((0, .25, .5, .75, 1) if j<2 else (.1, .3, .5, .7)):
            p.text(x(t), 157, f"{t:g}", "Mono", 7.5, SUB, .5)
        p.text(x0+65, 174, "Mean probability" if j<2 else "Raw decision threshold", "Bold", 8, INK, .5)
        if j < 2:
            p.line(x(0), y(0), x(1), y(1), SUB, .8, True)
            for i, stage in enumerate(("raw", "scaled")):
                for row in stats[MODELS[j]][stage]["bins"]:
                    if row["pixels"]:
                        p.dot(x(row["mean_score"]), y(row["fire_rate"]),
                              (ORANGE, TEAL)[i], not i, not i, 1.8)
        else:
            p.line(x(.5), y(0), x(.5), y(.5), SUB, .7, True)
            for i, model in enumerate(MODELS):
                m, color = stats[model], (BLUE, ORANGE)[i]
                path = c.beginPath()
                first = True
                for t, tp, fp in m["sweep"]:
                    if .1 <= t <= .7:
                        f1 = 2*tp/(m["positives"]+tp+fp)
                        (path.moveTo if first else path.lineTo)(x(t), p.h-y(f1))
                        first = False
                c.setStrokeColor(HexColor(color))
                c.setLineWidth(1.4)
                c.setDash([3, 2] if i else [])
                c.drawPath(path)
                c.setDash([])
                for rule in ("fixed", "screened"):
                    m0 = m["decisions"][rule]
                    p.dot(x(m0["threshold"]), y(m0["f1"]), color, rule=="fixed", True, 2 if rule=="fixed" else .93)
    c.showPage()


def coverage(c, data):
    p = Panel(c, 186)
    d = data["spatial"]
    grid = d["positions"]["grid"]
    for i, k in enumerate(MODELS):
        left = 2+156*i
        p.text(left, 11, ("A   ", "B   ")[i]+TITLES[i], "Bold", 9.7)
        for a in range(8):
            for b in range(8):
                v = grid[k][a][b]/grid["positives"][a][b]
                xx, yy = left+b*18, 18+a*18
                p.box(xx+.2, yy+.2, 17.6, 17.6, heat(v))
                p.text(xx+9, yy+11.6, f"{100*v:.0f}", "Mono", 7.65, WHITE if v<.27 else "#0B1D33", .5)
        lo, hi = left+36, left+108
        for ends in ((lo, 54, hi, 54), (lo, 126, hi, 126), (lo, 54, lo, 126), (hi, 54, hi, 126)):
            p.line(*ends, WHITE, 1.4)
    p.text(2, 180, "Recall", "Bold", 8.3)
    p.text(44, 180, "0%", "Mono", 8, SUB, 1)
    for j in range(110):
        p.box(51+j*2, 174, 2.1, 6, heat(j*.7/109))
    p.text(278, 180, "70%", "Mono", 8, SUB)
    p.text(324, 11, "C   Matched positions", "Bold", 9.7)
    m = d["matched"]
    p.text(324, 29, f"{m['positives']:,} positives in two views", size=8.5, color=SUB)
    for i, k in enumerate(MODELS):
        r = m["models"][k]
        color = (BLUE, ORANGE)[i]
        yy = 48+64*i
        p.text(324, yy, TITLES[i], "Bold", 8.5, color)
        for j, field in enumerate(("center_only", "outer_only")):
            v = (r["both"]+r[field])/m["positives"]
            y0 = yy+17+17*j
            p.text(324, y0, ("Center", "Outer")[j], size=8.3)
            p.box(361, y0-7, 110, 7, "#E4ECF5")
            p.box(361, y0-7, scale(v, 0, .50, 0, 110), 7, color)
            p.text(517, y0, f"{v:.2%}", "Mono", 8.4, color, 1)
    p.text(324, 180, "Bars run from 0 to 50% recall", size=8.1, color=SUB)
    c.showPage()


def render(data):
    register_fonts()
    out = io.BytesIO()
    c = Canvas(out, invariant=1, pageCompression=1)
    c.setTitle("NDWS | Transfer, probability calibration and spatial recall")
    c.setCreator("NDWS report")
    c.setAuthor("NDWS research team")
    for chart in (transfer, reliability, coverage):
        chart(c, data)
    c.save()
    return out.getvalue()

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

    def vertical(self, x, y, s, size=8):
        """Axis title that reads upwards, centered at y."""
        self.c.saveState()
        self.c.translate(x, self.h-y)
        self.c.rotate(90)
        self.c.setFont("Bold", size)
        self.c.setFillColor(HexColor(INK))
        self.c.drawCentredString(0, 0, s)
        self.c.restoreState()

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


def reliability(c, data):
    p = Panel(c, 180)
    stats = data["calibration"]["models"]
    for j, x0 in enumerate((40, 214, 388)):
        title = ("A   Proximity U-Net", "B   Four-model ensemble", "C   Overall F1")[j]
        p.text(x0-38, 11, title, "Bold", 9.4)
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
            return scale(t, 0, 1, x0, x0+122) if j < 2 else scale(t, .1, .7, x0, x0+122)
        def y(v):
            return scale(v, 0, 1 if j<2 else .5, 144, 38)
        for a in ((0, .25, .5, .75, 1) if j<2 else (0, .1, .2, .3, .4, .5)):
            p.line(x0, y(a), x0+122, y(a))
            p.text(x0-5, y(a)+2.7, f"{a:g}", "Mono", 7.5, SUB, 1)
        for t in ((0, .25, .5, .75, 1) if j<2 else (.1, .3, .5, .7)):
            p.text(x(t), 157, f"{t:g}", "Mono", 7.5, SUB, .5)
        p.text(x0+61, 174, "Mean probability" if j<2 else "Raw decision threshold", "Bold", 8, INK, .5)
        p.vertical(x0-30, 91, "Observed fire rate" if j < 2 else "F1 score")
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
                    p.dot(x(m0["threshold"]), y(m0["f1"]), color, rule == "fixed", rule == "fixed", 2.3)
            p.text(x(.5)-4, y(.462), "Validation cutoffs", size=7.6, color=SUB, align=1)
            p.text(x(.5)+4, y(.462), "0.5 rule", size=7.6, color=SUB)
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


def intervention(c, data):
    """The matched pixels under four conditions at equal alerts, then one crop at nine places."""
    p = Panel(c, 206)
    p.text(2, 11, "A   Same pixels, changed input or padding", "Bold", 9.7)
    p.dot(222, 8, SUB, radius=2.4)
    p.text(229, 11, "Center", size=8.2)
    p.dot(266, 8, SUB, hollow=True, radius=2.4)
    p.text(273, 11, "Outer", size=8.2)
    def x(v):
        return scale(v, 0, .5, 76, 262)
    for v in (0, .1, .2, .3, .4, .5):
        for y in (34, 115):
            p.line(x(v), y, x(v), y+65)
        p.text(x(v), 192, f"{100*v:.0f}", "Mono", 7.5, SUB, .5)
    p.text(x(.25), 204, "Recall (%)", "Bold", 8, INK, .5)
    p.text(306, 24, "Gap", "Bold", 8, SUB, 1)
    for i, model in enumerate(MODELS):
        d, color = data["context"][model]["test"], (BLUE, ORANGE)[i]
        y0 = 30+81*i
        rows = [(label, d["conditions"][key]) for key, label in (("released", "Original"), ("shared_only", "Shared area"))]
        rows.append(("Canvas", d["equal_alerts"]["released_canvas"]))
        rows.append(("Repeat edge", data["padding"][model]["test"]["modes"]["replicate"]["equal_alerts"]))
        p.text(2, y0, TITLES[i], "Bold", 8.3, color)
        for j, (label, row) in enumerate(rows):
            y = y0+13+15*j
            a, b = (row[k]/d["positives"] for k in ("center_tp", "outer_tp"))
            p.text(68, y+3, label, size=8.2, align=1)
            p.line(x(a), y, x(b), y, color, 1.5)
            p.dot(x(b), y, color, hollow=True, radius=2.7)
            p.dot(x(a), y, color, radius=2.7)
            p.text(306, y+3, f"{100*(a-b):.1f}".replace("-", "\u2212"), "Mono", 8.2, color, 1)
    p.text(326, 11, "B   One crop at nine places", "Bold", 9.7)
    for i, model in enumerate(MODELS):
        t, left = data["context"][model]["test"]["placement"], 326+100*i
        p.text(left, 30, TITLES[i].replace("-model ensemble", " models"), "Bold", 8.3, (BLUE, ORANGE)[i])
        for k, q in enumerate(t["offsets"]):
            v = q["tp"]/t["positives"]
            xx, yy = left+30*(k % 3), 38+30*(k//3)
            p.box(xx+.3, yy+.3, 29.4, 29.4, heat(1.5*v))
            p.text(xx+15, yy+18, f"{100*v:.1f}", "Mono", 8.4, WHITE if v < .19 else "#0B1D33", .5)
    p.text(326, 143, "Recall (%) by position of the crop", size=8.2, color=SUB)
    p.text(326, 154, "in a blank tile. Content is identical.", size=8.2, color=SUB)
    c.showPage()


def retraining(c, data):
    """The three training schemes: recall and ranking in two views, then one crop at nine places."""
    p = Panel(c, 128)
    arms = (("tile", "Full tile", ORANGE), ("shift", "Shift", BLUE), ("crop", "Crop", TEAL))
    saved, ranks = data["training"]["test"], data["checks"]["retrained"]["test"]
    p.text(2, 11, "A   Recall at equal alerts", "Bold", 9.4)
    p.text(172, 11, "B   Ranking of the same pixels", "Bold", 9.4)
    p.text(330, 11, "C   One crop at nine places, recall (%)", "Bold", 9.4)
    for j, (x0, x1, high, ticks, name) in enumerate((
            (48, 128, .4, (0, .1, .2, .3, .4), "Recall (%)"), (176, 286, .4, (0, .1, .2, .3, .4), "Average precision"))):
        def x(v):
            return scale(v, 0, high, x0, x1)
        for v in ticks:
            p.line(x(v), 34, x(v), 98)
            p.text(x(v), 108, f"{100*v:.0f}" if j == 0 else f"{v:g}", "Mono", 7.5, SUB, .5)
        p.text((x0+x1)/2, 121, name, "Bold", 8, INK, .5)
        for i, (arm, label, color) in enumerate(arms):
            y, m = 45+21*i, saved[arm]
            if j == 0:
                a, b = (m["equal_alerts"][k]/m["matched"]["positives"] for k in ("center_tp", "outer_tp"))
                p.text(2, y+3, label, "Bold", 8.2, color)
            else:
                a, b = (ranks[arm]["scores"][k] for k in ("center_ap", "outer_ap"))
            p.line(x(a), y, x(b), y, color, 1.5)
            p.dot(x(b), y, color, hollow=True, radius=2.9)
            p.dot(x(a), y, color, radius=1.8)
            gap = f"{100*(a-b):.1f}" if j == 0 else f"{a-b:.3f}"
            gap = gap.replace("-0.0", "0.0").replace("-", "\u2212") if j == 0 else gap
            p.text(156 if j == 0 else 314, y+3, gap, "Mono", 8, color, 1)
        p.text(156 if j == 0 else 314, 28, "Gap", "Bold", 7.8, SUB, 1)
    p.dot(52, 25, SUB, radius=1.8)
    p.text(58, 28, "Center", size=7.8)
    p.dot(92, 25, SUB, hollow=True, radius=2.9)
    p.text(98, 28, "Outer", size=7.8)
    for i, (arm, label, color) in enumerate(arms):
        t, left = saved[arm]["placement"], 330+64*i
        p.text(left, 28, label, "Bold", 8.2, color)
        for k, q in enumerate(t["offsets"]):
            v = q["tp"]/t["positives"]
            xx, yy = left+20*(k % 3), 35+20*(k//3)
            p.box(xx+.3, yy+.3, 19.4, 19.4, heat(1.5*v))
            p.text(xx+10, yy+12.7, f"{100*v:.0f}", "Mono", 8, WHITE if v < .19 else "#0B1D33", .5)
    p.text(330, 108, "Each scheme uses its own cutoff.", size=8, color=SUB)
    c.showPage()


def render(data):
    register_fonts()
    out = io.BytesIO()
    c = Canvas(out, invariant=1, pageCompression=1, initialFontName="Body")
    c.setTitle("NDWS | Probability calibration, spatial recall and border intervention")
    c.setCreator("NDWS report")
    c.setAuthor("NDWS research team")
    for chart in (reliability, coverage, intervention, retraining):
        chart(c, data)
    c.save()
    return out.getvalue()

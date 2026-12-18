"""Seven vector plates for calibration, ranking and decision costs."""

import io

from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas

from .comparison_figures import (BLUE, DARK, EMBER, H, ICE, INK, MID, ORANGE,
                                 PLUM, SUB, W, WHITE, Sheet, register_fonts, scale, signed)
from .calibration_study import AREAS, MODELS, POLICIES, STAGES

NAMES = ["All observed pixels", "New-fire pixels"]
TINT = [BLUE, ORANGE]
SOURCES = "NDWS official test    /    1,689 tiles    •    "
TITLES = ("Proximity U-Net", "Four-model ensemble")


def line(p, points, color, weight, dash=None):
    poly = p.c.beginPath()
    for i, (x, y) in enumerate(points):
        (poly.lineTo if i else poly.moveTo)(x, H-y)
    p.c.setStrokeColor(HexColor(color))
    p.c.setLineWidth(weight)
    p.c.setDash(dash or [])
    p.c.drawPath(poly, stroke=1, fill=0)
    p.c.setDash([])


def intro(c, r):
    p = Sheet(c, 1, "Probability calibration", "Calibration reduced both probability errors",
              "We fitted the calibration curves on 789 validation tiles and applied them unchanged to 1,689 official test tiles.",
              dark=True, total=7)
    models = r["areas"]["overall"]["models"]
    p.line(56, 184, 1384, 184)
    p.text(56, 220, "ALL OBSERVED PIXELS", 16, "Mono", MID)
    p.mark(369, 213, 7, EMBER, fill=DARK, width=3)
    p.text(389, 220, "Raw scores", 18, "Bold", EMBER)
    p.mark(559, 213, 8, ICE, "diamond")
    p.text(579, 220, "Calibrated probabilities", 18, "Bold", ICE)
    p.text(1384, 220, "Lower is better for both metrics.", 18, "Body", MID, "r")
    for i, (metric, name, desc, limit) in enumerate([
        ("brier", "Brier score", "Average squared difference between predicted probability and outcome", .020),
        ("ece", "Expected calibration error", "Mean absolute gap between scores and fire rates, weighted by bin size", .10)]):
        top = 251 + 273*i
        p.text(56, top+34, name, 30, "Display")
        p.text(56, top+66, desc, 17, "Body", MID)
        for x, col, label in [(1004, EMBER, "RAW"), (1190, ICE, "CALIBRATED"), (1384, MID, "REDUCTION")]:
            p.text(x, top+66, label, 15, "Mono", col, "r")
        p.line(56, top+86, 1384, top+86)
        for j in range(5):
            x = 342 + 125*j
            p.line(x, top+87, x, top+212, "#2B435E")
            p.text(x, top+238, f"{limit*j/4:.3f}" if j else "0", 15, "Mono", MID, "c")
        for j, model in enumerate(MODELS):
            y = top + 121 + 58*j
            raw, calibrated = (models[model][k][metric] for k in STAGES)
            a, b = (scale(v, 0, limit, 342, 842) for v in (raw, calibrated))
            p.text(56, y+7, TITLES[j], 20, "Bold")
            p.line(a, y, b, y, "#718EAB", 4)
            p.mark(a, y, 8, EMBER, fill=DARK, width=3)
            p.mark(b, y, 9, ICE, "diamond")
            p.text(1004, y+7, f"{raw:.6f}", 21, "Mono", EMBER, "r")
            p.text(1190, y+7, f"{calibrated:.6f}", 21, "Mono", ICE, "r")
            p.text(1384, y+7, f"{1-calibrated/raw:.2%}", 22, "Mono", WHITE, "r")
    p.finish("Over 96% of calibrated scores fall in the lowest of 15 bins. A low overall ECE can hide larger errors in the other bins.",
             SOURCES + "6,727,699 observed pixels   /   84,331 fire pixels   /   Unknown labels excluded")


def axes(p, left, right, top, bottom, ticks, xname, yname, percent=True):
    xx = lambda v: scale(v, ticks[0], ticks[-1], left, right)
    yy = lambda v: scale(v, 0, 1, bottom, top)
    for j in range(6):
        y = yy(j/5)
        p.line(left, y, right, y)
        p.text(left-13, y+5, f"{j*20}%", 15, "Mono", SUB, "r")
    for tick in ticks:
        x = xx(tick)
        p.line(x, top, x, bottom)
        p.text(x, bottom+24, f"{tick:.0%}" if percent else f"{tick:.1f}", 15, "Mono", SUB, "c")
    p.text(left, top-21, yname, 16, "Bold", SUB)
    p.text((left+right)/2, bottom+52, xname, 17, "Bold", SUB, "c")
    return xx, yy


def reliability(c, r):
    p = Sheet(c, 2, "Reliability diagrams", "Do the predicted probabilities match reality?",
              "Each point compares a bin’s mean forecast with its observed fire rate. The diagonal shows perfect agreement.", total=7)
    p.mark(67, 193, 6, ORANGE, fill=WHITE, width=2.5)
    p.text(86, 200, "Raw", 18, "Bold", ORANGE)
    p.mark(192, 193, 7, BLUE, "diamond")
    p.text(210, 200, "Calibrated", 18, "Bold", BLUE)
    p.line(394, 193, 432, 193, SUB, 2, [5, 4])
    p.text(447, 200, "Perfect agreement", 18, "Body", SUB)
    p.text(1384, 200, "Small markers indicate fewer than 1,000 pixels.", 17, "Body", SUB, "r")
    p.line(56, 229, 1384, 229)
    p.line(720, 253, 720, 790)
    for j, name in enumerate(MODELS):
        stats = r["areas"]["overall"]["models"][name]
        x = 188 + j*666
        p.text(x-65, 272, TITLES[j], 26, "Display")
        xx, yy = axes(p, x, x+402, 324, 726, [0,.2,.4,.6,.8,1], "Mean forecast", "Observed fire rate")
        p.line(x, 726, x+402, 324, "#71869C", 1.8, [5, 5])
        for k, col in zip(STAGES, (ORANGE, BLUE)):
            bins = [b for b in stats[k]["bins"] if b["pixels"]]
            pts = [(xx(b["mean_score"]), yy(b["fire_rate"])) for b in bins]
            line(p, pts, col, 2.25)
            for point, b in zip(pts, bins):
                raw = k == "raw"
                p.mark(*point, 3 if b["pixels"] < 1000 else 5.4, col,
                       "circle" if raw else "diamond", WHITE if raw else col, 1.8)
    p.finish("Above the diagonal, fire was more common than the model predicted. Below it, predicted probabilities were too high.",
             SOURCES + "Bins span 1/15 of the probability scale. Empty bins have no plotted value.")


def bands(c, r):
    p = Sheet(c, 3, "Reading a score", "What does a raw score near 0.30 mean?",
              "Each row follows the same pixels through calibration. The observed fire rate stays fixed.", total=7)
    for x, key, color, shape in [(66,"Mean raw score",ORANGE,"circle"),
                                 (347,"Mean after calibration",BLUE,"diamond"),
                                 (683,"Observed fire rate",INK,"square")]:
        p.mark(x, 198, 6, color, shape, WHITE if shape == "circle" else color, 2.5)
        p.text(x+17, 205, key, 18, "Bold", color)
    p.text(1384, 205, "All values shown as percentages", 16, "Body", SUB, "r")
    p.line(56, 233, 1384, 233)
    for i, name in enumerate(MODELS):
        m = r["areas"]["overall"]["models"][name]
        y = 278+i*259
        p.text(56, y, TITLES[i], 26, "Display")
        p.text(56, y+40, "RAW BAND", 15, "Mono", SUB)
        p.text(333, y+40, "PIXELS", 15, "Mono", SUB, "r")
        for x, label, col in [(1065,"RAW",ORANGE),(1223,"CALIBRATED",BLUE),(1384,"OBSERVED",INK)]:
            p.text(x, y+40, label, 15, "Mono", col, "r")
        p.rect(56, y+108, 1328, 54, "#EEF4FC")
        for j in range(6):
            x = 386 + j*108
            p.line(x, y+53, x, y+216)
            p.text(x, y+40, f"{j*10}%", 15, "Mono", SUB, "c")
        for j, idx in enumerate((0,4,6)):
            b = m["raw"]["bins"][idx]
            v = y+81+54*j
            values = [b[k] for k in ("mean_score","scaled_mean_same_pixels","fire_rate")]
            x1, x2, x3 = (scale(z, 0, .5, 386, 926) for z in values)
            p.text(64, v+6, f"{100*b['lower']:.2f}–{100*b['upper']:.2f}%", 17, "Mono")
            p.text(333, v+6, f"{b['pixels']:,}", 18, "Mono", INK, "r")
            p.line(x1, v, x2, v, "#9FB1CA", 3)
            p.mark(x1, v, 6, ORANGE, fill=WHITE, width=2.5)
            p.mark(x2, v+8, 6.5, BLUE, "diamond")
            p.mark(x3, v-8, 5, INK, "square")
            for x, val, color in zip((1065,1223,1384), values, (ORANGE,BLUE,INK)):
                p.text(x, v+6, f"{val:.2%}", 19, "Mono", color, "r")
    p.finish("The highlighted band covers raw scores from 4/15 to 5/15. Calibration brings the mean closer, but it still understates fire here.",
             SOURCES + "Three selected raw-score bands. Upper edges are excluded. Labels are rounded.")


def ranking(c, r):
    p = Sheet(c, 4, "Precision and recall", "How many alerts are correct as coverage grows?",
              "The curves use raw scores. Circles mark a threshold of 0.50. Diamonds mark the validation thresholds.", total=7)
    for i, x in enumerate((57, 388)):
        p.line(x, 196, x+50, 196, TINT[i], 3.4, None if i else [7, 4])
        p.text(x+67, 203, TITLES[i], 18, "Bold", TINT[i])
    p.line(1105, 196, 1150, 196, SUB, 1.5, [2, 4])
    p.text(1165, 203, "Observed fire rate", 18, "Body", SUB)
    p.line(56, 230, 1384, 230)
    p.line(720, 250, 720, 789)
    for j, key in enumerate(AREAS):
        models = r["areas"][key]["models"]
        a = models[MODELS[0]]
        x = 129+668*j
        p.text(x-48, 269, NAMES[j], 25, "Display")
        p.text(x+516, 269, f"{a['positives']:,} positives", 17, "Mono", SUB, "r")
        xx, yy = axes(p, x, x+516, 327, 666, [0,.2,.4,.6,.8,1], "Recall", "Precision")
        p.line(x, yy(a["positives"]/a["n"]), x+516, yy(a["positives"]/a["n"]), SUB, 1.7, [2, 4])
        for i, name in enumerate(MODELS):
            m, col = models[name], TINT[i]
            pts = [(xx(tp/m["positives"]), yy(tp/(tp+fp))) for tp, fp in m["pr"]]
            line(p, pts, col, 2.9, [7, 4] if i == 0 else None)
            p.text(x-43 + 294*i, 773, f"{'Proximity' if not i else 'Four-model'} AP  {m['ap']:.5f}",
                   19, "Mono", col)
        for i, name in enumerate(MODELS):
            # The two locked points can be close. A larger open diamond preserves both.
            for j2, policy in enumerate(POLICIES):
                d = models[name]["decisions"][policy]
                p.mark(xx(d["recall"]), yy(d["precision"]), (12 if not i else 6) if j2 else 6.8,
                       TINT[i], "diamond" if j2 else "circle", WHITE if not j2 or not i else ORANGE, 2.6)
    p.finish("Both thresholds use the same ranking. The validation threshold moves each model toward higher recall and lower precision.",
             SOURCES + "AP uses all distinct score levels. The display samples up to 501 recall points and keeps ties together.")


def thresholds(c, r):
    p = Sheet(c, 5, "Threshold response", "Lower thresholds catch more fire pixels",
              "We chose one threshold per model on validation by maximizing overall F1. Both remain fixed throughout the test.",
              total=7)
    styles = [("Precision", PLUM, [8,4]), ("Recall", BLUE, None), ("F1", ORANGE, None)]
    for j, (label, color, dash) in enumerate(styles):
        x = 57 + j*203
        p.line(x, 193, x+44, 193, color, 3.4, dash)
        p.text(x+60, 200, label, 18, "Bold", color)
    p.text(1384, 200, "Markers show F1 at the two fixed operating points.", 17, "Body", SUB, "r")
    p.line(56, 227, 1384, 227)
    p.line(720, 248, 720, 794)
    for i, name in enumerate(MODELS):
        m = r["areas"]["overall"]["models"][name]
        x = 129+i*668
        p.text(x-48, 268, TITLES[i], 26, "Display")
        xx, yy = axes(p, x, x+518, 345, 665, [.1,.2,.3,.4,.5,.6,.7], "Raw score threshold", "Metric", False)
        lock = m["decisions"]["screened"]["threshold"]
        p.rect(xx(lock), 345, xx(.5)-xx(lock), 320, "#FFF1E7")
        for j in range(6):
            y = yy(j/5)
            p.line(xx(lock), y, xx(.5), y)
        for key in POLICIES:
            d = m["decisions"][key]
            fixed = key == "fixed"
            u = xx(d["threshold"])
            p.line(u, 331, u, 665, SUB if fixed else INK, 1.4, [4, 4])
            p.text(u+(9 if fixed else -9), 318, "0.50" if fixed else f"{lock:.5f}", 17, "Mono",
                   SUB if fixed else INK, "l" if fixed else "r")
        for j, (_, col, dash) in enumerate(styles):
            pts = []
            for t, tp, fp in m["sweep"]:
                if .1 <= t <= .7 + 1e-12 and tp+fp:
                    t = min(.7, t)
                    val = (tp/(tp+fp), tp/m["positives"], 2*tp/(tp+fp+m["positives"]))[j]
                    pts.append((xx(t), yy(val)))
            line(p, pts, col, 3.6 if j == 2 else 2.8, dash)
        for key in POLICIES:
            d = m["decisions"][key]
            fixed = key == "fixed"
            p.mark(xx(d["threshold"]), yy(d["f1"]), 7.5, ORANGE,
                   "circle" if fixed else "diamond", WHITE if fixed else ORANGE, 2.8)
        p.text(x-46, 773, "F1 at 0.50", 18, "Body", SUB)
        p.text(x+74, 773, f"{m['decisions']['fixed']['f1']:.5f}", 20, "Mono")
        p.text(x+229, 773, "Validation cut", 18, "Body", SUB)
        p.text(x+380, 773, f"{m['decisions']['screened']['f1']:.5f}", 20, "Mono", ORANGE)
    mapped = [r["areas"]["overall"]["models"][m]["mapped_cut"] for m in MODELS]
    p.finish(f"The same alerts would require calibrated thresholds of {mapped[0]:.5f} for Proximity U-Net and {mapped[1]:.5f} for the four-model ensemble.",
             SOURCES + "All observed pixels. Curves show a fixed 0.0025 grid from 0.10 to 0.70, plus the validation cut.")


def decisions(c, r):
    p = Sheet(c, 6, "Decision costs", "Extra detections come with more false alarms",
              "Each bar shows the additional alerts when the raw threshold drops from 0.50 to the model’s validation cutoff.", total=7)
    for x, col, label in [(58,BLUE,"Additional fire pixels detected"), (482,ORANGE,"Additional false alarms")]:
        p.rect(x, 188, 17, 17, col)
        p.text(x+28, 203, label, 18, "Bold", col)
    p.text(1384, 203, "ALL OBSERVED PIXELS", 15, "Mono", SUB, "r")
    for i, name in enumerate(MODELS):
        m = r["areas"]["overall"]["models"][name]["decisions"]
        fixed, lock = (m[k] for k in POLICIES)
        hit, false = (lock[k]-fixed[k] for k in ("tp","fp"))
        y = 231+64*i
        p.text(57, y+29, TITLES[i], 19, "Bold")
        a = scale(hit, 0, 100000, 317, 1165)
        b = scale(hit+false, 0, 100000, 317, 1165)
        p.rect(317, y, a-317, 43, BLUE)
        p.rect(a, y, b-a, 43, ORANGE)
        p.text((317+a)/2, y+28, f"+{hit:,}", 18, "Mono", WHITE, "c")
        p.text((a+b)/2, y+28, f"+{false:,}", 18, "Mono", WHITE, "c")
        p.text(1384, y+29, f"+{hit+false:,} alerts", 18, "Mono", INK, "r")
    p.line(56, 367, 1384, 367)
    for j, area in enumerate(AREAS):
        start = 403+211*j
        p.text(57, start, NAMES[j], 22, "Display")
        p.text(1384, start, f"{r['areas'][area]['models'][MODELS[0]]['positives']:,} true fire pixels",
               16, "Mono", SUB, "r")
        columns = [(370, "Cut", "threshold"), (500, "Found", "tp"), (634, "False", "fp"),
                   (767, "Missed", "fn"), (925, "Precision", "precision"),
                   (1070, "Recall", "recall"), (1215, "F1", "f1"), (1376, "IoU", "iou")]
        p.text(66, start+31, "MODEL", 15, "Mono", SUB)
        for x, text, _ in columns:
            p.text(x, start+31, text.upper(), 15, "Mono", SUB, "r")
        for i, name in enumerate(MODELS):
            model = r["areas"][area]["models"][name]
            for k, policy in enumerate(POLICIES):
                d = model["decisions"][policy]
                y = start+61+i*73+k*34
                if k:
                    p.rect(56, y-23, 1328, 32, "#ECF3FC")
                p.text(66, y, ["Proximity U-Net", "Four models"][i], 17, "Bold" if k else "Body")
                for x, _, field in columns:
                    v = d[field]
                    text = f"{v:,}" if field in ("tp","fp","fn") else (
                        f"{v:.2%}" if field in ("precision","recall") else f"{v:.5f}")
                    p.text(x, y, text, 17, "Mono", BLUE if k and field == "threshold" else INK, "r")
    p.finish("Shaded rows use the validation threshold. New-fire pixels were clear today. They are a subset of all observed pixels.",
             SOURCES + "Found = true positives. False = false positives. Missed = false negatives. Counts refer to pixels.")


def uncertainty(c, r):
    p = Sheet(c, 7, "Paired uncertainty", "Both models improve, but the gap is uncertain",
              "We resampled overlapping tiles together. Each line shows a 95% interval from 10,000 paired bootstrap draws.",
              dark=True, total=7)
    ci = r["areas"]["overall"]["uncertainty"]["comparisons"]
    p.line(56, 185, 1384, 185)
    p.text(56, 221, "ALL OBSERVED PIXELS", 16, "Mono", MID)
    p.text(578, 221, "CHANGE", 16, "Mono", MID, "r")
    p.text(927, 221, "95% INTERVAL", 16, "Mono", MID, "r")
    p.text(1182, 221, "ZERO = NO DIFFERENCE", 15, "Mono", MID, "c")
    for j, (field, title, note, xmin, xmax) in enumerate([
            ("brier_change", "Brier score", "Calibrated minus raw. A decrease means less error.", -.012, .002),
            ("f1_change", "F1 score", "Validation cutoff minus 0.50. An increase means higher F1.", -.04, .26)]):
        y = 270+181*j
        p.text(56, y, title, 25, "Display")
        p.text(259, y, note, 17, "Body", MID)
        p.line(56, y+19, 1384, y+19)
        for k, name in enumerate(MODELS):
            v = y+56+45*k
            p.text(56, v+6, TITLES[k], 19, "Bold")
            interval(p, ci[name][field], v, xmin, xmax, ICE if k == 0 else EMBER, 5)
    p.text(56, 632, "Between models", 25, "Display")
    p.text(309, 632, "Four-model ensemble minus Proximity U-Net. Both intervals include zero.", 17, "Body", MID)
    p.line(56, 651, 1384, 651)
    for i, (field, title, span) in enumerate([("scaled_brier", "Calibrated Brier", .00034),
                                             ("screened_f1", "F1 at validation cutoffs", .016)]):
        y = 691+54*i
        p.text(56, y+7, title, 19, "Bold")
        interval(p, ci["four_minus_proximity"][field], y, -span, span, WHITE, 6)
    p.text(1384, 793, "Each metric has its own scale.", 15, "Body", MID, "r")
    p.finish("Intervals account for matched tile overlap. They cannot capture every shared incident or uncertainty from retraining.",
             SOURCES + f"{r['overlap']['components']:,} tile groups   /   50% minimum overlap across 12 input layers   /   Descriptive test analysis")


def interval(p, values, y, lo, hi, color, digits):
    def coord(v):
        return scale(v, lo, hi, 995, 1370)
    p.text(578, y+7, signed(values["estimate"], digits), 20, "Mono", color, "r")
    labels = [signed(values[k], digits) for k in ("lo", "hi")]
    p.text(927, y+7, f"[{labels[0]}, {labels[1]}]", 18, "Mono", MID, "r")
    left, right = coord(values["lo"]), coord(values["hi"])
    p.line(995, y, 1370, y, "#38516B", 1.6)
    p.line(left, y, right, y, color, 3.7)
    p.line(coord(0), y-15, coord(0), y+15, "#8CA3BC", 1.7)
    for point in (left, right):
        p.line(point, y-8, point, y+8, color, 2.4)
    p.mark(coord(values["estimate"]), y, 7.5, color, "diamond")


def render(data):
    register_fonts()
    target = io.BytesIO()
    c = Canvas(target, pagesize=(W, H), invariant=1, pageCompression=1)
    c.setTitle("Next-day wildfire spread | Calibration and alert thresholds")
    c.setSubject("Reliability and decision costs on the official test split")
    c.setAuthor("NDWS research team")
    c.setCreator("NDWS calibration study")
    for page in (intro, reliability, bands, ranking, thresholds, decisions, uncertainty):
        page(c, data)
    c.save()
    return target.getvalue()

"""Vector figures for new fire coverage at fixed validation thresholds."""

import io

from reportlab.pdfgen.canvas import Canvas

from .comparison_figures import (BLUE, DARK, EMBER, H, ICE, INK, LABELS, MID, ORANGE,
                                 SUB, W, WHITE, Sheet, register_fonts, scale)
from .spatial_study import BANDS, MODELS, ZONES, rates

SOURCE = "NDWS official test    /    1,689 tiles    /    "
FAR = "location/outside/over_5px"


def pct(v):
    return f"{100*v:.2f}%"


def model(p, i, x, y, size=19):
    color = (p.blue, p.red)[i]
    p.mark(x+7, y-7, 6, color, ("circle", "diamond")[i])
    p.text(x+25, y, LABELS[MODELS[i]], size, "Bold", color)


def frame(p, x, y, w, color, stroke=1.5):
    for a, b, c, d in ((0, 0, 1, 0), (1, 0, 1, 1), (1, 1, 0, 1), (0, 1, 0, 0)):
        p.line(x+a*w, y+b*w, x+c*w, y+d*w, color, stroke)


def heat(v):
    """Perceptually ordered luminance, one absolute scale for both tile grids."""
    palette = ((21, 43, 72), (27, 73, 118), (45, 109, 156), (92, 150, 184),
               (164, 187, 196), (235, 202, 155), (255, 221, 144), (255, 247, 205))
    z = scale(v, 0, .7, 0, 7)
    k = min(6, int(z))
    return "#" + "".join(f"{round(a+(b-a)*(z-k)):02X}" for a, b in zip(palette[k], palette[k+1]))


def atlas(c, r):
    grid = r["positions"]["grid"]
    n = r["coverage"]["new_fire"]["positives"]
    p = Sheet(c, 1, "Spatial coverage", "Both models detect more fire near the tile center",
              f"Each map shows recall (%) across {n:,} new fire pixels. Each cell pools one 8 × 8 block at the same position across test tiles.",
              dark=True, total=7)
    p.line(56, 177, 1384, 177)
    for i, (name, x) in enumerate(zip(MODELS, (57, 550))):
        model(p, i, x, 222, 21)
        for row in range(8):
            for col in range(8):
                left, top = x+57*col, 248+57*row
                v = grid[name][row][col]/grid["positives"][row][col]
                p.rect(left+1, top+1, 55, 55, heat(v))
                p.text(left+28.5, top+34, f"{v*100:.1f}", 16, "Mono",
                       WHITE if v < .27 else DARK, "c")
        frame(p, x+114, 362, 228, WHITE, 2.6)
    p.text(1058, 221, "RECALL BY POSITION", 17, "Mono", MID)
    for j, (zone, title) in enumerate(zip(ZONES, ("Central 32 × 32", "Outside the square"))):
        y = 277+202*j
        row = r["coverage"][zone]
        p.text(1058, y, title, 26, "Display")
        p.text(1058, y+32, f"{row['positives']:,} new fire pixels", 18, "Body", MID)
        for i, key in enumerate(MODELS):
            v = rates(row, key)["recall"]
            color = (ICE, EMBER)[i]
            yy = y+77+42*i
            p.mark(1066, yy-6, 6, color, ("circle", "diamond")[i])
            p.rect(1087, yy-12, 179, 11, "#233B54")
            p.rect(1087, yy-12, scale(v, 0, .50, 0, 179), 11, color)
            p.text(1382, yy+2, pct(v), 22, "Mono", color, "r")
    p.line(1058, 645, 1384, 645)
    p.text(1058, 676, "Bars run from 0 to 50%.", 16, color=MID)
    p.text(1058, 702, "White outlines mark the center.", 16, color=MID)
    for i in range(140):
        p.rect(57+5*i, 741, 5.2, 13, heat(i*.7/139))
    for j in range(8):
        p.text(57+100*j, 780, f"{10*j}%", 15, "Mono", MID, "l" if j == 0 else "c")
    p.text(810, 755, "Both maps use the same color scale.", 19, "Bold")
    support = [n for row in grid["positives"] for n in row]
    p.text(810, 784, f"Each cell contains {min(support):,} to {max(support):,} new fire pixels.", 17, color=MID)
    p.finish("The maps show positions within a tile. The same fire can appear in more than one tile.",
             SOURCE + "Clear today, observed tomorrow    /    Fixed raw cutoffs from 789 validation tiles")


def profile(c, r):
    rows = r["positions"]["rings"]
    pos = rows["positives"]
    p = Sheet(c, 2, "Distance to the tile edge", "Recall rises sharply in the innermost pixels",
              "We group pixels by distance to the nearest tile edge. Each column covers a two-pixel band from the edge inward.",
              total=7)
    x0, step, top, bottom = 142, 77, 261, 590
    mid = x0+8*step
    model(p, 0, 57, 200)
    model(p, 1, 294, 200)
    p.text(1378, 200, "NEW-FIRE RECALL   /   %", 16, "Mono", SUB, "r")
    p.rect(mid, top, 8*step, bottom-top, "#EFF5FC")
    p.text(x0+4*step, 244, "OUTER REGION", 16, "Mono", SUB, "c")
    p.text(mid+4*step, 244, "CENTRAL SQUARE", 16, "Mono", SUB, "c")
    for j in range(6):
        y = scale(j, 0, 5, bottom, top)
        p.line(x0, y, x0+16*step, y)
        p.text(122, y+6, f"{20*j}%", 16, "Mono", SUB, "r")
    p.line(mid, top, mid, bottom, "#8DA5BE", 1.5, [4, 4])
    for i, (key, color) in enumerate(zip(MODELS, (BLUE, ORANGE))):
        points = [(x0+(j+.5)*step, scale(tp/n, 0, 1, bottom, top))
                  for j, (tp, n) in enumerate(zip(rows[key], pos))]
        for (x, y), (a, b) in zip(points, points[1:]):
            p.line(x, y, a, b, color, 3, [7, 5] if i else None)
        for x, y in points:
            p.mark(x, y, 5 if i == 0 else 6, color, ("circle", "diamond")[i], WHITE, 2.6)
    for j, n in enumerate(pos):
        x = x0+(j+.5)*step
        p.text(x, 618, f"{2*j}–{2*j+1}", 16, "Mono", SUB, "c")
        p.text(x, 674, f"{n:,}", 16, "Mono", INK, "c")
        for i, (key, color) in enumerate(zip(MODELS, (BLUE, ORANGE))):
            p.text(x, 720+44*i, f"{100*rows[key][j]/n:.1f}", 18, "Mono", color, "c")
    p.text(58, 618, "Depth", 16, "Bold", SUB)
    p.line(56, 639, 1384, 639)
    p.text(58, 674, "Fires", 16, "Bold")
    for j, color in enumerate((BLUE, ORANGE)):
        p.mark(68, 714+44*j, 6, color, ("circle", "diamond")[j])
        p.text(86, 720+44*j, "%", 16, "Mono", color)
    p.finish("A depth of 0 is the outermost pixel. Both the local landscape and the fire pattern can change with depth.",
             SOURCE + "16 disjoint bands    /    60,758 new fire pixels    /    Points show pooled rates within each band")


def whisker(p, x, y, center, bounds, color, index):
    a, b = map(x, bounds)
    p.line(a, y, b, y, color, 2.3)
    for xx in (a, b):
        p.line(xx, y-4, xx, y+4, color, 1.6)
    p.mark(x(center), y, 5.2, color, ("circle", "diamond")[index])


def distance(c, r):
    p = Sheet(c, 3, "Distance to observed fire", "Both models missed all 7,324 distant outer positives",
              "Distance is measured to the nearest fire pixel in the current tile. Neighbors include the eight pixels beside or diagonal to a fire.",
              total=7)
    model(p, 0, 56, 202)
    model(p, 1, 290, 202)
    p.text(1384, 201, "NEW-FIRE RECALL   /   95% INTERVALS", 16, "Mono", SUB, "r")
    for panel, (key, title) in enumerate(zip(ZONES, ("Central 32 × 32", "Outside the square"))):
        left = 358+panel*532
        def x(v):
            return scale(v, 0, .80, left, left+352)
        p.text(left, 259, title, 24, "Display")
        for j in range(5):
            xx = x(.2*j)
            p.text(xx, 295, f"{20*j}%", 15, "Mono", SUB, "c")
            for band in range(3):
                p.line(xx, 363+145*band, xx, 433+145*band)
        for j, band in enumerate(BANDS[:3]):
            row = r["coverage"][key+"/"+band.split("/")[1]]
            y = 350+j*145
            p.text(left, y, f"{row['positives']:,} new fire pixels", 17, "Bold")
            for i, (name, color) in enumerate(zip(MODELS, (BLUE, ORANGE))):
                v = rates(row, name)["recall"]
                yy = y+34+33*i
                ci = row["models"][name]["recall_ci"]
                whisker(p, x, yy, v, ci, color, i)
                p.text(left+482, yy+6, pct(v), 20, "Mono", color, "r")
    for j, (k, title, detail) in enumerate(zip(BANDS[:3], ("Neighbor", "Up to 5 pixels", "Beyond 5 pixels"),
                                             ("Touching a fire pixel", "Excludes neighbors", "Within the same tile"))):
        y = 350+145*j
        p.line(56, y-36, 1384, y-36)
        p.text(56, y+2, title, 24, "Display")
        p.text(56, y+34, detail, 17, color=SUB)
        p.text(56, y+66, f"{r['coverage'][k]['positives']:,} positives", 17, "Mono", SUB)
    p.line(56, 741, 1384, 741)
    p.text(56, 784, "Distant outer pixels", 21, "Bold")
    for j, (name, color) in enumerate(zip(MODELS, (BLUE, ORANGE))):
        m = r["coverage"][FAR]["models"][name]
        p.text(358+532*j, 784, f"{LABELS[name]}   /   {m['tp']} hits, {m['fp']} false alerts", 18, "Bold", color)
    p.finish("Zero detections describe this sample at the fixed cutoffs. Resampling the same misses cannot rule out future detections.",
             SOURCE + "10,000 draws of linked tile groups    /    A positive is a pixel marked clear today and on fire tomorrow")


def gap(m, n):
    return (m["center_only"]-m["outer_only"])/n


def matched(c, r):
    b = r["matched"]
    n = b["positives"]
    p = Sheet(c, 4, "Matched views", "The same fire pixel is easier to detect in the center",
              f"We found {b['pairs']} pairs of overlapping tiles. Each pair shows the same local area in two different positions.",
              dark=True, total=7)
    p.line(56, 181, 1384, 181)
    p.text(56, 228, "HOW THE PAIRING WORKS", 17, "Mono", MID)
    p.text(680, 228, f"RECALL ON THE SAME {n:,} NEW FIRE PIXELS", 17, "Mono", MID)
    # Schematic of an admissible horizontal translation of 24 pixels.
    for x, label, px in ((58, "Central view", 32), (360, "Outer view", 8)):
        y, size = 272, 248
        p.rect(x, y, size, size, "#142F4E")
        p.rect(x+62, y+62, 124, 124, "#28547A")
        for i in range(1, 8):
            p.line(x+i*31, y, x+i*31, y+248, "#416180", .8)
            p.line(x, y+i*31, x+248, y+i*31, "#416180", .8)
        frame(p, x, y, size, "#738FAB")
        frame(p, x+62, y+62, 124, MID, 1.8)
        xx, yy = x+px*size/64, y+124
        frame(p, xx-18, yy-18, 36, "#FFB98A", 1.5)
        p.mark(xx, yy, 7, EMBER, "diamond", EMBER)
        p.text(x+124, 554, label, 20, "Bold", WHITE, "c")
    p.text(56, 600, "Illustration of one location in two crops", 17, "Body", MID)
    p.text(56, 653, f"{b['eligible']:,}", 32, "Display")
    p.text(56, 681, "Eligible positions", 16, "Body", MID)
    p.text(329, 653, f"{b['positive_pairs']} of {b['pairs']}", 32, "Display")
    p.text(329, 681, "Pairs with new fire pixels", 16, "Body", MID)
    p.line(644, 209, 644, 696)
    for i, name in enumerate(MODELS):
        m = b["models"][name]
        y = 291+i*220
        model(p, i, 680, y, 22)
        color = (ICE, EMBER)[i]
        for j, (label, field) in enumerate((("Center", "center_only"), ("Outer", "outer_only"))):
            yy = y+49+49*j
            v = (m["both"]+m[field])/n
            p.text(680, yy, label, 18, color=MID)
            p.rect(786, yy-17, 446, 18, "#253F5B")
            p.rect(786, yy-17, scale(v, 0, .50, 0, 446), 18, color)
            p.text(1381, yy, pct(v), 23, "Mono", color, "r")
        lo, hi = m["gap_ci"]
        p.text(680, y+153, f"Gap   +{gap(m, n)*100:.2f} pp", 21, "Bold")
        p.text(1382, y+153, f"95% interval   [{lo*100:.2f}, {hi*100:.2f}] pp", 18, "Mono", MID, "r")
    p.line(56, 717, 1384, 717)
    p.text(56, 757, "All 12 input layers match in the overlap. We also check that the next-day labels agree.", 21, "Bold")
    p.text(56, 790, "Bars run from 0 to 50%. The gap is center minus outer recall in percentage points (pp).", 17, color=MID)
    p.finish("A shifted crop also changes the wider context. The comparison cannot isolate the effect of position alone.",
             SOURCE + "One pair per linked group at most    /    10,000 paired draws    /    One-pixel rim excluded")


def outcomes(c, r):
    b = r["matched"]
    n = b["positives"]
    p = Sheet(c, 5, "Paired decisions", "Most changes favor the central view",
              f"Each of the {n:,} matched positive pixels belongs to exactly one group per model. Bar widths show each group’s share.",
              total=7)
    p.line(56, 181, 1384, 181)
    colors = ("#153969", "#346DC3", "#CD490F", "#DCE6F0")
    fields = ("both", "center_only", "outer_only", "neither")
    for i, title in enumerate(("Both views", "Center only", "Outer only", "Neither view")):
        x = 57+337*i
        p.rect(x, 213, 16, 16, colors[i])
        p.text(x+27, 228, title, 19, "Bold")
    for i, k in enumerate(MODELS):
        m = b["models"][k]
        y = 294+206*i
        p.text(56, y, LABELS[k], 24, "Display")
        p.text(1382, y, f"{m['center_only']+m['outer_only']:,} detections changed", 18, "Body", SUB, "r")
        left = 57
        for j, field in enumerate(fields):
            value = m[field]
            width = 1326*value/n
            p.rect(left, y+21, width, 50, colors[j])
            left += width
            x = 57+j*337
            p.text(x, y+116, f"{value:,}", 29, "Display", colors[j] if j < 3 else INK)
            p.text(x+104, y+115, pct(value/n), 19, "Mono", SUB)
        p.line(56, y+151, 1384, y+151)
    p.text(56, 704, "False alerts also rise in the center", 25, "Display")
    p.text(56, 738, f"Among {b['eligible']-n:,} matched negative pixels", 18, color=SUB)
    for i, name in enumerate(MODELS):
        m = b["models"][name]
        model(p, i, 657, 709+49*i)
        p.text(1382, 709+49*i, f"{m['center_fp']:,} central    /    {m['outer_fp']:,} outer", 19, "Mono", INK, "r")
    p.finish("The central view catches more positives, but it also triggers more alerts on pixels that remain clear.",
             SOURCE + "Same observed target in both views    /    The four outcomes count new fire pixels only")


def environment(c, r):
    p = Sheet(c, 6, "Environmental groups", "Recall varies across landscapes and weather",
              "For each factor we group whole test tiles by their median value. The two dividing points come from 14,979 training tiles.",
              total=7)
    model(p, 0, 57, 199)
    model(p, 1, 291, 199)
    p.text(1383, 199, "NEW-FIRE RECALL   /   95% INTERVALS", 16, "Mono", SUB, "r")
    for x0, label, align in ((56, "FACTOR   /   CUTS", "l"), (313, "LEVEL", "l"),
                             (500, "POSITIVES", "r"), (1225, "PROXIMITY", "r"), (1382, "FOUR-MODEL", "r")):
        p.text(x0, 252, label, 15, "Mono", SUB, align)
    def x(v):
        return scale(v, .15, .55, 553, 1056)
    for j in range(5):
        xx = x((15+10*j)/100)
        p.text(xx, 252, f"{15+10*j}%", 15, "Mono", SUB, "c")
        p.line(xx, 271, xx, 780)
    for j, (feature, title, unit) in enumerate((("wind", "Wind speed", "m/s"),
                                               ("elevation", "Elevation", "m"),
                                               ("ndvi", "Vegetation", "raw NDVI"))):
        y = 271+174*j
        p.line(56, y, 1384, y)
        p.text(56, y+52, title, 23, "Display")
        t = r["terciles"][feature]
        def display(k):
            return f"{t[k]:,.2f}".rstrip("0").rstrip(".")
        p.text(56, y+88, f"{display('lower')}   /   {display('upper')}", 17, "Mono", SUB)
        p.text(56, y+117, unit, 16, color=SUB)
        for a, level in enumerate(("low", "middle", "high")):
            yy = y+32+54*a
            row = r["coverage"][feature+"/"+level]
            p.text(313, yy+6, level.title(), 18, "Bold")
            p.text(500, yy+6, f"{row['positives']:,}", 18, "Mono", INK, "r")
            for i, (name, color) in enumerate(zip(MODELS, (BLUE, ORANGE))):
                v = rates(row, name)["recall"]
                whisker(p, x, yy-8+i*16, v, row["models"][name]["recall_ci"], color, i)
                p.text((1225, 1382)[i], yy+6, pct(v), 19, "Mono", color, "r")
    p.finish("Each factor covers the same 60,758 new fire pixels. These groups overlap across factors and cannot explain cause and effect.",
             SOURCE + "10,000 draws of 1,090 tile groups    /    Values equal to a cut enter the lower group")


def policy(c, r):
    p = Sheet(c, 7, "Spatial alert budgets", "A reserve finds more distant pixels but lowers F1",
              "We set aside at least 10% of each alert budget for distant outer candidates. The total number of alerts stays the same.",
              dark=True, total=7)
    p.text(56, 217, "DISTANT OUTER DETECTIONS   /   7,324 POSITIVES", 16, "Mono", MID)
    for j, (text, color) in enumerate((("Pooled", MID), ("With reserve", WHITE))):
        x0 = 788+240*j
        p.mark(x0, 210, 6.5, color, "circle" if j == 0 else "diamond", DARK if j == 0 else WHITE)
        p.text(x0+19, 217, text, 18, "Bold", color)
    for x0, label, align in ((56, "BUDGET", "l"), (220, "RULE", "l"), (393, "HITS", "r"),
                             (1014, "DISTANT OUTER R", "r"), (1187, "NEW-FIRE R", "r"), (1383, "OVERALL F1", "r")):
        p.text(x0, 267, label, 15, "Mono", MID, align)
    def x(v):
        return scale(v, 0, 600, 437, 831)
    for j in range(4):
        p.text(x(200*j), 267, str(200*j), 14, "Mono", MID, "c")
    for i, name in enumerate(MODELS):
        table = {(a["budget"], a["reserve"], a["group"]): a for a in r["budgets"][name]}
        y = 288+i*233
        p.line(56, y, 1384, y)
        model(p, i, 56, y+35, 20)
        for j, rate in enumerate((.01, .02)):
            yy = y+73+81*j
            p.text(57, yy+24, f"{rate:.0%}", 24, "Display")
            for t, (share, label) in enumerate(((0., "Pooled"), (.10, "Reserve"))):
                overall, new, far = [table[rate, share, k] for k in ("overall", "new_fire", FAR)]
                color = WHITE if t else MID
                v = far["tp"]
                a = yy+34*t
                p.text(220, a, label, 17, color=color)
                p.text(393, a, f"{v:.1f}" if v % 1 else f"{int(v)}", 18, "Mono", color, "r")
                p.line(x(0), a-6, x(600), a-6, "#374F69", 1.5)
                if v:
                    p.line(x(0), a-6, x(v), a-6, color, 3)
                p.mark(x(v), a-6, 5.5, color, "diamond" if t else "circle", color if t else DARK)
                for px, text in ((1014, pct(far["recall"])), (1187, pct(new["recall"])),
                                 (1383, f"{overall['f1']:.5f}")):
                    p.text(px, a, text, 18, "Mono", color, "r")
    p.line(56, 746, 1384, 746)
    p.text(56, 787, "R = recall. Distant outer candidates lie outside the central square and more than five pixels from fire.", 18, color=MID)
    p.finish("The reserve increases distant outer recall for both models. Overall F1 and new-fire recall fall at both budgets.",
             SOURCE + "Pooled over all observed pixels    /    Expected hits share ties    /    Exploratory policy comparison")


def render(data):
    register_fonts()
    out = io.BytesIO()
    c = Canvas(out, pagesize=(W, H), invariant=1, pageCompression=1)
    c.setTitle("Next-day wildfire spread | Spatial coverage and matched views")
    c.setSubject("New fire coverage in the official NDWS test set")
    c.setAuthor("NDWS research team")
    c.setCreator("NDWS spatial study")
    for page in (atlas, profile, distance, matched, outcomes, environment, policy):
        page(c, data)
    c.save()
    return out.getvalue()

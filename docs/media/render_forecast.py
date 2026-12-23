"""Render the README charts from the released validation scores and NDWS maps.
Run from the repository root with NumPy, Pillow and Matplotlib installed.
"""
from pathlib import Path
import argparse
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib import font_manager

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
TILE = 1370
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", type=Path, default=ROOT/"data/processed")
parser.add_argument("--tiles", type=Path, help="Optional public website /assets/tiles.js export")
args = parser.parse_args()
data = args.data
x = np.load(data/"val_x.npy", mmap_mode="r")[TILE]
with np.load(ROOT/"analysis/validation.npz") as bundle:
    y = bundle["target"][TILE]
    assert np.array_equal(x[11], bundle["previous"][TILE])
    scores = [bundle[k][TILE] for k in ("NDWS_v1", "trio_A1")]
W,H = 1280,512
def font(size, bold=False, mono=False):
    face = "DejaVu Sans Mono" if mono else "DejaVu Sans"
    return ImageFont.truetype(font_manager.findfont(font_manager.FontProperties(
        family=face,weight="bold" if bold else "normal")),size)

def text(draw,xy,s,size,color="#f3f6fa",bold=False,mono=False):
    draw.text(xy,s,font=font(size,bold,mono),fill=color,anchor="lt")

# Same score scale as website/source/map.js.
def heatmap(score):
    colors = np.array([[33,41,54],[72,65,90],[163,65,62],[239,88,30],[255,167,61],[255,246,172]])
    rgb = np.stack([np.interp(score,np.linspace(0,1,6),c) for c in colors.T],-1)
    return Image.fromarray(rgb.round().astype("uint8"))

orange = "#ff8045"

def explorer(path):
    import base64
    import json
    def decode(encoded, dtype="<f4"):
        return np.frombuffer(base64.b64decode(encoded,validate=True), dtype).reshape(-1,64,64)
    # Parse the public data as JSON without executing JavaScript.
    raw=path.read_text(encoding="utf8").strip()
    tiles=json.loads(raw.removeprefix("window.TILES=").rstrip(";"))
    image=Image.new("RGB",(1280,690),"#101216")
    d=ImageDraw.Draw(image)
    for col,title in enumerate(["Fire today","Proximity U-Net","Fire tomorrow"]):
        text(d,(36+col*288,30),title,26,bold=True)
    text(d,(921,30),"At cutoff 0.40120",25,"#bfc9d3")
    for i,(tile,hits,false) in enumerate([(291,62,35),(620,11,18)]):
        t=next(t for t in tiles if t["id"]==tile)
        z,*_,fire=decode(t["x"])
        actual=decode(t["y"],"i1")[0]
        score=decode(t["q"][0])[0]
        assert np.array_equal(actual,ty[tile]) and np.array_equal(fire,tx[tile,11])
        alert=score>=0.40120
        assert ((actual==1)&alert).sum()==hits and ((actual==0)&alert).sum()==false
        elev=(z-z.min())/max(1,float(np.ptp(z)))
        dy,dx=np.gradient(z/100)
        light=np.clip((dx+dy)*0.17+0.55,0,1)
        terrain=np.array([18,26,37])+(light*0.72+elev*0.28)[:,:,None]*[47,56,64]
        def mask(values):
            rgb=terrain.copy()
            rgb[values==1]=[255,106,48]
            rgb[values<0]=[152,148,171]
            return Image.fromarray(rgb.astype("uint8"))
        top=87+i*286
        for col,view in enumerate([mask(fire),heatmap(score),mask(actual)]):
            image.paste(view.resize((256,256),Image.Resampling.NEAREST),(36+col*288,top))
        text(d,(921,top+13),f"TEST  /  {tile}",24,orange,True,True)
        text(d,(918,top+68),f"{hits} of {(actual==1).sum()}",54,bold=True)
        text(d,(921,top+138),"fire pixels detected",26,"#d3dae0")
        text(d,(921,top+202),f"{false} false alarms",24,"#bfc9d3")
    image.save(OUT/"explorer.png",optimize=True)

# Aggregate recall values are from Table VIII of the official test paper.
# Same new-fire pixel in two translated windows from the official test set.
tx = np.load(data/"test_x.npy", mmap_mode="r")
ty = np.load(data/"test_y.npy", mmap_mode="r")
assert np.array_equal(tx[327,:,17:,15:],tx[315,:,:47,:49])
if args.tiles:
    explorer(args.tiles)
panel=Image.new("RGB",(1280,480),"#101216")
d=ImageDraw.Draw(panel)
for left,tile,row,col in [(32,327,21,23),(448,315,4,8)]:
    assert tx[tile,11,row,col]==0 and ty[tile,row,col]==1
    text(d,(left,31),f"TEST  /  {tile}    ·    ({row}, {col})",20,mono=True)
    mask=ty[tile]
    for r in range(64):
        for c in range(64):
            color=("#ff974f" if mask[r,c]==1 else "#536677" if mask[r,c]<0
                   else "#30445a" if 16<=r<48 and 16<=c<48 else "#1c2733")
            px,py=left+6*c,69+6*r
            d.rectangle((px,py,px+5,py+5),fill=color)
    d.rectangle((left+96,165,left+287,356),outline="#77c5d8",width=2)
    px,py=left+6*col+3,69+6*row+3
    d.ellipse((px-17,py-17,px+17,py+17),outline="white",width=3)
text(d,(875,34),"MATCHED VIEWS",20,orange,True,True)
text(d,(875,82),"New-fire recall",38,bold=True)
for y0,label,center,outer in [(156,"Proximity U-Net",44.15,12.26),(291,"Four models",44.70,18.21)]:
    text(d,(875,y0),label,24,bold=True)
    for dy,region,val,color in [(42,"Center",center,"#76d4df"),(78,"Outer",outer,orange)]:
        yy=y0+dy
        text(d,(875,yy),region,20,"#d6e4ef")
        d.rectangle((962,yy+3,1138,yy+14),fill="#30445a")
        d.rectangle((962,yy+3,962+round(val*3.52),yy+14),fill=color)
        text(d,(1150,yy),f"{val:.2f}%",20,bold=True)
text(d,(875,434),"0–50%   /   292 test pairs",20,"#b7cdd9",mono=True)
panel.save(OUT/"matched-views.png",optimize=True)

# Follow one pixel through both ensemble designs (paper Fig. 2).
overview = Image.new("RGB", (1280, 510), "#101216")
d = ImageDraw.Draw(overview)
d.line((640, 36, 640, 474), fill="#314758", width=2)
for side, title, names, tint in [
    (0, "Proximity U-Net", ["Seed 43", "Seed 44", "Seed 45"], "#82e4eb"),
    (1, "Four-model ensemble", ["Standard U-Net", "Density U-Net", "Direct U-Net", "SegFormer-B0"], orange),
]:
    left = side * 640 + 36
    text(d, (left, 36), title, 35, bold=True)
    text(d, (left, 95), "ONE DESIGN  /  THREE RUNS" if not side else "FOUR DESIGNS  /  EQUAL WEIGHTS", 20, tint, True, True)
    rows = [250 + (i-(len(names)-1)/2)*67 for i in range(len(names))]
    for cy, name in zip(rows, names):
        d.rounded_rectangle((left, cy-25, left+215, cy+25), 8, fill="#172c40")
        text(d, (left+16, cy-10), name, 22)
        d.line((left+215,cy,left+249,cy,left+249,250), fill=tint, width=3)
    d.line((left+249,250,left+337,250), fill=tint, width=3)
    d.polygon([(left+337,241),(left+350,250),(left+337,259)],fill=tint)
    text(d,(left+262,216),"Mean",20,tint,True)
    overview.paste(heatmap(scores[side]).resize((192,192),Image.Resampling.NEAREST), (left+365,154))
    d.ellipse((left+446,235,left+473,262),outline="#ffffff",width=2)
    text(d,(left,411),"SCORE AT (31, 31)",22,"#b7cdd9",mono=True)
    text(d,(left+355,399),f"{scores[side][31,31]:.5f}",40,tint,True)
overview.save(OUT/"ensembles.png",optimize=True)

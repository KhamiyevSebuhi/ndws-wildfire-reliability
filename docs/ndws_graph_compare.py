"""Compare paired continuations using validation only."""
import json
import numpy as np
from .ndws_32952_compare import BASE, MIX, OUT, read, measure, load_split, fire_distances, PREV_FIRE_IDX
from .ndws_32952_bootstrap import bootstrap

def main():
    runs = {"NDWS": BASE, "Mixed": MIX, "Mixed -> NDWS": OUT/"fine",
            "Mixed + 3": OUT/"plain_mixed", "Mixed + BandGraph": OUT/"graph_mixed"}
    x, y = load_split("val", "data/processed")
    prev = x[:, PREV_FIRE_IDX]
    dist = fire_distances(prev)
    h = np.array(read(BASE/"metrics.json")["holdout_tiles"])
    n = len(h)
    assert n == 625 and len(y) == 1877
    draws = np.vstack([np.ones(n), np.random.default_rng(42).multinomial(n, np.ones(n)/n, 2000)])
    new = (prev[h]==0) & (y[h]!=-1)
    far = new & (dist[h]>5) & np.isfinite(dist[h])
    estimates = {}
    results = {}
    lines = ["# NDWS və FireComp üzərində BandGraph", "",
        "Seed 42. Mixed modelinin 4-cü epoch çəkilərindən başlayaraq hər iki variantı 32 952 nümunə üzərində 3 epoch öyrətdik. U-Net üçün öyrənmə sürəti 0.0001, yeni qraf qatı üçün 0.001 oldu. Mixed -> NDWS variantında əlavə təlim yalnız NDWS üzərində aparıldı.",
        "", "1 252 validation nümunəsində AP-new ilə epoch seçildi. Cədvəldə qalan 625 nümunənin nəticələri verilib. Uzaq sahə bugünkü ocaqdan 5 pikseldən çox məsafədədir. Dörd günlük tarixçə yoxdur. Test istifadə edilməyib.", "",
        "| Model | Seçilən epoch | AP | AP-new | Uzaq AP-new | İlk 1%-də düzgün |",
        "|---|---:|---:|---:|---:|---:|"]
    for name, folder in runs.items():
        meta = read(folder/"metrics.json")
        assert np.array_equal(h, meta["holdout_tiles"])
        s = np.load(folder/"selected_by_ap_new/val_pred.npy", mmap_mode="r")
        m = measure(s[h],y[h],prev[h],dist[h])
        np.testing.assert_allclose(m["new"]["ap"],meta["holdout_ap_new"]["selected_by_ap_new"],atol=1e-7)
        epoch = meta["best_new_epoch"]
        history = [[t["train_loss"],t["val"]["loss"],t["val"]["selection_ap_new"]] for t in meta["history"]]
        results[name] = dict(epoch=epoch,holdout=m,full=measure(s,y,prev,dist),history=history)
        lines.append(f"| {name} | {epoch} | {m['all']['ap']:.5f} | {m['new']['ap']:.5f} | {m['far']['ap']:.5f} | {m['new']['hits']}/{m['new']['alerts']} |")
        print(lines[-1],flush=True)
        if name.startswith("Mixed"):
            estimates[name] = {}
            for k, mask in (("new",new),("far",far)):
                a = bootstrap(s[h],mask,y[h]==1,draws)
                np.testing.assert_allclose(a[0],m[k]["ap"],atol=1e-8)
                estimates[name][k] = a
    lines += ["","## BandGraph fərqi və 95% interval", "", "Eyni 625 nümunədən 2 000 dəfə cüt seçmə aparılıb. Hadisələr arasında asılılıq və fərqli seed-lərdən gələn qeyri-müəyyənlik ölçülməyib. Bu validation dəsti əvvəlki müqayisələrdə də istifadə edilib.", ""]
    for name in ("Mixed + 3","Mixed","Mixed -> NDWS"):
        for k in ("new","far"):
            diff = estimates["Mixed + BandGraph"][k]-estimates[name][k]
            lo, hi = np.percentile(diff[1:],[2.5,97.5])
            lines.append(f"- {name} ilə fərq ({k}) {diff[0]:+.5f} [{lo:+.5f}, {hi:+.5f}]")
    lines += ["", "## Əlavə təlim", "", "| Model | Epoch | Train loss | Validation loss | Seçim AP-new |", "|---|---:|---:|---:|---:|"]
    for name in ("Mixed + 3","Mixed + BandGraph"):
        for i,(tr,vl,ap) in enumerate(results[name]["history"],1):
            lines.append(f"| {name} | {i} | {tr:.6f} | {vl:.6f} | {ap:.6f} |")
    (OUT/"graph_compare.json").write_text(json.dumps(results,indent=2,allow_nan=False),encoding="utf8")
    (OUT/"graph_compare.md").write_text("\n".join(lines)+"\n",encoding="utf8")

if __name__ == "__main__":
    main()

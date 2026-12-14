"""Replay the hybrid and matched control and write the preregistered comparison."""
import csv
from pathlib import Path

from tools.phase5d.analyze import HIST_EDGES
from tools.phase5d.preflight import read_json, sha256
from tools.phase5f.analyze import verify
from tools.phase5f.preflight import config, write_json
from tools.phase5g.analyze import metrics
from tools.phase5g.preflight import registry
from tools.phase5h.preflight import CONFIG, CONTROL, ROOT, STUDY, archives

OUTPUT = Path("results/phase5h")
CONTEXT = (
    ("Standard U-Net", "runs/phase4_unet_focal_fp32_seed42"),
    ("Scratch ResNet18 U-Net", "runs/phase4_resnet18_unet_scratch_focal_fp32_seed42"),
    ("Pretrained SegFormer A1", "runs/phase5f/phase5f_a1_shared_lr_seed42"),
)


def main():
    preflight = read_json(ROOT / "preflight.json")
    smoke = read_json(ROOT / "smoke/report.json")
    assert archives() == preflight["archive"]
    assert sha256(CONFIG) == preflight["config_source_sha256"]
    cfg = config(CONFIG)
    entries = registry()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    control = verify(CONTROL, config(CONTROL / "config.yaml"), "Control", entries, preflight,
                     output=OUTPUT, study=None, epochs=11)
    candidate = verify(Path(cfg["run_dir"]), cfg, "Hybrid", entries, preflight,
                       output=OUTPUT, study=STUDY, epochs=11)
    assert control["parameters"] == 12505249 and candidate["parameters"] == preflight["parameters"]
    assert [row for row in entries if row.get("study") == STUDY] == [
        read_json(Path(cfg["run_dir"], "provenance.json"))]
    assert read_json(Path(cfg["run_dir"], "provenance.json"))["initialization"] == "imagenet1k_v1"
    c, h = metrics(control), metrics(candidate)
    delta = {k: h[k] - c[k] for k in h}
    gates = dict(overall_ap=delta["overall_ap"] >= .020, new_fire_ap=delta["new_fire_ap"] >= -.010,
                 recall_at_1pct=delta["budget_0.01_recall"] > 0)
    context = []
    for label, path in CONTEXT:
        row = read_json(Path(path, "provenance.json"))
        context.append(dict(label=label, overall_ap=row["validation"]["auc_pr"],
                            realized_epochs=row["epochs_completed"], optimizer_updates=row["optimizer_steps"],
                            experiment=row["run_id"]))
    write_json(OUTPUT / "summary.json", dict(
        initialization=preflight, smoke=smoke, runs=[control, candidate], delta=delta, gates=gates,
        promising=all(gates.values()), contextual=context, histogram_edges=HIST_EDGES.tolist()))
    rows = [dict(arm=row["arm"], run_id=row["run_id"], config_sha256=row["config_sha256"],
                 receipt=row["receipt"], parameters=row["parameters"], **measurements)
            for row, measurements in ((control, c), (candidate, h))]
    with (OUTPUT / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(dict(delta={k: delta[k] for k in ("overall_ap", "new_fire_ap", "budget_0.01_recall")}, gates=gates),
          flush=True)


if __name__ == "__main__":
    main()

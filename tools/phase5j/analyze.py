"""Replay the two ResNet18 validation checkpoints and report matched differences."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tools.phase5d.analyze import HIST_EDGES
from tools.phase5d.preflight import read_json, sha256
from tools.phase5f.analyze import verify
from tools.phase5f.preflight import config, write_json
from tools.phase5g.analyze import metrics
from tools.phase5g.preflight import registry
from tools.phase5i.preflight import verify_archive
from tools.phase5j.preflight import CONFIG, CONTROL, ROOT, STUDY

OUTPUT = Path("results/phase5j")
CONTEXT = (
    ("Standard U-Net", "runs/phase4_unet_focal_fp32_seed42"),
    ("Scratch ResNet18 U-Net", "runs/phase4_resnet18_unet_scratch_focal_fp32_seed42"),
    ("Independent hybrid", "runs/phase5h/phase5h_resnet18_hybrid_unet_seed42"),
    ("Pretrained SegFormer A1", "runs/phase5f/phase5f_a1_shared_lr_seed42"),
)


def main():
    preflight = read_json(ROOT / "preflight.json")
    smoke = read_json(ROOT / "smoke_report.json")
    assert verify_archive() == preflight["archive"]
    assert sha256(CONFIG) == preflight["config_source_sha256"]
    cfg = config(CONFIG)
    entries = registry()
    candidate_run = Path(cfg["run_dir"])
    provenance = read_json(candidate_run / "provenance.json")
    assert [r for r in entries if r.get("study") == STUDY] == [provenance]
    assert provenance["initialization"] == "imagenet1k_v1"
    assert provenance["source_sha256"] == preflight["source_sha256"]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    control = verify(CONTROL, config(CONTROL / "config.yaml"), "Shared LR", entries, preflight,
                     output=OUTPUT, study=None, epochs=11)
    candidate = verify(candidate_run, cfg, "Differential LR", entries, preflight,
                       output=OUTPUT, study=STUDY, epochs=11)
    assert control["parameters"] == candidate["parameters"] == 12505249
    c, d = metrics(control), metrics(candidate)
    delta = {k: d[k] - c[k] for k in d}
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
        supports_replication=all(gates.values()), contextual=context, histogram_edges=HIST_EDGES.tolist()))
    rows = [dict(arm=row["arm"], run_id=row["run_id"], config_sha256=row["config_sha256"],
                 receipt=row["receipt"], parameters=row["parameters"], **measurements)
            for row, measurements in ((control, c), (candidate, d))]
    with (OUTPUT / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig, axis = plt.subplots(figsize=(6.7, 3.65), layout="constrained")
    axis.axhline(context[0]["overall_ap"], color="#595959", linestyle=":", linewidth=.9,
                 label="Standard U-Net (context)")
    for row, color in ((control, "#393939"), (candidate, "#0072B2")):
        history = row["trajectory"]
        axis.plot([e["epoch"] for e in history], [e["val"]["auc_pr"] for e in history],
                  color=color, label=row["arm"])
        axis.scatter(row["best_epoch"], row["overall"]["auc_pr"], color=color, zorder=3)
    axis.set(xlabel="Completed epoch (468 optimizer updates each)", ylabel="Overall average precision",
             title="Validation AP for ResNet18 U-Net fine-tuning", xticks=[1, 3, 5, 7, 9, 11])
    axis.legend(frameon=False, fontsize=8)
    fig.savefig(OUTPUT / "validation_convergence.pdf")
    plt.close(fig)
    print(dict(delta={k: delta[k] for k in ("overall_ap", "new_fire_ap", "budget_0.01_recall")}, gates=gates),
          flush=True)


if __name__ == "__main__":
    main()

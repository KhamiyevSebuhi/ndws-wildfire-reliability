"""Replay the six paired SegFormer checkpoints and summarize seed-to-seed variation."""
import csv
from pathlib import Path
from statistics import mean, stdev

from tools.phase5d.preflight import read_json, sha256
from tools.phase5f.analyze import verify
from tools.phase5f.preflight import config, write_json
from tools.phase5g.preflight import CONFIGS, ROOT, SEEDS, STUDY, registry, scratch_run, verify_archives

OUTPUT = Path("results/phase5g")


def metrics(row):
    values = dict(
        overall_ap=row["overall"]["auc_pr"], new_fire_ap=row["new_fire"]["auc_pr"],
        best_epoch=row["best_epoch"], optimizer_updates=row["optimizer_updates"],
        wall_seconds=row["wall_seconds"], mean_epoch_seconds=row["mean_epoch_seconds"],
        training_tiles_per_second=row["training_tiles_per_second"],
        end_to_end_tiles_per_second=row["end_to_end_tiles_per_second"],
        peak_gpu_allocated_mib=row["peak_gpu_allocated_mib"], peak_gpu_reserved_mib=row["peak_gpu_reserved_mib"],
        peak_host_working_set_mib=row["peak_host_working_set_mib"], float16_delta_ap=row["float16_delta_ap"],
    )
    for key in ("precision", "recall", "f1", "tp", "fp", "fn"):
        values[f"fixed_0.5_{key}"] = row["overall"][key]
    for fraction, budget in row["alert_budgets"].items():
        for key in ("precision", "recall", "f1", "tp", "fp", "fn"):
            values[f"budget_{fraction}_{key}"] = budget[key]
        for key in ("mean", "median", "p95", "max"):
            values[f"budget_{fraction}_tile_fp_{key}"] = budget["false_alert_pixels_per_tile"][key]
    return values


def summarize(rows):
    return {key: dict(mean=mean(row[key] for row in rows), sample_sd=stdev(row[key] for row in rows))
            for key in rows[0]}


def screen(record):
    return dict(overall_ap=record["overall_ap"] >= .020, new_fire=record["new_fire_ap"] >= -.010,
                recall_at_1pct=record["budget_0.01_recall"] >= .050)


def write_csv(filename, rows):
    with (OUTPUT / filename).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def build_comparison(rows, preflight):
    by_arm = {arm: {row["seed"]: metrics(row) for row in rows if row["arm"] == arm}
              for arm in ("Scratch", "Pretrained")}
    scratch = by_arm["Scratch"]
    pretrained = by_arm["Pretrained"]
    deltas = [{key: pretrained[seed][key] - scratch[seed][key] for key in scratch[seed]} for seed in SEEDS]
    delta_summary = summarize(deltas)
    gates = [screen(record) for record in deltas]
    pair_rows = [{"seed": seed, **delta, **{f"gate_{k}": v for k, v in gate.items()}, "all_gates": all(gate.values())}
                 for seed, delta, gate in zip(SEEDS, deltas, gates, strict=True)]
    favored = {}
    for key in ("overall_ap", "new_fire_ap", "budget_0.01_recall"):
        favored[key] = dict(pretrained=sum(row[key] > 0 for row in deltas),
                            scratch=sum(row[key] < 0 for row in deltas),
                            ties=sum(row[key] == 0 for row in deltas))
    context = []
    with Path("results/phase4_multiseed_runs.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["model"] in ("A", "C", "D"):
                context.append(dict(model=row["name"], seed=int(row["seed"]),
                                    overall_ap=float(row["auc_pr"]), epochs=int(row["epochs"]),
                                    optimizer_updates=int(row["updates"])))
    write_json(OUTPUT / "summary.json", dict(
        initialization=preflight, runs=rows, per_model_summary={
            arm: summarize(list(values.values())) for arm, values in by_arm.items()},
        paired_differences=pair_rows, paired_summary=delta_summary, direction_counts=favored,
        paired_mean_gates=screen({key: value["mean"] for key, value in delta_summary.items()}),
        contextual_references=context,
    ))
    write_csv("per_run.csv", [dict(seed=row["seed"], arm=row["arm"], run_id=row["run_id"],
                                   config_sha256=row["config_sha256"], receipt=row["receipt"],
                                   parameters=row["parameters"], **metrics(row)) for row in rows])
    write_csv("paired_differences.csv", pair_rows)
    for key in favored:
        print(key, delta_summary[key], favored[key], flush=True)


def main():
    preflight = read_json(ROOT / "preflight.json")
    entries = registry()
    assert verify_archives(entries) == preflight["archived_runs"]
    OUTPUT.mkdir(exist_ok=True)
    rows = []
    for seed in SEEDS:
        earlier = scratch_run(seed)
        cfg = config(earlier / "config.yaml")
        policy = preflight["seeds"][str(seed)]
        row = verify(earlier, cfg, "Scratch", entries, policy, output=OUTPUT,
                     check_scratch_order=seed != 42)
        rows.append(dict(row, seed=seed, arm="Scratch"))
        path = CONFIGS.get(seed, Path("configs/phase5f/a1.yaml"))
        assert sha256(path) == policy["config_source_sha256"]
        cfg = config(path)
        row = verify(Path(cfg["run_dir"]), cfg, "A1", entries, policy, output=OUTPUT,
                     study=STUDY if seed != 42 else "phase5f_pretrained_segformer")
        rows.append(dict(row, seed=seed, arm="Pretrained"))
        for observed in rows[-2:]:
            original = next((item for item in preflight["archived_runs"]
                             if item["run_id"] == observed["run_id"]), None)
            if original:
                assert read_json(Path(observed["receipt"]))["sha256"] == original["sha256"]
            print(f"Verified {observed['arm']} seed {seed}", flush=True)
    build_comparison(rows, preflight)
    comparator = next(r for r in entries if r["run_id"] == "phase4_resnet18_unet_pretrained_focal_fp32_seed42")
    write_json(OUTPUT / "hybrid_status.json", dict(
        status="blocked_at_licensing_gate", upstream_revision="9453fe48209c4626b29e35e61bab93b61212c4b1",
        project_code_license="No documented code license found",
        record="docs/phase5g_hybrid_license.md", implementation_complete=False,
        synthetic_test="not_run", real_smoke_test="not_run", official_run="not_run",
        archived_comparator=dict(run_id=comparator["run_id"], score_scope="validation",
                                 overall_ap=comparator["validation"]["auc_pr"],
                                 epochs=comparator["epochs_completed"], best_epoch=comparator["best_epoch"],
                                 optimizer_updates=comparator["optimizer_steps"]),
    ))


if __name__ == "__main__":
    main()

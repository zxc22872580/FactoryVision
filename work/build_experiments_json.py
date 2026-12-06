# -*- coding: utf-8 -*-
"""Collect the Stage 3 architecture/resolution experiments into one record.

Everything the report says about these experiments is read from here, so the
prose can never drift from what was actually measured. Nothing is typed by
hand: the training runs come from stage3_sweep.json, the submitted baseline
from stage3_val_results.json, and the two inference sweeps from the
stage3_infer_tuning*.json files tune_infer.py wrote.
"""
import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs", "stage3_experiments.json")


def ultra_best(run_dir):
    """Ultralytics' own best mAP50 for a run, for the train-vs-score split."""
    p = os.path.join(HERE, run_dir, "results.csv")
    if not os.path.exists(p):
        return None
    rows = list(csv.DictReader(open(p)))
    k = [c for c in rows[0] if "mAP50(" in c][0]
    return {"epochs_run": len(rows),
            "best_map50": max(float(r[k]) for r in rows),
            "best_epoch": int(max(rows, key=lambda r: float(r[k]))["epoch"])}


def jload(name):
    p = os.path.join(HERE, "outputs", name)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def main():
    R = jload("stage3_val_results.json")
    sweep = jload("stage3_sweep.json") or []
    base = R["validation"]["map50"]

    runs = [{
        "name": "yolov8s_640 (提交版)",
        "arch": "YOLOv8s", "imgsz": R["imgsz"], "epochs": 100, "batch": 8,
        "map50_ours": base, "delta": 0.0,
        "per_class_ap50": {c: v["ap50"]
                           for c, v in R["validation"]["per_class"].items()},
        "ultralytics": ultra_best(os.path.join("stage3_runs", "yolov8s_640")),
        "submitted": True,
    }]
    for r in sweep:
        runs.append({
            "name": r["name"],
            "arch": r["weights"].replace(".pt", ""),
            "imgsz": r["imgsz"], "epochs": r["epochs"], "batch": r["batch"],
            "map50_ours": r["map50_ours"],
            "delta": r["map50_ours"] - base,
            "per_class_ap50": r["per_class_ap50"],
            "latency_ms": r.get("latency_ms"),
            "train_hours": (r.get("train_seconds") or 0) / 3600.0,
            "sec_per_epoch": r.get("sec_per_epoch"),
            "ultralytics": ultra_best(os.path.join("stage3_sweep", r["name"])),
            "submitted": False,
        })

    def infer(name):
        d = jload(name)
        if d is None:
            return None
        # the imgsz scan is the first block tune_infer.py records
        seen, scan = set(), []
        for x in d["all"]:
            if x["imgsz"] in seen:
                continue
            seen.add(x["imgsz"])
            scan.append({"imgsz": x["imgsz"], "map50": x["map50"]})
        return {"weights": d["weights"], "n_configs": len(d["all"]),
                "imgsz_scan": sorted(scan, key=lambda x: x["imgsz"]),
                "best": {k: d["best"][k]
                         for k in ("imgsz", "conf", "iou", "map50")}}

    rec = {
        "baseline_map50": base,
        "runs": runs,
        "inference_tuning": {
            "submitted": infer("stage3_infer_tuning.json"),
            "yolo11s_512": infer("stage3_infer_tuning_11s512.json"),
        },
        "gpu": "NVIDIA GeForce GTX 1650 Ti (4 GB)",
    }
    json.dump(rec, open(OUT, "w", encoding="utf-8"), indent=1,
              ensure_ascii=False)
    print("-> %s" % OUT)
    for r in runs:
        print("  %-22s %.4f  (%+.4f)  ultra_best=%s"
              % (r["name"], r["map50_ours"], r["delta"],
                 r["ultralytics"]["best_map50"] if r["ultralytics"] else "-"))
    for k, v in rec["inference_tuning"].items():
        if v:
            print("  infer[%s]: %d configs, best imgsz=%d -> %.4f"
                  % (k, v["n_configs"], v["best"]["imgsz"], v["best"]["map50"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

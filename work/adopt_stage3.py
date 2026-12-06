# -*- coding: utf-8 -*-
"""Adopt a sweep run as the Stage 3 benchmark checkpoint, end to end.

    python adopt_stage3.py --name yolo11s_512_long
    python adopt_stage3.py --name yolo11s_512_long --dry_run

Everything downstream of the checkpoint is regenerated from it, so the
report can never drift from the weights that are actually submitted:

  1. src/common.py INPUT_SIZE  <- the run's imgsz (the single place that
     stage3_detect.py reads, so inference matches training)
  2. Team13_Stage3/stage3_model.pt  <- the run's best.pt
  3. outputs/stage3_train_config.json  <- rebuilt from the sweep record
  4. run_stage3_eval.py   -> outputs/stage3_val_results.json + figures
  5. make_stage3_report.py -> Team13_Stage3/stage3_report.pdf
  6. package_stage.py      -> Team13_Stage3/config.json + README.md
  7. make_final_report.py  -> Team13_Final_Report.pdf
  8. Team13_Stage3.zip     <- rezipped from the folder
  9. check_submission.py + the official validator

A run that scores no better than the checkpoint already submitted is
refused unless --force is given.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PKG = os.path.join(ROOT, "Team13_Stage3")
SWEEP = os.path.join(HERE, "outputs", "stage3_sweep.json")
TCFG = os.path.join(HERE, "outputs", "stage3_train_config.json")
SUMMARY = os.path.join(HERE, "outputs", "stage3_val_results.json")
DATA_ROOT = os.environ.get(
    "FACTORYVISION_DATA",
    r"C:\Users\zxc22\OneDrive\桌面\中興大學\電腦視覺\期末"
    r"\FactoryVision_STUDENT_PUBLIC\STUDENT_PUBLIC")

DETECTOR_NAMES = {
    "yolov8s.pt": ("YOLOv8s", "CSPDarknet (YOLOv8s)"),
    "yolo11s.pt": ("YOLO11s", "C3k2 / C2PSA backbone (YOLO11s)"),
    "yolo11m.pt": ("YOLO11m", "C3k2 / C2PSA backbone (YOLO11m)"),
    "yolov9s.pt": ("YOLOv9s", "GELAN (YOLOv9s)"),
    "yolov10s.pt": ("YOLOv10s", "CSPNet + PSA, NMS-free head (YOLOv10s)"),
    "yolo12s.pt": ("YOLO12s", "Area-attention backbone (YOLO12s)"),
    "yolo26s.pt": ("YOLO26s", "YOLO26s backbone"),
    "yolo26m.pt": ("YOLO26m", "YOLO26m backbone"),
    "rtdetr-l.pt": ("RT-DETR-L", "HGNetv2 + hybrid encoder (RT-DETR-L)"),
}


def sh(cmd, label):
    print("\n$ " + " ".join(cmd[:2]) + " ...", flush=True)
    r = subprocess.run(cmd, cwd=HERE)
    if r.returncode != 0:
        print("[FAILED] %s (exit %d)" % (label, r.returncode))
        sys.exit(r.returncode)
    print("[ok] " + label, flush=True)


def effective_optimizer(name, passed):
    """Ultralytics' optimizer='auto' ignores lr0 and picks its own; recover
    what it actually used from whichever sweep log recorded this run."""
    if passed != "auto":
        return passed
    pat = re.compile(r"(AdamW?|SGD|RMSProp)\(lr=([\d.e-]+)")
    for log in sorted(f for f in os.listdir(HERE) if f.endswith(".log")):
        try:
            txt = open(os.path.join(HERE, log), encoding="utf-8",
                       errors="replace").read()
        except OSError:
            continue
        i = txt.find("[run] " + name + " ")
        if i < 0:
            continue
        m = pat.search(txt, i)
        if m:
            return "auto -> %s(lr=%s)" % (m.group(1), m.group(2))
    return "auto (Ultralytics 自動選擇，未能從 log 取回實際值)"


def set_input_size(imgsz, dry):
    p = os.path.join(PKG, "src", "common.py")
    src = open(p, encoding="utf-8").read()
    new, n = re.subn(r"^INPUT_SIZE = \d+", "INPUT_SIZE = %d" % imgsz, src,
                     count=1, flags=re.M)
    if n != 1:
        print("[FAILED] 在 %s 找不到 INPUT_SIZE" % p)
        sys.exit(1)
    if new == src:
        print("[ok] INPUT_SIZE 已經是 %d" % imgsz)
        return
    print("[set] INPUT_SIZE -> %d  (%s)" % (imgsz, p))
    if not dry:
        open(p, "w", encoding="utf-8", newline="\n").write(new)


def rezip(dry):
    zp = os.path.join(ROOT, "Team13_Stage3.zip")
    print("[zip] %s" % zp)
    if dry:
        return
    tmp = zp + ".new"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for base, _dirs, files in os.walk(PKG):
            for fn in sorted(files):
                full = os.path.join(base, fn)
                rel = os.path.relpath(full, ROOT).replace("\\", "/")
                z.write(full, rel)
    os.replace(tmp, zp)
    with zipfile.ZipFile(zp) as z:
        print("      %d files, %.1f MB"
              % (len(z.namelist()), os.path.getsize(zp) / 1e6))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="sweep experiment name")
    ap.add_argument("--data_root", default=DATA_ROOT)
    ap.add_argument("--force", action="store_true",
                    help="adopt even if it is not better than the current one")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()

    recs = json.load(open(SWEEP, encoding="utf-8"))
    rec = next((r for r in recs if r["name"] == a.name), None)
    if rec is None:
        print("找不到實驗 %r。有的是: %s"
              % (a.name, ", ".join(r["name"] for r in recs)))
        return 2

    cur = json.load(open(SUMMARY, encoding="utf-8"))["validation"]["map50"]
    print("目前繳交: mAP@0.5 = %.4f" % cur)
    print("要採用  : %s  mAP@0.5 = %.4f  (%+.4f)"
          % (rec["name"], rec["map50_ours"], rec["map50_ours"] - cur))
    if rec["map50_ours"] <= cur and not a.force:
        print("\n沒有變好，不換。真要換請加 --force")
        return 1
    if not os.path.exists(rec["best_weights"]):
        print("\n找不到權重: %s" % rec["best_weights"])
        return 1

    det, backbone = DETECTOR_NAMES.get(
        rec["weights"], (rec["weights"].replace(".pt", ""), rec["weights"]))
    opt = effective_optimizer(rec["name"], rec.get("optimizer", "auto"))

    # 1. inference 的 imgsz 必須跟訓練一致
    set_input_size(rec["imgsz"], a.dry_run)

    # 2. checkpoint
    dst_ck = os.path.join(PKG, "stage3_model.pt")
    print("[copy] %s -> stage3_model.pt (%.1f MB)"
          % (rec["best_weights"], os.path.getsize(rec["best_weights"]) / 1e6))
    if not a.dry_run:
        shutil.copyfile(rec["best_weights"], dst_ck)

    # 3. training config，報告和 config.json 都從這裡長出來
    tcfg = {
        "detector": det, "backbone": backbone,
        "pretrained_source": "Ultralytics %s COCO-pretrained weights (%s)"
                             % (det, rec["weights"]),
        "imgsz": rec["imgsz"], "epochs": rec["epochs"], "batch": rec["batch"],
        "patience": rec["epochs"],
        "optimizer": rec.get("optimizer", "auto"),
        "optimizer_effective": opt,
        "lr0": rec.get("lr0"), "lrf": rec.get("lrf"),
        "cos_lr": rec.get("cos_lr", False), "seed": 42,
        "augmentation": dict(rec["aug"],
                             close_mosaic=rec.get("close_mosaic", 20)),
        "sweep_run": rec["name"],
        "train_seconds": rec.get("train_seconds"),
        "sec_per_epoch": rec.get("sec_per_epoch"),
        "peak_vram_mb": rec.get("peak_vram_mb"),
        "device": rec.get("device"),
    }
    print("[write] outputs/stage3_train_config.json  (%s, %s)" % (det, opt))
    if not a.dry_run:
        json.dump(tcfg, open(TCFG, "w", encoding="utf-8"), indent=1,
                  ensure_ascii=False)

    if a.dry_run:
        print("\n--dry_run：到此為止，沒有真的改任何東西")
        return 0

    # 4-9. 全部重新長一次
    sh([sys.executable, "-u", "run_stage3_eval.py", "--weights", dst_ck,
        "--data_root", a.data_root, "--imgsz", str(rec["imgsz"]),
        "--data_yaml", os.path.join(HERE, "det_dataset",
                                    "factoryvision.yaml")],
       "validation 重新評估 + 圖表")
    sh([sys.executable, "-u", "make_stage3_report.py"], "stage3_report.pdf")
    sh([sys.executable, "-u", "package_stage.py", "--stage", "3",
        "--checkpoint", dst_ck, "--summary", SUMMARY,
        "--train_config", TCFG], "config.json + README.md")
    sh([sys.executable, "-u", "make_final_report.py"],
       "Team13_Final_Report.pdf")
    rezip(False)
    sh([sys.executable, "-u", "check_submission.py", "--stage", "3",
        "--submission", PKG,
        "--sample_dir", os.path.join(HERE, "mock_det")], "自己的檢查器")
    sh([sys.executable, "-u", "validate_submission_official.py",
        "--stage", "3", "--submission", PKG], "官方驗證器")

    new = json.load(open(SUMMARY, encoding="utf-8"))["validation"]["map50"]
    print("\n" + "=" * 60)
    print("Stage 3 已換成 %s" % rec["name"])
    print("  mAP@0.5  %.4f -> %.4f  (%+.4f)" % (cur, new, new - cur))
    print("  重新量到的值跟 sweep 記錄的 %.4f %s"
          % (rec["map50_ours"],
             "一致" if abs(new - rec["map50_ours"]) < 1e-6 else "不一致（要查）"))
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())

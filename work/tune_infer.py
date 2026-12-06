# -*- coding: utf-8 -*-
"""Inference-side tuning for a finished Stage 3 checkpoint.

    python tune_infer.py --weights ../Team13_Stage3/stage3_model.pt

Training is the expensive part; once a checkpoint exists, re-scoring it under
different *fixed* inference settings costs seconds. This sweeps the three
knobs the submission is allowed to fix (p.349: one preprocessing pipeline,
applied identically to every input) and prints what each is worth:

    imgsz   the size every image is letterboxed to
    conf    the score floor below which detections are dropped
    iou     the NMS IoU threshold

This is NOT test-time augmentation: nothing is averaged over transforms, and
exactly one setting ends up in the submission. p.310 forbids TTA/ensemble,
not choosing a threshold on the validation split.

Treat small wins with suspicion -- the hidden benchmark is 270 *different*
images, so a +0.002 that comes from one lucky box is noise, not a gain.
"""
import argparse
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "Team13_Stage3", "src"))

from common import CLASS_ORDER, list_images, load_ground_truth, set_seed  # noqa: E402
import evaluate as EV  # noqa: E402


def predict(model, paths, imgsz, conf, iou, max_det, dev):
    preds = {}
    for i in range(0, len(paths), 8):
        chunk = paths[i:i + 8]
        res = model.predict(chunk, imgsz=imgsz, conf=conf, iou=iou,
                            max_det=max_det, device=dev, verbose=False)
        for p, r in zip(chunk, res):
            iid = os.path.splitext(os.path.basename(p))[0]
            out = []
            if r.boxes is not None and len(r.boxes):
                xyxy = r.boxes.xyxy.cpu().numpy()
                cf = r.boxes.conf.cpu().numpy()
                cl = r.boxes.cls.cpu().numpy().astype(int)
                for j in range(len(cf)):
                    out.append((int(cl[j]), float(cf[j]),
                                *[float(v) for v in xyxy[j]]))
            preds[iid] = out
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data_root", default=os.environ.get(
        "FACTORYVISION_DATA",
        r"C:\Users\zxc22\OneDrive\桌面\中興大學\電腦視覺\期末"
        r"\FactoryVision_STUDENT_PUBLIC\STUDENT_PUBLIC"))
    ap.add_argument("--imgsz", default="416,512,576,640,704",
                    help="comma separated inference sizes")
    ap.add_argument("--conf", default="0.001,0.0025,0.005,0.01")
    ap.add_argument("--iou", default="0.5,0.6,0.7")
    ap.add_argument("--max_det", type=int, default=100)
    ap.add_argument("--baseline", type=float, default=None,
                    help="mAP to compare against, e.g. the submitted 0.7419")
    ap.add_argument("--out", default=os.path.join(HERE, "outputs",
                                                  "stage3_infer_tuning.json"))
    a = ap.parse_args()

    sys.path.insert(0, HERE)
    from stage3_sweep import load_model

    set_seed(42)
    dev = 0 if (torch.cuda.is_available() and torch.cuda.device_count()) else "cpu"
    det = os.path.join(a.data_root, "detection", "validation")
    paths = list_images(os.path.join(det, "images"))
    gt = load_ground_truth(os.path.join(det, "annotations_voc"))
    model = load_model(a.weights)
    print("checkpoint: %s" % a.weights)
    print("validation : %d images, %d gt boxes\n"
          % (len(paths), sum(len(v["boxes"]) for v in gt.values())))

    sizes = [int(s) for s in a.imgsz.split(",")]
    confs = [float(s) for s in a.conf.split(",")]
    ious = [float(s) for s in a.iou.split(",")]
    recs = []

    # 1. imgsz first, at the submitted conf/iou
    print("=== inference imgsz (conf=%g, iou=%g) ===" % (confs[0], ious[1]))
    for s in sizes:
        t0 = time.time()
        p = predict(model, paths, s, confs[0], ious[1], a.max_det, dev)
        r = EV.evaluate_detections(gt, p, iou_thr=0.5)
        ms = (time.time() - t0) / len(paths) * 1000
        recs.append({"imgsz": s, "conf": confs[0], "iou": ious[1],
                     "map50": r["map50"], "latency_ms": ms,
                     "per_class_ap50": {k: v["ap50"]
                                        for k, v in r["per_class"].items()}})
        print("  imgsz %4d  mAP=%.4f  %5.1f ms%s"
              % (s, r["map50"], ms,
                 "" if a.baseline is None
                 else "   (%+.4f)" % (r["map50"] - a.baseline)))

    best_s = max(recs, key=lambda r: r["map50"])["imgsz"]
    print("\n  -> 最佳 imgsz = %d" % best_s)

    # 2. conf x iou at that imgsz
    print("\n=== conf x NMS iou (imgsz=%d) ===" % best_s)
    print("  %-8s" % "conf" + "".join("  iou=%-6.2f" % i for i in ious))
    for c in confs:
        row = []
        for i in ious:
            p = predict(model, paths, best_s, c, i, a.max_det, dev)
            r = EV.evaluate_detections(gt, p, iou_thr=0.5)
            recs.append({"imgsz": best_s, "conf": c, "iou": i,
                         "map50": r["map50"],
                         "per_class_ap50": {k: v["ap50"]
                                            for k, v in r["per_class"].items()}})
            row.append(r["map50"])
        print("  %-8g" % c + "".join("  %.4f    " % v for v in row))

    best = max(recs, key=lambda r: r["map50"])
    print("\n" + "=" * 62)
    print("最佳設定: imgsz=%d conf=%g iou=%g  ->  mAP@0.5 = %.4f"
          % (best["imgsz"], best["conf"], best["iou"], best["map50"]))
    if a.baseline is not None:
        print("  相對 %.4f 的差距: %+.4f" % (a.baseline,
                                           best["map50"] - a.baseline))
    sub = next(r for r in recs
               if r["imgsz"] == best_s and r["conf"] == confs[0]
               and r["iou"] == ious[1])
    gain = best["map50"] - sub["map50"]
    print("  相對原本的 conf=%g/iou=%g: %+.4f %s"
          % (confs[0], ious[1], gain,
             "<- 太小，當成雜訊，不要改" if abs(gain) < 0.005 else "<- 值得換"))
    print("=" * 62)
    print("\nper-class AP@0.5 (最佳設定):")
    for c in CLASS_ORDER:
        print("  %-16s %.4f" % (c, best["per_class_ap50"][c]))

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({"weights": a.weights, "baseline": a.baseline,
               "best": best, "all": recs},
              open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("\n-> %s" % a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

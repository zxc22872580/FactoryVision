# -*- coding: utf-8 -*-
"""把 Ultralytics 實際採用的 optimizer / lr 固定下來。

訓練時傳的是 optimizer="auto"、lr0=0.01，但 Ultralytics 的 log 明寫：
    'optimizer=auto' found, ignoring 'lr0=0.01' ...
    AdamW(lr=0.001, momentum=0.9)
也就是 config.json 裡的 lr0=0.01 從來沒被用過。照著它重跑不會得到同一顆
模型。這支程式從 training log 把真正的值抓出來，寫進 train_config，
之後 config.json 與報告都會同時呈現「傳入值」與「實際值」。

log 本身即將被清掉，所以同時把那兩行原文留存為證據。
"""
import io
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TCFG = os.path.join(HERE, "outputs", "stage3_train_config.json")
EVID = os.path.join(HERE, "outputs", "stage3_optimizer_evidence.json")
LOG = os.path.join(HERE, "logs", "stage3.log")

ANSI = re.compile(r"\x1b\[[0-9;]*m")
PAT = re.compile(r"(AdamW?|SGD|RMSProp)\(lr=([0-9.eE+-]+)"
                 r"(?:,\s*momentum=([0-9.eE+-]+))?")

if not os.path.exists(LOG):
    print("[FAILED] 找不到 %s —— 這支程式必須在清掉 log 之前跑" % LOG)
    sys.exit(1)

txt = ANSI.sub("", io.open(LOG, encoding="utf-8", errors="replace").read())
m = PAT.search(txt)
if not m:
    print("[FAILED] log 裡找不到 optimizer 那一行")
    sys.exit(1)
name, lr, mom = m.group(1), float(m.group(2)), m.group(3)

quotes = [ln.strip() for ln in txt.splitlines()
          if "optimizer=auto" in ln or "AdamW(lr=" in ln]
json.dump({"source": "work/logs/stage3.log (training log, 已存證後刪除)",
           "optimizer_effective": name, "lr0_effective": lr,
           "momentum": float(mom) if mom else None,
           "log_lines": quotes[:4]},
          io.open(EVID, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("[write] %s" % EVID)

T = json.load(io.open(TCFG, encoding="utf-8"))
T["optimizer_effective"] = "%s(lr=%s%s)" % (
    name, lr, ", momentum=%s" % mom if mom else "")
T["lr0_effective"] = lr
T["note_optimizer"] = (
    "optimizer='auto' made Ultralytics ignore the passed lr0=%s and select "
    "%s(lr=%s) itself; the passed value was never used. Reproduce with the "
    "effective values, or keep optimizer='auto' to let it re-derive them."
    % (T.get("lr0"), name, lr))
json.dump(T, io.open(TCFG, "w", encoding="utf-8"), indent=1,
          ensure_ascii=False)
print("[write] %s" % TCFG)
print("  optimizer_effective = %s" % T["optimizer_effective"])

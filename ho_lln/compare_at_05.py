"""Common-threshold comparison of every saved prediction bundle.

The paper (Sec. IV-A) states one pre-specified threshold gamma = 0.5 for all
methods. The repository instead tunes theta and persistence per model on the
validation split. This script evaluates every bundle at the paper's fixed
threshold so that the two protocols can be compared directly.
"""
import glob
import os
import sys

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

REPO = sys.argv[1] if len(sys.argv) > 1 else "repo"
TAB = os.path.join(REPO, "results", "tables")

SPLIT_TAG = {
    "test": "D1-test",
    "external": "D2-ext",
    "online": "D3-online",
}


def m05(y, p):
    d = p >= 0.5
    tp = int((d & (y == 1)).sum())
    fn = int((~d & (y == 1)).sum())
    fp = int((d & (y == 0)).sum())
    tn = int((~d & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(f1=f1, far=fp / (fp + tn) if fp + tn else 0.0, fnr=fn / (tp + fn) if tp + fn else 0.0,
                acc=(tp + tn) / len(y), prec=prec, rec=rec)


def best_f1(y, p):
    best = (0.0, 0.5)
    for t in np.linspace(0.01, 0.99, 197):
        f = m05(y, p)["f1"] if False else None
        d = p >= t
        tp = int((d & (y == 1)).sum())
        fp = int((d & (y == 0)).sum())
        fn = int((~d & (y == 1)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        if f > best[0]:
            best = (f, t)
    return best


def load(path):
    d = np.load(path, allow_pickle=True)
    y = None
    p = None
    for k in ("labels", "label", "y_true", "y"):
        if k in d:
            y = np.asarray(d[k]).astype(int).ravel()
            break
    for k in ("probabilities", "probs", "probability", "p", "scores"):
        if k in d:
            p = np.asarray(d[k]).astype(float).ravel()
            break
    return y, p


def main():
    files = []
    files += [f for f in glob.glob(os.path.join(TAB, "*predictions.npz"))]
    files += glob.glob(os.path.join(TAB, "baseline_predictions", "*.npz"))

    rows = []
    for f in sorted(files):
        y, p = load(f)
        if y is None or p is None:
            continue
        if len(p) != len(y):
            p = p[-len(y):]
        base = os.path.basename(f).replace("_predictions.npz", "").replace(".npz", "")
        # infer split
        tag = None
        for k, v in SPLIT_TAG.items():
            if base.endswith("_" + k):
                tag = v
                base = base[: -(len(k) + 1)]
                break
        if tag is None:
            continue
        r = m05(y, p)
        bf, bt = best_f1(y, p)
        roc = roc_auc_score(y, p) if len(set(y.tolist())) > 1 else float("nan")
        rows.append(dict(model=base, split=tag, n=len(y), f1=r["f1"], far=r["far"],
                         fnr=r["fnr"], acc=r["acc"], prec=r["prec"], rec=r["rec"],
                         best_f1=bf, best_thr=bt, auroc=roc, path=f))

    hdr = f"{'model':24s} {'split':10s} {'n':>6s} {'F1@0.5':>7s} {'FAR@0.5':>8s} {'FNR@0.5':>8s} {'Acc@0.5':>8s} {'AUROC':>8s} {'bestF1':>7s} {'thr':>5s}"
    print(hdr)
    print("-" * len(hdr))
    for s in ("D1-test", "D2-ext", "D3-online"):
        for r in sorted([x for x in rows if x["split"] == s], key=lambda x: -x["f1"]):
            print(f"{r['model']:24s} {r['split']:10s} {r['n']:6d} {r['f1']:7.4f} {r['far']:8.4f}"
                  f" {r['fnr']:8.4f} {r['acc']:8.4f} {r['auroc']:8.4f} {r['best_f1']:7.4f} {r['best_thr']:5.2f}")
        print()


if __name__ == "__main__":
    main()

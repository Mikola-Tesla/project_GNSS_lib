"""Recompute row-level metrics from saved HO-LLN prediction bundles.

Compares three operating points on the same predictions:
  * gamma = 0.5, no persistence          (paper protocol, Sec. IV-A)
  * best achievable F1 over thresholds   (oracle upper bound)
  * the threshold/persistence the repo itself selected on validation

Usage: python analyze_predictions.py <repo_dir>
"""
import json
import os
import sys

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

REPO = sys.argv[1] if len(sys.argv) > 1 else "repo"
TAB = os.path.join(REPO, "results", "tables")

BUNDLES = {
    "Dataset-1 test": "dataset1_test_predictions.npz",
    "Dataset-2 external": "dataset2_external_predictions.npz",
    "Dataset-3 online": "dataset3_online_predictions.npz",
}


def load(path):
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def find(b, names):
    for n in names:
        if n in b:
            return np.asarray(b[n])
    return None


def confusion(y, p, thr):
    d = (p >= thr).astype(int)
    tp = int(((d == 1) & (y == 1)).sum())
    fn = int(((d == 0) & (y == 1)).sum())
    fp = int(((d == 1) & (y == 0)).sum())
    tn = int(((d == 0) & (y == 0)).sum())
    return tp, fn, fp, tn


def metrics(y, p, thr):
    tp, fn, fp, tn = confusion(y, p, thr)
    n = len(y)
    pos = tp + fn
    neg = fp + tn
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / pos if pos else 0.0
    return dict(
        thr=round(float(thr), 4),
        n=n,
        pos=pos,
        neg=neg,
        attack_rate=round(pos / n, 4),
        tp=tp,
        fn=fn,
        fp=fp,
        tn=tn,
        precision=round(prec, 4),
        recall=round(rec, 4),
        f1=round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0,
        far=round(fp / neg, 4) if neg else 0.0,
        fnr=round(fn / pos, 4) if pos else 0.0,
        acc=round((tp + tn) / n, 4),
    )


def best_threshold(y, p, grid=np.linspace(0.01, 0.99, 197)):
    best = None
    for t in grid:
        m = metrics(y, p, t)
        if best is None or m["f1"] > best["f1"]:
            best = m
    return best


def main():
    print(f"REPO = {os.path.abspath(REPO)}")
    sel = os.path.join(TAB, "proposed_threshold_selection.json")
    if os.path.exists(sel):
        with open(sel, encoding="utf-8") as f:
            s = json.load(f)

        def dig(d, key, default=None):
            if isinstance(d, dict):
                if key in d:
                    return d[key]
                for v in d.values():
                    r = dig(v, key, None)
                    if r is not None:
                        return r
            return default

        print(
            "repo-selected theta =", dig(s, "selected_theta"),
            "| N_p =", dig(s, "selected_persistence"),
        )

    rows = []
    for label, fn in BUNDLES.items():
        path = os.path.join(TAB, fn)
        if not os.path.exists(path):
            print(f"[skip] {label}: {fn} missing")
            continue
        b = load(path)
        if label.startswith("Dataset-1 test"):
            print("available keys:", sorted(b.keys()))
        y = find(b, ["labels", "label", "y_true", "y"]).astype(int).ravel()
        p = find(b, ["probabilities", "probs", "probability", "p", "scores"]).astype(float).ravel()
        if len(p) != len(y):
            p = p[-len(y):]
        roc = roc_auc_score(y, p) if len(set(y.tolist())) > 1 else float("nan")
        pr = average_precision_score(y, p)
        m05 = metrics(y, p, 0.5)
        mb = best_threshold(y, p)
        rows.append((label, y, p, roc, pr, m05, mb))
        print(f"\n=== {label} ===")
        print(f"windows={len(y)} attacks={int(y.sum())} rate={y.mean():.4f}")
        print(f"ROC-AUC={roc:.5f}  PR-AUC={pr:.5f}")
        print("gamma=0.50 :", m05)
        print("best-thr   :", mb)

    # oracle gap summary
    print("\n=== SUMMARY: fixed 0.5 vs oracle threshold ===")
    print(f"{'split':22s} {'F1@0.5':>7s} {'F1@best':>8s} {'thr':>5s} {'FAR@0.5':>8s} {'FAR@best':>9s} {'ROC-AUC':>8s}")
    for label, y, p, roc, pr, m05, mb in rows:
        print(
            f"{label:22s} {m05['f1']:7.4f} {mb['f1']:8.4f} {mb['thr']:5.2f}"
            f" {m05['far']:8.4f} {mb['far']:9.4f} {roc:8.5f}"
        )


if __name__ == "__main__":
    main()

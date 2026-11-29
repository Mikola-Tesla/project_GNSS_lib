"""Dataset-3 transition analysis on the saved online prediction bundle.

Reproduces the paper's Table VI protocol: onset endpoint = the first endpoint
with the attack label; delay = first endpoint at or after onset whose
spoofing probability reaches the decision threshold.
"""
import os
import sys

import numpy as np

REPO = sys.argv[1] if len(sys.argv) > 1 else "repo"
THRS = [0.5]

path = os.path.join(REPO, "results", "tables", "dataset3_online_predictions.npz")
d = np.load(path, allow_pickle=True)
y = np.asarray(d["labels"]).astype(int).ravel()
p = np.asarray(d["probabilities"]).astype(float).ravel()
rows = np.asarray(d["row_indices"]).ravel() if "row_indices" in d else np.arange(len(y))

order = np.argsort(rows)
y = y[order]
p = p[order]
rows = rows[order]

print(f"repo={REPO}  n={len(y)}  attacks={y.sum()}")
print(f"prob range: {p.min():.4f} .. {p.max():.4f}   mean={p.mean():.4f}")

# label transitions
on = np.where((y[1:] == 1) & (y[:-1] == 0))[0] + 1
off = np.where((y[1:] == 0) & (y[:-1] == 1))[0] + 1
print("normal->attack endpoints:", on.tolist())
print("attack->normal endpoints:", off.tolist())

for thr in THRS:
    print(f"\n--- threshold gamma = {thr} (no persistence) ---")
    for k, s in enumerate(on, 1):
        idx = np.where(p[s:] >= thr)[0]
        det = int(s + idx[0]) if len(idx) else None
        delay = (det - s) if det is not None else None
        pdet = float(p[det]) if det is not None else float("nan")
        print(f"T{k}: onset={int(s)} detected={det} delay={delay} p_at_detection={pdet:.4f}")

    # per-endpoint table around each onset
    for k, s in enumerate(on, 1):
        lo, hi = max(0, s - 4), min(len(y), s + 8)
        print(f"\n  T{k} neighbourhood (index: label / p):")
        print("   " + "  ".join(f"{i}:{y[i]}/{p[i]:.3f}" for i in range(lo, hi)))

# threshold sweep for event timing
print("\n--- delay as a function of threshold ---")
print(f"{'thr':>5s} " + " ".join(f"T{k}" for k in range(1, len(on) + 1)))
for thr in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    out = []
    for s in on:
        idx = np.where(p[s:] >= thr)[0]
        out.append(str(int(idx[0]) if len(idx) else "miss"))
    print(f"{thr:5.1f} " + "  ".join(out))

# how often does p exceed 0.5 inside normal stretches (false alarms)
print("\nfalse-alarm endpoints at gamma=0.5:", int(((p >= 0.5) & (y == 0)).sum()), "of", int((y == 0).sum()))

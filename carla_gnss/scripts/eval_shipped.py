"""
Independent evaluation of the shipped checkpoint (models/gru_monitor_v11.pt)
against the tables in results/.

Not part of the repository. Uses the repo's own GRUMonitor and metric definitions,
with one documented compatibility shim: np.trapz -> np.trapezoid (NumPy >= 2).

Usage:
  python eval_shipped.py --repo <repo root> --features <features dir> --out <out dir>
"""
from __future__ import annotations
import argparse, json, os, sys, time
import numpy as np
import pandas as pd
import torch

np.trapz = np.trapezoid  # NumPy >= 2 removed the alias used by metrics_detect.pr_auc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default=None)
    args = ap.parse_args()

    sys.path.insert(0, os.path.join(args.repo, "code"))
    from train_monitor import GRUMonitor, load_split
    from metrics_detect import evaluate

    os.makedirs(args.out, exist_ok=True)
    ckpt = args.ckpt or os.path.join(args.repo, "models", "gru_monitor_v11.pt")

    st = json.load(open(os.path.join(args.features, "norm_stats.json")))
    mean, std = np.array(st["mean"], np.float32), np.array(st["std"], np.float32)
    names = json.load(open(os.path.join(args.features, "feature_names.json")))
    print(f"features: {len(names)}  ckpt: {ckpt}")

    model = GRUMonitor(len(names), hidden=96, layers=2)
    sd = torch.load(ckpt, map_location="cpu")
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    missing, unexpected = model.load_state_dict(sd, strict=True), None
    model.eval()
    n_par = sum(p.numel() for p in model.parameters())
    size_kb = os.path.getsize(ckpt) / 1024.0
    print(f"loaded: params {n_par}  file {size_kb:.1f} KB")

    splits = ["val", "test_town", "test_attack", "test_both"]
    scored = {}
    with torch.no_grad():
        for sp in splits:
            t0 = time.time()
            seqs, meta = load_split(args.features, sp)
            S, dist = [], []
            for gi, (X, y) in enumerate(seqs):
                Xn = torch.from_numpy(((X - mean) / std).astype(np.float32))[None]
                logit, _ = model(Xn)
                p = torch.sigmoid(logit)[0].numpy()
                S.append(p)
                # trailing padding of identical values is harmless; keep as is
                dist.append(np.full(len(y), gi, np.int64))
            s = np.concatenate(S); y = np.concatenate([q[1] for q in seqs])
            g = np.concatenate(dist)
            scored[sp] = (s, y, g, meta)
            np.savez_compressed(os.path.join(args.out, f"scores_{sp}.npz"), scores=s, y=y, groups=g)
            print(f"{sp:11s} {len(meta):4d} seq  {len(y):8d} steps  {time.time()-t0:6.1f}s")

    sv, yv = scored["val"][0], scored["val"][1]
    rows = []
    for sp in splits:
        s, y, g, meta = scored[sp]
        r = evaluate("gru_shipped", y, s, g, meta.reset_index(drop=True), yv, sv)
        r["split"] = sp
        rows.append(r)
        print(f"{sp:11s} AUC {r['roc_auc']:.4f}  PR {r['pr_auc']:.4f}  "
              f"TPR@1% {r['tpr_at_1pct_fpr']:.4f}  TTA {r['median_tta_s']:.2f}s  "
              f"miss {r['miss_rate']:.4f}  FAR {r['hardneg_far_per_hr']:.1f}/h")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "metrics_gru_shipped.csv"), index=False)

    # per-family breakdown, same val threshold
    from metrics_detect import threshold_at_fpr
    thr = threshold_at_fpr(yv, sv, 0.01)
    fam_rows = []
    for sp in splits:
        s, y, g, meta = scored[sp]
        for fam, sub in meta.reset_index(drop=True).groupby("family"):
            idx = np.isin(g, sub.index.to_numpy())
            ys, ss = y[idx], s[idx]
            if ys.sum() == 0 and fam != "clean":
                continue
            fam_rows.append(dict(
                split=sp, family=fam, n_seq=len(sub), n_steps=int(idx.sum()),
                attack_rate=float(ys.mean()) if len(ys) else float("nan"),
                tpr=float((ss[ys == 1] >= thr).mean()) if (ys == 1).any() else float("nan"),
                fpr=float((ss[ys == 0] >= thr).mean()) if (ys == 0).any() else float("nan"),
                median_score_attack=float(np.median(ss[ys == 1])) if (ys == 1).any() else float("nan"),
                median_score_clean=float(np.median(ss[ys == 0])) if (ys == 0).any() else float("nan"),
            ))
    pd.DataFrame(fam_rows).to_csv(os.path.join(args.out, "metrics_by_family.csv"), index=False)
    print(f"\nwrote {args.out}/metrics_gru_shipped.csv and metrics_by_family.csv")


if __name__ == "__main__":
    main()

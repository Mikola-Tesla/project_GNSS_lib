"""
Check of the ramp-rate definition used by the author's detectability.py:
    ramp_rate = max_offset_m / duration_s
versus the actual ramp of the injected offset vector:
    slope of |offset(t)| over [onset, t95], where t95 = first time |offset| >= 0.95 max.

Reads dataset_index.parquet + dataset/variants only (no features needed).
"""
from __future__ import annotations
import argparse, os
import numpy as np
import pandas as pd

RATE = 10.0


def true_ramp(off: np.ndarray, label: np.ndarray):
    m = label == 1
    if not m.any():
        return np.nan, np.nan
    o = off.copy()
    o[~m] = np.nan
    peak = np.nanmax(o)
    if not np.isfinite(peak) or peak <= 0:
        return np.nan, 0.0
    idx = np.where(m)[0]
    i95 = idx[min(len(idx) - 1, int(np.argmax(o[idx] >= 0.95 * peak)))]
    seg = o[idx[0]:i95 + 1]
    if len(seg) < 5 or not np.isfinite(seg).all():
        return np.nan, float(peak)
    t = np.arange(len(seg)) / RATE
    slope = float(np.polyfit(t, seg, 1)[0])
    return slope, float(peak)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    idx = pd.read_parquet(os.path.join(args.root, "dataset", "dataset_index.parquet"))
    idx = idx[idx.is_attack == 1].copy()
    rows = []
    for r in idx.itertuples():
        v = pd.read_parquet(os.path.join(args.root, "dataset", r.path.replace("\\", "/")))
        off = np.hypot(v["offset_e"].to_numpy(float), v["offset_n"].to_numpy(float))
        slope, peak = true_ramp(off, v["label"].to_numpy(np.uint8))
        rows.append(dict(session=r.session, variant=r.session + '/' + r.variant, family=r.family, split=r.town_split,
                         doc_rate=float(r.max_offset_m) / max(float(r.duration_s), 1.0),
                         true_rate=slope, peak=peak,
                         duration=float(r.duration_s), max_offset=float(r.max_offset_m)))
    df = pd.DataFrame(rows)
    df.to_parquet(os.path.join(args.out, "ramp_check.parquet"), index=False)

    d = df[df.family.isin(["gradual_pulloff", "target_bias"])].dropna()
    print(f"steerable variants: {len(d)}")
    print(f"doc_rate  median {d.doc_rate.median():.3f}  true_rate median {d.true_rate.median():.3f}")
    print(f"ratio true/doc: median {(d.true_rate / d.doc_rate).median():.2f}  "
          f"p10 {(d.true_rate / d.doc_rate).quantile(0.1):.2f}  "
          f"p90 {(d.true_rate / d.doc_rate).quantile(0.9):.2f}")
    bins = [0, .1, .25, .5, 1, 2, 10]
    a = pd.cut(d.doc_rate, bins).value_counts().sort_index()
    b = pd.cut(d.true_rate, bins).value_counts().sort_index()
    print("\nbin            doc_rate  true_rate")
    for k in a.index:
        print(f"{str(k):14s} {a[k]:9d} {b.get(k,0):9d}")
    moved = (pd.cut(d.doc_rate, bins).astype(str) != pd.cut(d.true_rate, bins).astype(str)).mean()
    print(f"\nshare of variants whose bin changes: {moved*100:.1f}%")
    print("\nby family (true rate):")
    print(d.groupby("family")[["doc_rate", "true_rate"]].median().round(3).to_string())


if __name__ == "__main__":
    main()


"""
Error-evolution analysis on top of the repository's own data (our addition, not a repo claim).

For every labelled variant:
  err(t) = || GNSS(t) - GT(t) ||                     (horizontal, ENU)
  t_cross = first time after onset where err > 3.5 m for >= 0.5 s
  alarm   = first time score >= thr sustained >= 1 s
  lead    = t_cross - alarm                          (reaction time available)
  ramp    = median |d offset|/dt over the attack window

Requires scores_<split>.npz from eval_shipped.py.

Usage:
  python tte_analysis.py --repo <repo> --features <features> --scores <out of eval> --out <dir>
"""
from __future__ import annotations
import argparse, json, os
import numpy as np
import pandas as pd

RATE = 10.0
DT = 1.0 / RATE
THRESH_M = 3.5
HOLD_S = 1.0


def first_sustained(mask, start, hold):
    run = 0
    for i in range(start, len(mask)):
        run = run + 1 if mask[i] else 0
        if run >= hold:
            return i - hold + 1
    return -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    idx = pd.read_parquet(os.path.join(args.repo, "dataset", "dataset_index.parquet"))
    idx["path"] = idx["path"].str.replace("\\", "/", regex=False)
    gt_cache, rows = {}, []

    # threshold frozen on val (1 % FPR), same rule as metrics_detect.threshold_at_fpr
    zv = np.load(os.path.join(args.scores, "scores_val.npz"))
    neg = np.sort(zv["scores"][zv["y"] == 0])
    thr = float(neg[int(np.ceil(0.99 * len(neg))) - 1])
    print(f"threshold (val, 1% FPR): {thr:.4f}")

    for sp in ["val", "test_town", "test_attack", "test_both"]:
        z = np.load(os.path.join(args.scores, f"scores_{sp}.npz"))
        s, y, g = z["scores"], z["y"], z["groups"]
        meta = pd.read_parquet(os.path.join(args.features, f"{sp}_index.parquet")).reset_index(drop=True)

        for gi, m in enumerate(meta.itertuples()):
            sel = g == gi
            sg, yg = s[sel], y[sel]
            onset_i = int(np.argmax(yg)) if yg.any() else 0
            vdf = pd.read_parquet(os.path.join(args.repo, "dataset", "variants",
                                               m.variant.replace("\\", "/") + ".parquet"))

            sess = m.session
            if sess not in gt_cache:
                gt_cache[sess] = pd.read_parquet(os.path.join(args.repo, "data", sess, "gt_pose.parquet"))
            gt = gt_cache[sess]
            t = vdf["t"].to_numpy(float)
            ge = np.interp(t, gt["t"].to_numpy(float), gt["e"].to_numpy(float))
            gn = np.interp(t, gt["t"].to_numpy(float), gt["n"].to_numpy(float))
            err = np.hypot(vdf["e"].to_numpy(float) - ge, vdf["n"].to_numpy(float) - gn)
            off = np.hypot(vdf["offset_e"].to_numpy(float), vdf["offset_n"].to_numpy(float))

            if yg.any():
                t_cross = first_sustained(err > THRESH_M, onset_i, int(HOLD_S * RATE))
                alarm = first_sustained(sg >= thr, onset_i, int(HOLD_S * RATE))
                lead = (t_cross - alarm) * DT if (t_cross >= 0 and alarm >= 0) else np.nan
                win = slice(onset_i, None)
            else:
                t_cross, alarm, lead, win = -1, -1, np.nan, slice(0, None)

            d = np.diff(off[win]) * RATE
            rows.append(dict(
                split=sp, session=sess, variant=m.variant, family=m.family,
                onset_s=float(m.onset_s) if pd.notna(m.onset_s) else np.nan,
                duration_s=float(m.duration_s) if pd.notna(m.duration_s) else np.nan,
                max_offset_m=float(m.max_offset_m),
                ramp_rate_mps=float(np.median(d)) if len(d) and np.median(d) > 0 else 0.0,
                err_max=float(err[win].max()) if len(err[win]) else 0.0,
                err_at_end=float(err[-1]),
                t_cross_s=float(t_cross) / RATE if t_cross >= 0 else np.nan,
                alarm_s=float(alarm) / RATE if alarm >= 0 else np.nan,
                lead_s=lead,
                score_max=float(sg[win].max()) if len(sg[win]) else 0.0,
                err_at_alarm=float(err[alarm]) if alarm >= 0 else np.nan,
                detected=int(alarm >= 0),
                crossed=int(t_cross >= 0),
            ))

    df = pd.DataFrame(rows)
    df.to_parquet(os.path.join(args.out, "error_evolution.parquet"), index=False)
    atk = df[df.family != "clean"]
    print(f"variants {len(df)}  attacks {len(atk)}")
    print(f"detected {atk.detected.mean():.3f}  crossed 3.5 m {atk.crossed.mean():.3f}")
    both = atk[(atk.detected == 1) & (atk.crossed == 1)]
    print(f"lead (n={len(both)}): median {both.lead_s.median():.2f}s  "
          f"p10 {both.lead_s.quantile(0.1):.2f}s  share>=2s {(both.lead_s>=2).mean():.3f}  "
          f"share>=5s {(both.lead_s>=5).mean():.3f}")
    print("\nby family:")
    print(atk.groupby("family").agg(n=("variant", "size"), det=("detected", "mean"),
                                    cross=("crossed", "mean"),
                                    lead_med=("lead_s", "median")).round(3).to_string())


if __name__ == "__main__":
    main()


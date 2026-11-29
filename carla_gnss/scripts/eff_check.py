"""
Focused deployability check (same definitions as code/efficiency.py, reduced scope):
  * file size / parameter count
  * streaming latency p50/p99 at 1 thread, hidden state carried
  * accuracy after quantisation on test_town (threshold frozen on val, fp32)

Usage: python eff_check.py --repo <repo> --features <features> --out <dir>
"""
from __future__ import annotations
import argparse, copy, json, os, sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

np.trapz = np.trapezoid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    sys.path.insert(0, os.path.join(args.repo, "code"))
    from train_monitor import GRUMonitor, load_split
    from metrics_detect import evaluate, threshold_at_fpr

    st = json.load(open(os.path.join(args.features, "norm_stats.json")))
    mean, std = np.array(st["mean"], np.float32), np.array(st["std"], np.float32)
    names = json.load(open(os.path.join(args.features, "feature_names.json")))

    base = GRUMonitor(len(names), 96)
    base.load_state_dict(torch.load(os.path.join(args.repo, "models", "gru_monitor_v11.pt"),
                                    map_location="cpu"))
    base.eval()

    class HalfWrap(nn.Module):
        def __init__(self, m):
            super().__init__(); self.m = m
        def forward(self, x, h=None):
            o, h = self.m(x.half(), h)
            return o.float(), h

    variants = {"fp32": base, "fp16": HalfWrap(copy.deepcopy(base).half())}
    try:
        variants["int8_dynamic"] = torch.ao.quantization.quantize_dynamic(
            copy.deepcopy(base), {nn.GRU, nn.Linear}, dtype=torch.qint8).eval()
    except Exception as e:
        print("int8 unavailable:", e)

    def score(model, split):
        seqs, meta = load_split(args.features, split)
        S = []
        with torch.no_grad():
            for i, (X, y) in enumerate(seqs):
                Xn = torch.from_numpy(((X - mean) / std).astype(np.float32))[None]
                logit, _ = model(Xn)
                S.append(torch.sigmoid(logit)[0].numpy())
                if i and i % 100 == 0:
                    print(f"  {split} {i}/{len(seqs)}", flush=True)
        y = np.concatenate([q[1] for q in seqs])
        g = np.concatenate([np.full(len(q[1]), i, np.int64) for i, q in enumerate(seqs)])
        return np.concatenate(S), y, g, meta.reset_index(drop=True)

    sv, yv, gv, mv = score(base, "val")
    thr = threshold_at_fpr(yv, sv, 0.01)

    # representative sequence for latency: longest test_town attack, first 5 min
    seqs, meta = load_split(args.features, "test_town")
    rep = max(seqs, key=lambda t: len(t[0]))[0][:3000]

    rows = []
    for tag, model in variants.items():
        model.eval()
        sd = model.m.state_dict() if tag == "fp16" else model.state_dict()
        torch.save(sd, os.path.join(args.out, "_tmp.pt"))
        size_kb = os.path.getsize(os.path.join(args.out, "_tmp.pt")) / 1024
        os.remove(os.path.join(args.out, "_tmp.pt"))

        torch.set_num_threads(os.cpu_count() or 4)   # scoring is throughput-bound
        t0 = time.perf_counter()
        s, y, g, m = score(model, "test_town")
        print(f"{tag}: scored test_town in {time.perf_counter()-t0:.0f}s", flush=True)
        r = evaluate(tag, y, s, g, m, yv, sv)
        r.update(variant=tag, size_kb=round(float(size_kb), 1),
                 params=sum(p.numel() for p in base.parameters()))

        torch.set_num_threads(args.threads)
        with torch.no_grad():
            h = None
            frames = [torch.from_numpy(rep[i:i + 1])[None] for i in range(len(rep))]
            for j in range(30):
                _, h = model(frames[j], h)
            ts = np.empty(400)
            for k in range(400):
                t0 = time.perf_counter()
                _, h = model(frames[k % len(frames)], h)
                ts[k] = (time.perf_counter() - t0) * 1e3
        r.update(lat_ms_median=round(float(np.median(ts)), 4),
                 lat_ms_p99=round(float(np.percentile(ts, 99)), 4),
                 realtime_margin_x=round(100.0 / float(np.percentile(ts, 99)), 1))
        rows.append(r)
        print(f"{tag:13s} size {size_kb:6.1f} KB  lat {r['lat_ms_median']:.3f}/{r['lat_ms_p99']:.3f} ms  "
              f"AUC {r['roc_auc']:.4f}  PR {r['pr_auc']:.4f}  TPR@1% {r['tpr_at_1pct_fpr']:.4f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "efficiency_check.csv"), index=False)
    print("\nwrote", os.path.join(args.out, "efficiency_check.csv"))
    print(f"threshold (val 1% FPR) = {thr:.4f}; torch {torch.__version__}; threads {args.threads}")


if __name__ == "__main__":
    main()

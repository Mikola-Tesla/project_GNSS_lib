"""Can the shipped splitter reproduce the paper's 21/5/3 partition?

The paper reports 29 segments split into 21/5/3 with 43,462 / 7,510 / 10,813
L=10 windows. The splitter is a randomized greedy search scored on ratio
deviation, so the outcome depends on (a) the segment set and (b) n_trials,
which is 200 in configs/training.yaml but 3000 in the code default.

This script loads the already-segmented Dataset-1 (29 segments, produced with
split_on_label_change: true) and enumerates the four relevant combinations.

Usage: python test_split_configs.py <path_to_dataset1_segmented.csv>
"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "repo")

from src.data.split_segments import (  # noqa: E402
    SplitConfig,
    build_dataset1_segment_metadata,
    split_dataset1_segments,
)
from src.utils.config import load_project_config  # noqa: E402

SEG_CSV = sys.argv[1] if len(sys.argv) > 1 else "repo_paper/data/interim/dataset1_segmented.csv"
L = 10

cfg = load_project_config("repo/configs")
df = pd.read_csv(SEG_CSV, low_memory=False)
meta = build_dataset1_segment_metadata(df, cfg)

print(f"segments: {len(meta)}   rows: {int(meta['row_count'].sum())}")
lens = meta["row_count"].to_numpy()
print(f"segment lengths: min={lens.min()} median={np.median(lens):.0f} max={lens.max()}")
print(f"segments shorter than L={L}: {int((lens < L).sum())} -> "
      f"{[int(x) for x in sorted(lens[lens < L])]}")
print(meta[["segment_id", "row_count", "attack_count", "attack_rate"]].to_string(index=False))


def windows(meta, ids):
    sub = meta[meta["segment_id"].isin(ids)]
    # one window per endpoint, endpoints start at position L-1 of each segment
    w = sum(max(0, int(r) - L + 1) for r in sub["row_count"])
    return w, int(sub["row_count"].sum()), int(sub["attack_count"].sum()), int(sub["normal_count"].sum())


for label, ratios, trials in [
    ("shipped 0.70/0.15/0.15, n_trials=200  (config)", (0.70, 0.15, 0.15), 200),
    ("shipped ratios, n_trials=400", (0.70, 0.15, 0.15), 400),
    ("21/5/3 ratios, n_trials=200", (21 / 29, 5 / 29, 3 / 29), 200),
    ("21/5/3 ratios, n_trials=400", (21 / 29, 5 / 29, 3 / 29), 400),
]:
    sc = SplitConfig(
        train_ratio=ratios[0], val_ratio=ratios[1], test_ratio=ratios[2],
        random_seed=42, n_trials=trials,
        require_attack_each_split=True, require_normal_each_split=True,
        min_segments_train=1, min_segments_val=1, min_segments_test=1,
    )
    a = split_dataset1_segments(meta, sc)
    print(f"\n--- {label} ---")
    tot_w = 0
    for k in ("train", "val", "test"):
        w, rows, atk, nor = windows(meta, a[k])
        tot_w += w
        print(f"  {k:5s} segs={len(a[k]):2d} rows={rows:6d} windows={w:6d} "
              f"attack={atk:5d} ({100*atk/rows:5.2f}%) normal={nor:5d}")
    print(f"  total windows = {tot_w}")
print("\npaper: train 43462 / val 7510 / test 10813 windows, segments 21/5/3")



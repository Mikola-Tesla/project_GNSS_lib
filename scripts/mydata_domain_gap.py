#!/usr/bin/env python3
"""
mydata_domain_gap.py -- сравнение распределений признаков: автор и свои логи.

Показывает, почему детектор, обученный на симуляции, ведёт себя иначе на
реальных логах: медианы ключевых признаков по семействам в авторском наборе и
в наших окнах.

Пример:
  python scripts/mydata_domain_gap.py \\
      --ref my_data/ref/t1_windows.csv \\
      --real my_data/ulg/features_all/windows.csv \\
      --out my_data/reports/domain_gap.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

# Признаки, по которым расхождение доменов видно лучше всего.
FEATURES = [
    'gps_speed_mean', 'posvel_rms', 'gyro_std_mean', 'acc_horiz_rms',
    'baro_raw_std', 'gps_ekf_dpos_rms', 'cog_yaw_absdiff_deg',
    'step_speed_max', 'mag_raw_std', 'inn_gpsHpos0_absmean',
]


def medians(df: pd.DataFrame, label_col: str, labels: tuple[str, ...],
            prefix: str) -> dict:
    out = {}
    for lab in labels:
        m = df[label_col] == lab
        out[lab] = {c: (float(df.loc[m, c].median()) if m.any() else float('nan'))
                    for c in FEATURES if c in df.columns}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ref', default='my_data/ref/t1_windows.csv',
                    help='авторские окна с колонкой window_label')
    ap.add_argument('--real', default='my_data/ulg/features_all/windows.csv',
                    help='наши окна с колонкой family')
    ap.add_argument('--out', default='my_data/reports/domain_gap.csv')
    args = ap.parse_args()

    ref = pd.read_csv(args.ref)
    if 'source' in ref.columns:
        ref = ref[ref['source'] == 'sih']
    real = pd.read_csv(args.real)

    have = [c for c in FEATURES if c in ref.columns and c in real.columns]
    missing = [c for c in FEATURES if c not in have]
    if missing:
        print(f'нет колонок, пропущены: {missing}')
    if not have:
        raise SystemExit('ни одного общего признака, проверьте входные файлы')

    rows = []
    for c in have:
        row = {'feature': c}
        for lab in ('nominal', 'spoof', 'gps_degrade'):
            m = ref['window_label'] == lab
            row[f'author_{lab}'] = float(ref.loc[m, c].median()) if m.any() else float('nan')
        for lab in ('nominal', 'spoof', 'gps_degrade'):
            m = real['family'] == lab
            row[f'ours_{lab}'] = float(real.loc[m, c].median()) if m.any() else float('nan')
        rows.append(row)

    t = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(out, index=False)

    show = t.copy()
    for c in show.columns[1:]:
        show[c] = show[c].map(lambda v: round(v, 4))
    print(show.to_string(index=False))
    print(f'\nзаписано: {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

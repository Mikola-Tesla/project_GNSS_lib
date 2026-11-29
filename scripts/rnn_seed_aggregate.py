#!/usr/bin/env python3
"""
rnn_seed_aggregate.py -- сводка RNN по нескольким зёрнам.

Зачем. Обучение LSTM на CPU не бит-в-бит воспроизводимо: два прогона с одним и тем
же seed дают AUROC, отличающийся на 0.04-0.07, потому что многоядерные редукции
складываются в разном порядке. Поэтому в отчёте приводятся средние по трём зёрнам
и разброс, а не одно число.

Вход: каталоги `my_data/reports/rnn_mydata/seed*/` с `rnn_channels.csv` и
`rnn_by_folder.csv` (их пишет `scripts/rnn_mydata.py --seed N --out ...`).

Пишет:
  rnn_channels_seeds.csv   -- среднее, минимум и максимум по зёрнам
  rnn_by_folder_seeds.csv  -- то же для доли тревог по папкам

Пример:
  python scripts/rnn_seed_aggregate.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_DIR = ROOT / 'my_data/reports/rnn_mydata'


def aggregate(frames: list[pd.DataFrame], keys: list[str], cols: list[str]) -> pd.DataFrame:
    d = pd.concat(frames, ignore_index=True)
    g = d.groupby(keys, sort=False)
    out = g[cols].mean().round(4)
    out.columns = [f'{c}_mean' for c in cols]
    for c in cols:
        out[f'{c}_min'] = g[c].min().round(4)
        out[f'{c}_max'] = g[c].max().round(4)
    return out.reset_index()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dir', default=str(DEFAULT_DIR))
    args = ap.parse_args()
    base = Path(args.dir)

    seed_dirs = sorted(p for p in base.glob('seed*') if p.is_dir())
    if len(seed_dirs) < 2:
        print(f'нужно хотя бы два каталога seed* в {base}, найдено {len(seed_dirs)}')
        return 1
    print('зёрна: ' + ', '.join(p.name for p in seed_dirs))

    ch = aggregate([pd.read_csv(p / 'rnn_channels.csv') for p in seed_dirs],
                   ['test', 'channel'], ['auroc', 'alarm_frac'])
    ch.to_csv(base / 'rnn_channels_seeds.csv', index=False)

    fo = aggregate([pd.read_csv(p / 'rnn_by_folder.csv') for p in seed_dirs],
                   ['cat'], ['alarm_residual', 'alarm_sats', 'alarm_hdop', 'alarm_fix'])
    fo.to_csv(base / 'rnn_by_folder_seeds.csv', index=False)

    spread = (ch['auroc_max'] - ch['auroc_min'])
    print(f'разброс AUROC по зёрнам: медиана {spread.median():.3f}, '
          f'максимум {spread.max():.3f}')
    print(f'записано: {base / "rnn_channels_seeds.csv"}, '
          f'{base / "rnn_by_folder_seeds.csv"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

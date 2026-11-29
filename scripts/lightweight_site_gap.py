#!/usr/bin/env python3
"""
lightweight_site_gap.py -- проверка lightweight-privacy внутри одной площадки.

Зачем. После переобучения на своих нормах AUROC по папкам 0.46-0.74, но папка
смешивает полёты с разных площадок старта, а медиана ошибки реконструкции на
нормальных окнах зависит от площадки сильнее, чем от самой атаки. Скрипт считает
две вещи:

1. медиану ошибки на нормальных окнах по каждой площадке и отношение худшей к
   лучшей;
2. AUROC атаки против нормы **только внутри одной площадки**, то есть норма
   берётся не общая, а с той же площадки.

Площадка определяется по медиане первых пяти отсчётов широты и долготы,
округлённой до 0.001 градуса.

Вход: широкие CSV из `my_data/ulg/all` (нужны только координаты) и окна
переобученного автоэнкодера `my_data/reports/lightweight_mydata/ep120/train_windows.csv`.

Пример:
  python scripts/lightweight_site_gap.py
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

MIN_WINDOWS = 30
NORMAL_PREFIX = '1'


def flight_site(path: Path) -> str:
    """Площадка старта: медиана первых пяти координат, 0.001 градуса."""
    d = pd.read_csv(path, usecols=['GPS Latitude', 'GPS Longitude']).dropna().head(5)
    if d.empty:
        return 'unknown'
    lat = float(d['GPS Latitude'].median())
    lon = float(d['GPS Longitude'].median())
    return f'{lat:.3f}_{lon:.3f}'


def load_windows(wide_dir: Path, windows_csv: Path) -> pd.DataFrame:
    sites = {}
    for p in sorted(glob.glob(str(wide_dir / '*.csv'))):
        sites[Path(p).stem] = flight_site(Path(p))
    w = pd.read_csv(windows_csv)
    w['site'] = w['log'].map(sites)
    missing = int(w['site'].isna().sum())
    if missing:
        raise SystemExit(f'не нашлось площадки для {missing} окон')
    return w


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--wide', default=str(ROOT / 'my_data/ulg/all'))
    ap.add_argument('--windows', default=str(
        ROOT / 'my_data/reports/lightweight_mydata/ep120/train_windows.csv'))
    ap.add_argument('--out', default=str(
        ROOT / 'my_data/reports/lightweight_mydata/site_gap.csv'))
    args = ap.parse_args()

    w = load_windows(Path(args.wide), Path(args.windows))
    normal = w[w['cat'].astype(str).str.startswith(NORMAL_PREFIX)]
    attack_cats = sorted(c for c in w['cat'].unique()
                         if not str(c).startswith(NORMAL_PREFIX))

    rows = []
    for site, g in normal.groupby('site'):
        rows.append({'site': site, 'cat': 'норма', 'windows': len(g),
                     'mse_median': round(float(g['mse'].median()), 4),
                     'auroc_vs_site_normal': np.nan})
    for cat in attack_cats:
        att = w[w['cat'] == cat]
        for site in sorted(att['site'].unique()):
            a = att.loc[att['site'] == site, 'mse'].to_numpy()
            b = normal.loc[normal['site'] == site, 'mse'].to_numpy()
            if len(a) < MIN_WINDOWS or len(b) < MIN_WINDOWS:
                continue
            y = np.r_[np.zeros(len(b)), np.ones(len(a))]
            rows.append({'site': site, 'cat': cat, 'windows': len(a),
                         'mse_median': round(float(np.median(a)), 4),
                         'auroc_vs_site_normal': round(
                             float(roc_auc_score(y, np.r_[b, a])), 4)})

    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)

    norm = out[out['cat'] == 'норма'].sort_values('mse_median')
    print('Нормальные окна по площадкам:')
    print(norm[['site', 'windows', 'mse_median']].to_string(index=False))
    if len(norm) > 1:
        ratio = norm['mse_median'].max() / norm['mse_median'].min()
        print(f'отношение худшей площадки к лучшей: {ratio:.2f}')

    print('\nAUROC внутри одной площадки (норма той же площадки):')
    inside = out[out['cat'] != 'норма']
    print(inside[['cat', 'site', 'windows', 'auroc_vs_site_normal']]
          .to_string(index=False))

    print('\nAUROC по папке целиком (норма всех площадок):')
    for cat in attack_cats:
        a = w.loc[w['cat'] == cat, 'mse'].to_numpy()
        b = normal['mse'].to_numpy()
        y = np.r_[np.zeros(len(b)), np.ones(len(a))]
        print(f'  {cat}: {roc_auc_score(y, np.r_[b, a]):.4f}')

    print(f'\nзаписано: {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

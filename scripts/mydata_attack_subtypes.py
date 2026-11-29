#!/usr/bin/env python3
"""
mydata_attack_subtypes.py -- подтипы атак в своих логах и механизм атаки у автора.

Штатная разметка схлопывает `GPS_JAMMING` и `WEATHER_ANOMALY` в одно семейство
`gps_degrade`, из-за чего глушение (потеря решения) и деградация точности
(решение есть, но плохое) считаются одним классом. Скрипт разбирает их обратно по
колонке `attack_status` из широких CSV и сравнивает с авторским набором, где
спуфинг устроен иначе.

Что считается:

- по подтипам: доля строк, состояние приёмника (спутники, HDOP, доля отсчётов без
  решения), медиана невязки и AUROC невязки как скора;
- у автора: распределение невязки в норме и при атаке, доля строк с невязкой
  ровно 0, AUROC простой линейки по невязке.

Пример:
  python scripts/mydata_attack_subtypes.py \\
      --residual ho_lln/mydata_run/data/interim/dataset2_residual.csv \\
      --pred ho_lln/mydata_run/results/tables/dataset2_external_predictions.npz \\
      --wide my_data/ulg/all \\
      --author ho_lln/mydata_run/data/interim/dataset1_residual.csv \\
      --out my_data/ulg/reports/attack_subtypes
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

SUBTYPES = ('NORMAL', 'WEATHER_ANOMALY', 'GPS_SPOOFING', 'GPS_JAMMING', 'NO_LABELS')
RECEIVER_COLS = ('rx_fix', 'rx_sats', 'GPS HDOP', 'rx_jam', 'rx_noise', 'rx_svar')


def load_wide(wide_dir: Path):
    """Склеивает широкие CSV в том же порядке, что и прогон HO-LLN.

    Возвращает таблицу и список (имя лога, число строк), чтобы потом разложить
    строки обратно по файлам.
    """
    parts, files = [], []
    for p in sorted(glob.glob(str(wide_dir / '*.csv'))):
        head = pd.read_csv(p, nrows=0).columns
        n = sum(1 for _ in open(p, encoding='utf-8-sig')) - 1
        use = [c for c in ('attack_status',) + RECEIVER_COLS if c in head]
        if 'attack_status' in head:
            parts.append(pd.read_csv(p, usecols=use))
        else:
            # лог без xlsx: метки нет, но состояние приёмника посчитать можно
            d = pd.read_csv(p, usecols=[c for c in RECEIVER_COLS if c in head])
            d['attack_status'] = 'NO_LABELS'
            parts.append(d)
        if len(parts[-1]) != n:
            raise SystemExit(f'{Path(p).name}: строк {len(parts[-1])}, ожидалось {n}')
        files.append((Path(p).stem, n))
    df = pd.concat(parts, ignore_index=True)
    # Строки, где метка не склеилась по времени, тоже считаем без метки.
    df['attack_status'] = df['attack_status'].fillna('NO_LABELS')
    return df, files


def load_categories(data_real: Path) -> dict:
    """Тип эксперимента по папке `dataReal`: норма, синхронные, асинхронные и т.д.

    Это независимая от xlsx разметка: папка говорит, что именно подавали на
    приёмник, а xlsx это мнение бортового детектора.
    """
    cats = {}
    for d in sorted(data_real.iterdir()):
        if not d.is_dir():
            continue
        for p in d.rglob('*.ulg'):
            cats[p.stem] = d.name
    return cats


def subtype_table(wide: pd.DataFrame, residual: pd.Series,
                  prob: np.ndarray, valid: np.ndarray) -> pd.DataFrame:
    """Строка на каждый подтип: объём, приёмник, невязка, AUROC невязки и модели."""
    df = wide.copy()
    df['residual'] = residual.to_numpy()
    df['prob'] = prob
    df['valid'] = valid

    rows = []
    for s in SUBTYPES:
        m = (df['attack_status'] == s) & (df['valid'] == 1)
        if not m.any():
            continue
        r = df.loc[m, 'residual'].to_numpy()
        row = {
            'subtype': s,
            'rows': int(m.sum()),
            'share': round(float((df['attack_status'] == s).mean()), 4),
            'residual_median': round(float(np.median(r)), 4),
            'residual_zero_frac': round(float((r == 0).mean()), 4),
        }
        if 'rx_sats' in df.columns:
            row['sats_median'] = round(float(pd.to_numeric(df.loc[m, 'rx_sats'],
                                                          errors='coerce').median()), 1)
        if 'rx_fix' in df.columns:
            fix = pd.to_numeric(df.loc[m, 'rx_fix'], errors='coerce')
            row['no_fix_frac'] = round(float((fix == 0).mean()), 4)
        if 'GPS HDOP' in df.columns:
            row['hdop_median'] = round(float(pd.to_numeric(df.loc[m, 'GPS HDOP'],
                                                          errors='coerce').median()), 2)
        # Подтип против нормы: насколько хорошо его отделяет невязка и модель.
        if s not in ('NORMAL', 'NO_LABELS'):
            sel = (df['attack_status'].isin([s, 'NORMAL'])) & (df['valid'] == 1)
            y = (df.loc[sel, 'attack_status'] == s).astype(int).to_numpy()
            if y.sum() and (y == 0).sum():
                row['auroc_residual'] = round(float(roc_auc_score(
                    y, df.loc[sel, 'residual'].to_numpy())), 4)
                row['auroc_model'] = round(float(roc_auc_score(
                    y, df.loc[sel, 'prob'].to_numpy())), 4)
                row['auprc_residual'] = round(float(average_precision_score(
                    y, df.loc[sel, 'residual'].to_numpy())), 4)
        rows.append(row)
    return pd.DataFrame(rows)


def folder_table(wide: pd.DataFrame, files: list, residual: pd.Series,
                 prob: np.ndarray, valid: np.ndarray,
                 cats: dict) -> pd.DataFrame:
    """Тип эксперимента из папки `dataReal` против нормы.

    Здесь истина это то, что подавали на приёмник, а не мнение бортового
    детектора из xlsx. Дополнительно считается, как часто xlsx расходится с
    папкой: доля строк `nominal` в атакующих папках и доля `gps_degrade` в
    нормальной.
    """
    folder = np.concatenate([np.full(n, cats.get(stem, 'unknown'), dtype=object)
                             for stem, n in files])
    df = pd.DataFrame({'folder': folder, 'residual': residual.to_numpy(),
                       'prob': prob, 'valid': valid,
                       'status': wide['attack_status'].to_numpy()})
    df = df[df['valid'] == 1]

    rows = []
    normal = df['folder'] == '1 нормальный полет'
    for f, g in df.groupby('folder'):
        y = np.r_[np.zeros(int(normal.sum()), dtype=int),
                  np.ones(int((df['folder'] == f).sum()), dtype=int)]
        sub = pd.concat([df[normal], g]) if f != '1 нормальный полет' else g
        row = {
            'folder': f,
            'rows': int(len(g)),
            'xlsx_nominal_share': round(float((g['status'] == 'NORMAL').mean()), 4),
            'xlsx_degrade_share': round(float(g['status'].isin(
                ['WEATHER_ANOMALY', 'GPS_JAMMING']).mean()), 4),
            'residual_median': round(float(g['residual'].median()), 4),
            'mean_prob': round(float(g['prob'].mean()), 4),
            'alarm_frac': round(float((g['prob'] > 0.6).mean()), 4),
        }
        if f != '1 нормальный полет':
            row['auroc_folder'] = round(float(roc_auc_score(y, sub['prob'])), 4)
            row['auroc_residual'] = round(float(roc_auc_score(y, sub['residual'])), 4)
        rows.append(row)
    return pd.DataFrame(rows)


def author_table(path: Path) -> dict:
    """Распределение авторской невязки: норма против атаки."""
    a = pd.read_csv(path, usecols=['Data Type', 'nu', 'residual_norm_m',
                                   'delta_t_seconds', 'segment_id',
                                   'within_segment_index'])
    v = a[a['nu'].astype(int) == 1]
    y = v['Data Type'].astype(int).to_numpy()
    r = v['residual_norm_m'].to_numpy()
    out = {
        'rows': int(len(v)),
        'delta_t_median': round(float(v['delta_t_seconds'].median()), 4),
        'normal_median': round(float(np.median(r[y == 0])), 4),
        'attack_median': round(float(np.median(r[y == 1])), 4),
        'attack_zero_frac': round(float((r[y == 1] == 0).mean()), 4),
        'normal_zero_frac': round(float((r[y == 0] == 0).mean()), 4),
        'auroc_residual': round(float(roc_auc_score(y, r)), 4),
        'auroc_negated': round(float(roc_auc_score(y, -r)), 4),
    }
    # Переходный процесс: начало атакующего отрезка против остального.
    at = v[v['Data Type'] == 1].copy()
    if 'within_segment_index' not in at.columns:
        return out
    first, rest = [], []
    for _, g in at.groupby('segment_id'):
        g = g.sort_values('within_segment_index')
        first.append(float(g['residual_norm_m'].head(5).median()))
        if len(g) > 5:
            rest.append(float(g['residual_norm_m'].iloc[5:].median()))
    if first:
        out['attack_onset_median'] = round(float(np.median(first)), 4)
    if rest:
        out['attack_steady_median'] = round(float(np.median(rest)), 4)
    return out


def feature_auroc(wide: pd.DataFrame, residual: pd.Series,
                  valid: np.ndarray) -> pd.DataFrame:
    """AUROC одного признака: подтип против нормы.

    Отвечает на вопрос «чем это вообще детектируется», не трогая модель.
    """
    df = wide.copy()
    df['residual_norm_m'] = residual.to_numpy()
    df['no_fix'] = (pd.to_numeric(df.get('rx_fix'), errors='coerce') == 0).astype(float)
    feats = [c for c in ('residual_norm_m', 'rx_jam', 'rx_noise', 'rx_svar',
                         'rx_sats', 'GPS HDOP', 'no_fix') if c in df.columns]
    rows = []
    for s in ('GPS_JAMMING', 'GPS_SPOOFING', 'WEATHER_ANOMALY'):
        sel = (df['attack_status'].isin([s, 'NORMAL'])) & (valid == 1)
        y = (df.loc[sel, 'attack_status'] == s).astype(int).to_numpy()
        if not y.sum() or not (y == 0).sum():
            continue
        for c in feats:
            x = pd.to_numeric(df.loc[sel, c], errors='coerce').to_numpy()
            ok = np.isfinite(x)
            if ok.sum() < 100 or len(np.unique(y[ok])) < 2:
                continue
            rows.append({'subtype': s, 'feature': c,
                         'auroc': round(float(roc_auc_score(y[ok], x[ok])), 4)})
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--residual',
                    default='ho_lln/mydata_run/data/interim/dataset2_residual.csv')
    ap.add_argument('--pred',
                    default='ho_lln/mydata_run/results/tables/dataset2_external_predictions.npz')
    ap.add_argument('--wide', default='my_data/ulg/all')
    ap.add_argument('--author',
                    default='ho_lln/mydata_run/data/interim/dataset1_residual.csv')
    ap.add_argument('--out', default='my_data/ulg/reports/attack_subtypes')
    ap.add_argument('--data-real', default='dataReal',
                    help='папки с исходными .ulg: имя папки это тип эксперимента')
    args = ap.parse_args()

    wide, files = load_wide(Path(args.wide))
    res = pd.read_csv(args.residual, usecols=['nu', 'residual_norm_m'])
    z = np.load(args.pred, allow_pickle=True)
    prob = z['probabilities'].astype(float)
    valid = res['nu'].astype(int).to_numpy() == 1
    if len(wide) != len(res) or len(prob) != len(res):
        raise SystemExit(f'разная длина: широких {len(wide)}, '
                         f'невязки {len(res)}, предсказаний {len(prob)}')

    t = subtype_table(wide, res['residual_norm_m'], prob, valid)
    dest = Path(args.out)
    dest.mkdir(parents=True, exist_ok=True)
    t.to_csv(dest / 'attack_subtypes.csv', index=False)

    fa = feature_auroc(wide, res['residual_norm_m'], valid)
    fa.to_csv(dest / 'feature_auroc.csv', index=False)

    payload = {'subtypes': t.to_dict(orient='records')}
    if Path(args.author).exists():
        payload['author'] = author_table(Path(args.author))

    folders = None
    if Path(args.data_real).is_dir():
        cats = load_categories(Path(args.data_real))
        folders = folder_table(wide, files, res['residual_norm_m'], prob, valid, cats)
        folders.to_csv(dest / 'folder_profiles.csv', index=False)
        payload['folders'] = folders.to_dict(orient='records')

    (dest / 'attack_subtypes.json').write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')

    show = t.fillna('').to_string(index=False)
    print(show)
    if len(fa):
        pivot = fa.pivot(index='feature', columns='subtype', values='auroc')
        print('\nAUROC одного признака против нормы:')
        print(pivot.fillna('').to_string())
    if folders is not None:
        print('\nтип эксперимента по папке против нормы:')
        print(folders.fillna('').to_string(index=False))
    if 'author' in payload:
        print('\nавторский набор:')
        for k, v in payload['author'].items():
            print(f'  {k}: {v}')
    print(f'\nотчёт: {dest}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

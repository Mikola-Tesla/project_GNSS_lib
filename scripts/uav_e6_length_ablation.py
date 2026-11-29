#!/usr/bin/env python3
"""
uav_e6_length_ablation.py -- проверка, влияет ли длина полёта на вердикт E6.

Модель полёта в E6 получает, среди прочего, агрегаты `run_<класс>`: длину самой
длинной серии окон подряд, где вероятность класса выше 0.5. Длина серии измеряется
в окнах, а не в долях полёта, поэтому полёт из 200 окон и полёт из 20 окон с
одинаковым по физике воздействием дают разные значения `run_*`.

В PX4 SIH эталонные полёты заметно длиннее реальных: медиана 92 окна против 24.
Скрипт считает вердикты двумя способами на одном и том же эталоне и одних и тех же
своих логах:

  * как в E6: `run_*` в окнах;
  * с нормировкой: `run_*` делённое на число окон полёта, то есть доля записи.

Если вердикты расходятся, часть провала переноса это артефакт длины записи, а не
сигнала.

Пример:
  python scripts/uav_e6_length_ablation.py \\
      --ref my_data/ref/sih_ref/windows.csv --out my_data/ulg/reports/uav_length_ablation
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from uav_e6_mini import load_module  # noqa: E402


def feature_columns(M, W: pd.DataFrame) -> list[str]:
    return [c for c in W.columns
            if c not in M.META and not c.startswith('rx_')
            and pd.api.types.is_numeric_dtype(W[c])]


def add_length(A: pd.DataFrame, W: pd.DataFrame, run_cols: list[str]) -> pd.DataFrame:
    """Добавляет число окон и переводит run_* из окон в долю записи."""
    A = A.copy()
    A['n_windows'] = A['flight_id'].map(W.groupby('flight_id').size())
    for c in run_cols:
        A[c] = A[c] / A['n_windows']
    return A


def verdict_counts(M, Q: np.ndarray) -> dict:
    pred = [M.CLASSES[i] for i in Q.argmax(1)]
    s = pd.Series(pred).value_counts()
    return {c: int(s.get(c, 0)) for c in M.CLASSES}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--repo', default=str(ROOT / 'uav_gnss_triage'))
    ap.add_argument('--ref', default='my_data/ref/sih_ref/windows.csv')
    ap.add_argument('--real', default='my_data/ulg/features_all/windows.csv')
    ap.add_argument('--categories', default='my_data/ulg/file_categories.csv')
    ap.add_argument('--out', default='my_data/ulg/reports/uav_length_ablation')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    M = load_module(Path(args.repo).resolve())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ref = pd.read_csv(args.ref)
    ref = ref[ref.get('source', 'sih') == 'sih'].reset_index(drop=True)
    W = M.engineer(ref)
    feats = feature_columns(M, W)
    real = pd.read_csv(args.real)
    R = M.engineer(real)
    print(f'эталон {W.flight_id.nunique()} полётов, {len(W)} окон; '
          f'свои {R.flight_id.nunique()} полётов, {len(R)} окон')

    wmodel, fmodel, agg_cols, T = M.stacked_pipeline(W, feats, args.seed)
    P_oof = M.stacked_pipeline.last_oof
    A_ref = M.flight_aggregates(W, P_oof)

    P_real = np.asarray(M.apply_temperature(
        np.asarray(M.predict_proba(wmodel, R[feats])), T))
    A_real = M.flight_aggregates(R, P_real)

    run_cols = [c for c in agg_cols if c.startswith('run_')]
    Q_plain = np.asarray(M.predict_proba(fmodel, A_real[agg_cols]))

    A_ref_n = add_length(A_ref, W, run_cols)
    A_real_n = add_length(A_real, R, run_cols)
    cols_n = agg_cols + ['n_windows']
    f_n = M.fit(M.make_flight_model(args.seed), A_ref_n[cols_n], A_ref_n['family'])
    Q_norm = np.asarray(M.predict_proba(f_n, A_real_n[cols_n]))

    plain = verdict_counts(M, Q_plain)
    norm = verdict_counts(M, Q_norm)
    cats = pd.read_csv(args.categories).set_index('log')['cat']
    cat = A_real['flight_id'].map(cats)

    def by_folder(Q: np.ndarray) -> dict:
        pred = pd.Series([M.CLASSES[i] for i in Q.argmax(1)],
                         index=A_real['flight_id'].to_numpy())
        d = {}
        for c in sorted(cat.dropna().unique()):
            ids = A_real.loc[(cat == c).to_numpy(), 'flight_id']
            d[str(c)] = {k: int(v) for k, v in pred.reindex(ids).value_counts().items()}
        return d

    lens_ref = W.groupby('flight_id').size()
    lens_real = R.groupby('flight_id').size()
    res = {
        'reference': {'flights': int(W.flight_id.nunique()), 'windows': int(len(W)),
                      'windows_per_flight_median': float(lens_ref.median()),
                      'windows_per_flight_min': int(lens_ref.min()),
                      'windows_per_flight_max': int(lens_ref.max())},
        'real': {'flights': int(R.flight_id.nunique()), 'windows': int(len(R)),
                 'windows_per_flight_median': float(lens_real.median()),
                 'windows_per_flight_min': int(lens_real.min()),
                 'windows_per_flight_max': int(lens_real.max())},
        'verdicts_plain': plain,
        'verdicts_run_normalised': norm,
        'by_folder_plain': by_folder(Q_plain),
        'by_folder_run_normalised': by_folder(Q_norm),
        'mean_conf_plain': round(float(Q_plain.max(1).mean()), 3),
        'mean_conf_run_normalised': round(float(Q_norm.max(1).mean()), 3),
    }
    (out / 'length_ablation.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding='utf-8')

    pd.DataFrame({'flight_id': A_real['flight_id'],
                  'cat': cat.to_numpy(),
                  'n_windows': A_real_n['n_windows'].to_numpy(),
                  'pred_plain': [M.CLASSES[i] for i in Q_plain.argmax(1)],
                  'pred_run_normalised': [M.CLASSES[i] for i in Q_norm.argmax(1)],
                  'conf_plain': Q_plain.max(1),
                  'conf_run_normalised': Q_norm.max(1),
                  }).to_csv(out / 'length_ablation_flights.csv', index=False)

    print(f'\nокон на полёт: эталон медиана {lens_ref.median():.0f} '
          f'({lens_ref.min()}-{lens_ref.max()}), свои {lens_real.median():.0f} '
          f'({lens_real.min()}-{lens_real.max()})')
    print(f'\nвердикты как в E6:        {plain}')
    print(f'вердикты с run_* в долях: {norm}')
    print(f'уверенность: {res["mean_conf_plain"]:.3f} и {res["mean_conf_run_normalised"]:.3f}')
    print(f'\nотчёт: {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

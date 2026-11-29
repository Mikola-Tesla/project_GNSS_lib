#!/usr/bin/env python3
"""
mydata_e6_windows.py -- E6 на своих логах с разбором по окнам и отрезкам.

Штатный `uav_e6_mini.py` выдаёт вердикт на полёт: одна метка на 112 записей.
В `dataReal` атака включается и выключается внутри полёта, поэтому вердикт на
полёт почти всегда «смешанный». Этот скрипт повторяет обучение E6 в
сокращённом режиме (тот же эталон, тот же XGBoost, те же признаки) и сохраняет
предсказание на каждое окно, чтобы метрики можно было считать по однородным
отрезкам.

Режим сокращённый: обучение на 9 эталонных полётах без кросс-валидации,
конформных множеств и гейта распределения. Числа несопоставимы с E6 отчёта.

Актуальный путь для своих логов это `scripts/uav_e6_crossfit.py`: там эталон из 94
полётов PX4 SIH и кросс-валидация по полётам. Этот скрипт оставлен как смоук на
минимальном эталоне и как источник `build_segments`.

Пример:
  python scripts/mydata_e6_windows.py \\
      --ref my_data/ref/t1_windows.csv \\
      --real my_data/ulg/features_all/windows.csv \\
      --out my_data/ulg/reports/uav_windows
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

FAMILIES = ('nominal', 'spoof', 'gps_degrade', 'sensor_fault')


def build_segments(w: pd.DataFrame) -> pd.DataFrame:
    """Склеивает подряд идущие окна одного семейства в однородный отрезок."""
    w = w.sort_values(['flight_id', 't_start']).reset_index(drop=True)
    new_seg = (w['flight_id'] != w['flight_id'].shift()) | (w['family'] != w['family'].shift())
    w['segment_index'] = new_seg.cumsum()
    return w


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--repo', default=str(ROOT / 'uav_gnss_triage'))
    ap.add_argument('--ref', default='my_data/ref/t1_windows.csv')
    ap.add_argument('--real', default='my_data/ulg/features_all/windows.csv')
    ap.add_argument('--out', default='my_data/ulg/reports/uav_windows')
    ap.add_argument('--min-windows', type=int, default=3,
                    help='минимальная длина отрезка для метрик по отрезкам')
    args = ap.parse_args()

    M = load_module(Path(args.repo).resolve())

    ref = pd.read_csv(args.ref)
    ref = ref[ref.get('source', 'sih') == 'sih'].reset_index(drop=True)
    W = M.engineer(ref)
    feats = [c for c in W.columns
             if c not in M.META and not c.startswith('rx_')
             and pd.api.types.is_numeric_dtype(W[c])]
    model = M.fit(M.make_xgb(0), W[feats], W['window_label'])

    real = pd.read_csv(args.real)
    R = M.engineer(real)
    if len(R) != len(real):
        raise SystemExit(f'engineer() изменил число окон: {len(real)} -> {len(R)}')

    P = np.asarray(M.predict_proba(model, R[feats]))
    pred = [M.CLASSES[int(i)] for i in P.argmax(axis=1)]
    conf = P.max(axis=1)

    out = R[['flight_id', 't_start', 't_end', 'family']].copy()
    out['pred'] = pred
    out['conf'] = conf
    for i, name in enumerate(M.CLASSES):
        out[f'p_{name}'] = P[:, i]
    out = build_segments(out)

    dest = Path(args.out)
    dest.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest / 'e6_window_predictions.csv', index=False)

    lab = out[out['family'] != 'unlabelled']
    summary: dict = {
        'reference_flights': int(W.flight_id.nunique()),
        'reference_windows': int(len(W)),
        'real_flights': int(out.flight_id.nunique()),
        'real_windows': int(len(out)),
        'labelled_windows': int(len(lab)),
        'window_accuracy': round(float((lab['pred'] == lab['family']).mean()), 6),
        'window_pred_frac': {c: round(float((out['pred'] == c).mean()), 4)
                             for c in M.CLASSES},
        'mean_conf': round(float(out['conf'].mean()), 6),
    }

    # Матрица ошибок по окнам: строки - истина, столбцы - предсказание.
    cm = pd.crosstab(lab['family'], lab['pred'])
    cm.to_csv(dest / 'e6_window_confusion.csv')

    # Отрезки: однородный участок полёта, длина не меньше min_windows.
    g = out.groupby('segment_index').agg(
        flight_id=('flight_id', 'first'), family=('family', 'first'),
        t_start=('t_start', 'min'), t_end=('t_end', 'max'), n_windows=('pred', 'size'))
    g['pred'] = out.groupby('segment_index')['pred'].agg(lambda s: s.value_counts().index[0])
    g['pred_share'] = out.groupby('segment_index')['pred'].agg(
        lambda s: float(s.value_counts().iloc[0] / len(s)))
    g['mean_conf'] = out.groupby('segment_index')['conf'].mean()
    g = g.reset_index()
    g.to_csv(dest / 'e6_segments.csv', index=False)

    seg = g[(g['n_windows'] >= args.min_windows) & (g['family'] != 'unlabelled')]
    summary['segments_total'] = int(len(g))
    summary['segments_scored'] = int(len(seg))
    summary['segment_accuracy'] = round(float((seg['pred'] == seg['family']).mean()), 6) \
        if len(seg) else None
    per_fam = {}
    for f in FAMILIES:
        s = seg[seg['family'] == f]
        if not len(s):
            continue
        tp = int((s['pred'] == f).sum())
        per_fam[f] = {
            'segments': int(len(s)),
            'detected_as_self': tp,
            'recall': round(tp / len(s), 4),
            'pred_frac': {c: round(float((s['pred'] == c).mean()), 3) for c in M.CLASSES},
        }
    summary['segments_by_family'] = per_fam

    (dest / 'e6_window_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')

    print(f'окон: {len(out)}, из них с меткой: {len(lab)}')
    print(f'точность по окнам: {summary["window_accuracy"]:.4f}')
    print('\nматрица ошибок (строки - истина):')
    print(cm.to_string())
    print(f'\nотрезков всего: {len(g)}, в метриках: {len(seg)}')
    print(f'точность по отрезкам: {summary["segment_accuracy"]}')
    print('\nпо семействам:')
    for f, b in per_fam.items():
        print(f'  {f:12s} отрезков {b["segments"]:4d} верно {b["detected_as_self"]:4d} '
              f'recall {b["recall"]:.3f} предсказания {b["pred_frac"]}')
    print(f'\nотчёт: {dest}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

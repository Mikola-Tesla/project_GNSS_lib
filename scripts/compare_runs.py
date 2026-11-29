#!/usr/bin/env python3
"""
compare_runs.py -- сводное сравнение прогонов: их датасеты против наших.

Читает результаты, которые оставляют конвейеры, и сводит числовые метрики
в один JSON (имя прогона -> метрики). Текстовых отчётов не пишет:
  * HO-LLN: results/tables/dataset1_main_comparison.csv (их данные, внутренний тест)
           results/tables/dataset2_external_comparison.csv (внешний тест, наши данные)
  * uav_gnss_triage: reports/*/e6_real_summary.json и e6_real_flight_verdicts.csv
  * любые дополнительные CSV, указанные через --csv имя=путь

Примеры:
  python scripts/compare_runs.py --ho-lln ho_lln/repo/results/tables --out my_data/reports/compare.json
  python scripts/compare_runs.py --ho-lln ho_lln/repo/results/tables --uav uav_gnss_triage/reports/v4_mydata
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import numpy as np

METRIC_HINTS = ('f1', 'far', 'fnr', 'acc', 'precision', 'recall', 'auroc', 'auprc',
                'adr', 'delay', 'nees', 'ate', 'tpr', 'fpr')


def read_csv_safe(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:                                   # noqa: BLE001
        return None


def numeric_metrics(df: pd.DataFrame) -> dict:
    """Вытаскивает числовые метрики из строки/строк таблицы сравнения."""
    out = {}
    for c in df.columns:
        low = str(c).lower()
        if not any(h in low for h in METRIC_HINTS):
            continue
        vals = pd.to_numeric(df[c], errors='coerce').dropna()
        if vals.empty:
            continue
        out[str(c)] = float(vals.mean())
    return out


def external_has_labels(root: Path) -> bool:
    """Есть ли в наших данных хоть одна атакованная строка.

    Если разметки нет, конвертер ставит Data Type=0 всем строкам. Тогда F1, AUPRC и
    FPR по внешнему набору считать нельзя: они получаются нулевыми не потому, что
    модель ошиблась, а потому, что в наборе нет ни одного положительного примера.
    """
    npz = root / 'dataset2_external_predictions.npz'
    if not npz.exists():
        return True
    try:
        d = np.load(npz, allow_pickle=True)
        if 'labels' not in d.files:
            return True
        return bool(np.asarray(d['labels']).max() > 0)
    except Exception:                                   # noqa: BLE001
        return True


def ho_lln_tables(root: Path) -> list[tuple[str, dict]]:
    """Возвращает список (название набора, метрики) по таблицам HO-LLN."""
    rows = []
    main = read_csv_safe(root / 'dataset1_main_comparison.csv')
    if main is not None:
        proposed = main[main.iloc[:, 0].astype(str).str.contains('proposed', case=False, na=False)]
        rows.append(('AV-GPS Dataset-1 (их данные, внутренний тест)',
                     numeric_metrics(proposed if not proposed.empty else main)))
    ext = read_csv_safe(root / 'dataset2_external_comparison.csv')
    if ext is not None and external_has_labels(root):
        proposed = ext[ext.iloc[:, 0].astype(str).str.contains('proposed', case=False, na=False)]
        rows.append(('Dataset-2 / внешний тест (наши данные)',
                     numeric_metrics(proposed if not proposed.empty else ext)))
    online = read_csv_safe(root / 'dataset3_online_case_study.csv')
    if online is not None:
        rows.append(('Dataset-3 (онлайн-кейс)', numeric_metrics(online)))
    return rows


def uav_e6(root: Path) -> list[tuple[str, dict]]:
    rows = []
    summ = root / 'e6_real_summary.json'
    if summ.exists():
        d = json.loads(summ.read_text(encoding='utf-8'))
        rows.append(('uav_gnss_triage E6, наши логи', d))
    verdicts = read_csv_safe(root / 'e6_real_flight_verdicts.csv')
    if verdicts is not None and 'pred' in verdicts.columns:
        rows.append(('распределение вердиктов', dict(verdicts['pred'].value_counts())))
    mini = root / 'e6_mini_summary.json'
    if mini.exists():
        d = json.loads(mini.read_text(encoding='utf-8'))
        flat = {k: v for k, v in d.items() if isinstance(v, (int, float))}
        flat['режим'] = d.get('mode', '')
        rows.append(('uav, сокращённый режим', flat))
    return rows


def ho_lln_unlabelled(root: Path) -> list[tuple[str, dict]]:
    """Сводка по предсказаниям на внешнем наборе без разметки.

    Метрики качества (F1, AUPRC) требуют меток, поэтому для своих логов считаем
    только долю строк выше порога и длиннейшую серию подтверждений.
    """
    npz = root / 'dataset2_external_predictions.npz'
    th_json = root / 'proposed_threshold_selection.json'
    if not npz.exists():
        return []
    d = np.load(npz, allow_pickle=True)
    p = d['probabilities'].astype(float)
    theta = 0.6
    if th_json.exists():
        theta = float(json.loads(th_json.read_text(encoding='utf-8')).get('theta', theta))
    hit = p >= theta
    run, best = 0, 0
    for v in hit:
        run = run + 1 if v else 0
        best = max(best, run)
    labels = d['labels'] if 'labels' in d.files else None
    has_attack = bool(labels is not None and labels.max() > 0)
    metrics = {'строк': int(len(p)), 'порог theta': theta,
               'доля строк выше порога': float(hit.mean()),
               'средняя вероятность': float(p.mean()),
               'длиннейшая серия выше порога': int(best),
               'разметка атаки есть': 'да' if has_attack else 'нет'}
    return [('HO-LLN, внешний набор', metrics)]


def segments_block(path: Path) -> list[tuple[str, dict]]:
    """Сколько сегментов HO-LLN увидел в склейке наших полётов.

    Если сегментов больше, чем файлов, значит внутри полёта был разрыв или сброс
    счётчика времени: такие места модель считает границей и сбрасывает состояние.
    """
    if not path.exists():
        return []
    d = json.loads(path.read_text(encoding='utf-8'))
    metrics = {'сегментов': int(d.get('segment_count', 0)),
               'строк': int(d.get('rows', 0)),
               'медиана длины сегмента': int(round(float(d.get('median_segment_length', 0.0)))),
               'самый короткий сегмент': int(d.get('min_segment_length', 0)),
               'самый длинный сегмент': int(d.get('max_segment_length', 0))}
    return [('наши данные, сегментация', metrics)]


def to_records(rows: list[tuple[str, dict]]) -> dict:
    """Сводит метрики в словарь имя прогона -> метрики."""
    return {name: m for name, m in rows}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ho-lln', default=None, help='папка results/tables проекта HO-LLN')
    ap.add_argument('--uav', default=None, help='папка reports с e6_real_*')
    ap.add_argument('--segments', default=None,
                    help='JSON от check_segments.py: сколько сегментов в наших полётах')
    ap.add_argument('--csv', action='append', default=[], help='дополнительно: имя=путь к CSV')
    ap.add_argument('--out', default=None, help='куда записать JSON сводки')
    args = ap.parse_args()

    rows: list[tuple[str, dict]] = []
    if args.ho_lln:
        rows += ho_lln_tables(Path(args.ho_lln))
        rows += ho_lln_unlabelled(Path(args.ho_lln))
    if args.uav:
        rows += uav_e6(Path(args.uav))
    if args.segments:
        rows += segments_block(Path(args.segments))
    for spec in args.csv:
        if '=' not in spec:
            print(f'пропущено (нужен формат имя=путь): {spec}')
            continue
        name, path = spec.split('=', 1)
        df = read_csv_safe(Path(path))
        if df is None:
            print(f'нет файла: {path}')
            continue
        rows.append((name, numeric_metrics(df)))

    out_json = to_records(rows)
    print(json.dumps(out_json, ensure_ascii=False, indent=2))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(out_json, ensure_ascii=False, indent=2) + '\n',
                       encoding='utf-8')
        print(f'записано: {out}')
    return 0 if rows else 1


if __name__ == '__main__':
    raise SystemExit(main())

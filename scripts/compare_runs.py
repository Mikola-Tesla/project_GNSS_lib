#!/usr/bin/env python3
"""
compare_runs.py -- сводное сравнение прогонов: их датасеты против наших.

Читает результаты, которые оставляют конвейеры, и собирает одну Markdown-таблицу:
  * HO-LLN: results/tables/dataset1_main_comparison.csv (их данные, внутренний тест)
           results/tables/dataset2_external_comparison.csv (внешний тест, наши данные)
  * uav_gnss_triage: reports/*/e6_real_summary.json и e6_real_flight_verdicts.csv
  * любые дополнительные CSV, указанные через --csv имя=путь

Примеры:
  python scripts/compare_runs.py --ho-lln ho_lln/repo/results/tables --out my_data/reports/compare.md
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


HEADER = """# Сравнение прогонов: данные автора против наших логов

Слева направо: чем дальше колонка, тем «новее» данные.

- `AV-GPS Dataset-1` это внутренний тест автора: модель обучалась на других полётах
  того же датасета. Это верхняя граница качества, с ней сверяются числа отчёта.
- `Dataset-2 / внешний тест` это наши логи. Модель их не видела: обучалась на данных
  автора, порог выбирался на валидации автора. Просадка относительно Dataset-1 и есть
  честная цена переноса на другой борт и другой приёмник. Важно: порог переносится
  хуже, чем ранжирование. Если AUROC остаётся высоким, а F1 падает и FPR растёт,
  значит модель по-прежнему отделяет атаку от нормы, но её вероятности сдвинуты и
  порог 0.6 стал слишком низким для ваших данных.
- `Dataset-3` онлайн-кейс автора, к нашим данным отношения не имеет, оставлен для полноты.
- `HO-LLN, внешний набор` это сырые вероятности по нашим строкам без метрик качества:
  доля строк выше порога и длиннейшая серия подтверждений. Если разметки атак нет,
  F1 и AUPRC посчитать нельзя, и это нормально: колонка Dataset-2 в таблице тогда
  пропадает, чтобы нули не читались как провал модели.
- `uav, сокращённый режим` это вердикты uav_gnss_triage на неполном эталонном наборе.
  Числа несопоставимы с E6 отчёта (нет кросс-валидации, конформных множеств и гейта).
- `наши данные, сегментация` это проверка склейки логов: сколько отдельных полётов
  конвейер увидит внутри одного файла. Если сегментов больше одного, файл содержит
  несколько полётов подряд, и метрики по нему считаются с оговоркой.

"""


LABELS = {
    # HO-LLN, сырые вероятности на внешнем наборе
    'строк': 'строк в наборе',
    'порог theta': 'порог вероятности theta',
    # uav, сокращённый режим
    'reference_flights': 'эталонных полётов',
    'reference_windows': 'эталонных окон',
    'real_flights': 'наших полётов',
    'real_windows': 'наших окон',
    'missing_features': 'отсутствует признаков',
    'missing_frac_mean': 'доля пустых признаков',
    'mean_conf': 'средняя уверенность',
    'frac_with_alert_episode': 'доля полётов с тревогой',
    'verdicts_reliable': 'вердикты достоверны',
    'режим': 'режим обучения',
    # сегментация наших полётов
    'сегментов': 'сегментов в склейке',
    'медиана длины сегмента': 'медиана длины сегмента, строк',
    'самый короткий сегмент': 'самый короткий сегмент, строк',
    'самый длинный сегмент': 'самый длинный сегмент, строк',
}


def fmt(v) -> str:
    if v is None:
        return '-'
    if isinstance(v, bool):
        return 'да' if v else 'нет'
    if isinstance(v, float):
        return f'{v:.4f}'
    return str(v)


def to_markdown(rows: list[tuple[str, dict]]) -> str:
    keys, seen = [], set()
    for _, m in rows:
        for k in m:
            if k not in seen:
                seen.add(k)
                keys.append(k)
    if not keys:
        return '_нет данных для сравнения_\n'

    lines = [HEADER.rstrip(), '',
             '| Метрика | ' + ' | '.join(n for n, _ in rows) + ' |',
             '|---|' + '---:|' * len(rows)]
    for k in keys:
        cells = [fmt(m.get(k)) for _, m in rows]
        lines.append(f'| {LABELS.get(k, k)} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines) + '\n'


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ho-lln', default=None, help='папка results/tables проекта HO-LLN')
    ap.add_argument('--uav', default=None, help='папка reports с e6_real_*')
    ap.add_argument('--segments', default=None,
                    help='JSON от check_segments.py: сколько сегментов в наших полётах')
    ap.add_argument('--csv', action='append', default=[], help='дополнительно: имя=путь к CSV')
    ap.add_argument('--out', default=None, help='куда записать Markdown')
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

    md = to_markdown(rows)
    print(md)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md, encoding='utf-8')
        print(f'записано: {out}')
    return 0 if rows else 1


if __name__ == '__main__':
    raise SystemExit(main())

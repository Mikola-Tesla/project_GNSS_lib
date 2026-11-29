#!/usr/bin/env python3
"""
analyze_ho_lln_mydata.py -- разбор прогона HO-LLN на своих логах.

Штатный `dataset2_external_comparison.csv` даёт одну строку на весь внешний
набор. Для отчёта нужно больше:

- метрики по семействам (`nominal`, `spoof`, `gps_degrade`), потому что в
  `dataReal` атака включается и выключается внутри одного полёта;
- метрики при авторском пороге theta=0.6 и при пороге, подобранном на своих
  данных (чтобы отделить качество ранжирования от калибровки);
- сводка по полётам: доля тревог, максимум и среднее вероятности.

Скрипт только читает артефакты прогона и ничего не пересчитывает в модели.

Пример:
  python scripts/analyze_ho_lln_mydata.py \\
      --npz ho_lln/mydata_run/results/tables/dataset2_external_predictions.npz \\
      --avgps "my_data/ulg/mapped_all/*_avgps.csv" \\
      --wide my_data/ulg/all \\
      --out my_data/ulg/reports/ho_lln_all
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT / 'ho_lln' / 'repo'
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

FAMILIES = ('nominal', 'spoof', 'gps_degrade', 'unlabelled')


def expand(pattern: str) -> list[Path]:
    """Тот же порядок файлов, что был у run_mydata_ho_lln.py."""
    hits = glob.glob(pattern)
    return [Path(h) for h in hits if Path(h).exists()]


def load_families(avgps: list[Path], wide_dir: Path) -> np.ndarray:
    """Семейство на каждую строку Dataset-2 в порядке склейки.

    `mydata_to_avgps.py` не переносит `family`, зато широкий CSV содержит
    ровно те же строки в том же порядке, поэтому семейство берётся оттуда.
    """
    parts = []
    for p in avgps:
        wide = wide_dir / (p.stem.replace('_avgps', '') + '.csv')
        if not wide.exists():
            raise SystemExit(f'нет широкого CSV для {p.name}: искали {wide}')
        n_avgps = sum(1 for _ in open(p, encoding='utf-8-sig')) - 1
        # У логов без xlsx колонки family нет: такие строки идут как unlabelled.
        cols = pd.read_csv(wide, nrows=0).columns
        if 'family' in cols:
            fam = pd.read_csv(wide, usecols=['family'])
            if len(fam) != n_avgps:
                raise SystemExit(f'разное число строк: {p.name} {n_avgps}, '
                                 f'{wide.name} {len(fam)}')
            parts.append(fam['family'].astype(str).to_numpy())
        else:
            parts.append(np.full(n_avgps, 'unlabelled', dtype=object))
    return np.concatenate(parts)


def alarm_from_scores(probs: np.ndarray, labels_len: int, threshold: float,
                      persistence: int, valid: np.ndarray) -> np.ndarray:
    """Правило автора: тревога после N_p подряд идущих превышений порога."""
    from src.evaluation.alarm_rules import apply_persistence_rule_1d
    decisions = (probs >= threshold).astype(np.int64)
    return apply_persistence_rule_1d(decisions, persistence=persistence,
                                     valid_mask=valid)


def score_block(y: np.ndarray, p: np.ndarray, alarm: np.ndarray) -> dict:
    out = {'rows': int(len(y)), 'positives': int(y.sum())}
    if len(np.unique(y)) > 1:
        out['auroc'] = round(float(roc_auc_score(y, p)), 6)
        out['auprc'] = round(float(average_precision_score(y, p)), 6)
    else:
        out['auroc'] = None
        out['auprc'] = None
    out['f1'] = round(float(f1_score(y, alarm, zero_division=0)), 6)
    out['precision'] = round(float(precision_score(y, alarm, zero_division=0)), 6)
    out['recall'] = round(float(recall_score(y, alarm, zero_division=0)), 6)
    tn = int(((y == 0) & (alarm == 0)).sum())
    fp = int(((y == 0) & (alarm == 1)).sum())
    out['fpr'] = round(float(fp / max(fp + tn, 1)), 6)
    return out


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Порог, максимизирующий F1 по строкам (без персистентности)."""
    grid = np.unique(np.round(np.quantile(p, np.linspace(0.5, 0.999, 200)), 4))
    best_t, best_f1 = 0.5, -1.0
    for t in grid:
        pred = (p >= t).astype(np.int64)
        f1 = f1_score(y, pred, zero_division=0)
        if f1 > best_f1:
            best_t, best_f1 = float(t), float(f1)
    return round(best_t, 4), round(best_f1, 6)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--npz', required=True, help='dataset2_external_predictions.npz')
    ap.add_argument('--avgps', required=True, help='маска наших CSV в формате AV-GPS')
    ap.add_argument('--wide', default='my_data/ulg/all',
                    help='папка с широкими CSV (там колонка family)')
    ap.add_argument('--out', required=True, help='куда писать JSON и CSV')
    ap.add_argument('--threshold', type=float, default=0.6, help='порог автора')
    ap.add_argument('--persistence', type=int, default=8, help='N_p автора')
    args = ap.parse_args()

    z = np.load(args.npz, allow_pickle=True)
    probs = z['probabilities'].astype(float)
    lab = z['labels'].astype(np.int64)
    valid = z['valid_mask'].astype(np.int64)
    rows = z['row_indices'].astype(np.int64)

    avgps = expand(args.avgps)
    if not avgps:
        raise SystemExit(f'не найдено ни одного CSV по маске {args.avgps}')
    families = load_families(avgps, Path(args.wide))
    if len(families) != len(lab):
        raise SystemExit(f'строк в наших CSV {len(families)}, '
                         f'в предсказаниях {len(lab)}')

    # Сверка: labels из npz должны совпасть с Data Type в тех же строках.
    data_type = np.concatenate([pd.read_csv(p, usecols=['Data Type'])['Data Type']
                                .to_numpy(dtype=np.int64) for p in avgps])
    agree = float((data_type == lab).mean())
    print(f'сверка порядка файлов: Data Type совпал в {agree:.4%} строк')
    if agree < 0.999:
        print('ВНИМАНИЕ: порядок строк не совпал, семейства могут быть смещены')

    # Границы файлов: персистентность не должна перетекать между полётами.
    sizes = [sum(1 for _ in open(p, encoding='utf-8-sig')) - 1 for p in avgps]
    file_of_row = np.repeat(np.arange(len(sizes)), sizes)

    alarm = np.zeros(len(probs), dtype=np.int64)
    start = 0
    for n in sizes:
        sl = slice(start, start + n)
        alarm[sl] = alarm_from_scores(probs[sl], n, args.threshold,
                                      args.persistence, valid[sl])
        start += n

    ok = valid == 1
    y, p, a, fam = lab[ok], probs[ok], alarm[ok], families[ok]

    result: dict = {
        'files': len(avgps),
        'rows_total': int(len(lab)),
        'rows_valid': int(ok.sum()),
        'threshold': args.threshold,
        'persistence': args.persistence,
        'order_agreement': round(agree, 6),
    }
    result['overall_threshold'] = score_block(y, p, a)

    t_best, f1_best = best_f1_threshold(y, p)
    pred_best = (p >= t_best).astype(np.int64)
    result['overall_best_threshold'] = {
        'threshold': t_best, 'f1': f1_best,
        'precision': round(float(precision_score(y, pred_best, zero_division=0)), 6),
        'recall': round(float(recall_score(y, pred_best, zero_division=0)), 6),
        'fpr': round(float(((y == 0) & (pred_best == 1)).sum() /
                           max(int((y == 0).sum()), 1)), 6),
    }

    result['by_family'] = {}
    for f in FAMILIES:
        m = fam == f
        if not m.any():
            continue
        block = {'rows': int(m.sum()),
                 'share': round(float(m.mean()), 4),
                 'mean_prob': round(float(p[m].mean()), 4),
                 'alarm_frac': round(float(a[m].mean()), 4)}
        if f != 'nominal':
            block['detect_rate_at_theta'] = round(float(a[m].mean()), 4)
        result['by_family'][f] = block

    # Один-против-нормы: насколько хорошо модель отделяет семейство от нормы.
    result['family_vs_nominal'] = {}
    nom = fam == 'nominal'
    for f in ('spoof', 'gps_degrade'):
        m = fam == f
        if m.any() and nom.any():
            yy = np.concatenate([np.ones(int(m.sum())), np.zeros(int(nom.sum()))])
            pp = np.concatenate([p[m], p[nom]])
            result['family_vs_nominal'][f] = {
                'auroc': round(float(roc_auc_score(yy, pp)), 6),
                'auprc': round(float(average_precision_score(yy, pp)), 6),
            }

    # По полётам: доля тревог и вероятности.
    per_file = []
    start = 0
    for i, n in enumerate(sizes):
        sl = slice(start, start + n)
        f_local = families[sl]
        v_local = valid[sl] == 1
        if v_local.any():
            fam_counts = pd.Series(f_local[v_local]).value_counts()
            dominant = str(fam_counts.index[0])
            per_file.append({
                'flight_id': avgps[i].stem.replace('_avgps', ''),
                'rows': int(n),
                'dominant_family': dominant,
                'share_dominant': round(float(fam_counts.iloc[0] / fam_counts.sum()), 4),
                'alarm_frac': round(float(alarm[sl][v_local].mean()), 4),
                'max_prob': round(float(probs[sl][v_local].max()), 4),
                'mean_prob': round(float(probs[sl][v_local].mean()), 4),
            })
        start += n
    pf = pd.DataFrame(per_file)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'ho_lln_mydata_metrics.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    pf.to_csv(out / 'ho_lln_mydata_flights.csv', index=False)

    print(f'\nстрок: {len(y)} (валидных), файлов: {len(avgps)}')
    print(f'порог {args.threshold}, N_p={args.persistence}')
    for k, v in result['overall_threshold'].items():
        print(f'  {k}: {v}')
    print(f'\nлучший порог на своих данных: {t_best}, F1 {f1_best}')
    print('\nпо семействам:')
    for f, b in result['by_family'].items():
        print(f'  {f:12s} строк {b["rows"]:7d} доля {b["share"]:.3f} '
              f'тревог {b["alarm_frac"]:.3f} средняя p {b["mean_prob"]:.3f}')
    print('\nсемейство против нормы:')
    for f, b in result['family_vs_nominal'].items():
        print(f'  {f:12s} AUROC {b["auroc"]:.4f} AUPRC {b["auprc"]:.4f}')
    print(f'\nотчёт: {out / "ho_lln_mydata_metrics.json"}')
    print(f'полёты: {out / "ho_lln_mydata_flights.csv"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

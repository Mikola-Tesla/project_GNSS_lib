"""Невязка как простой бейзлайн на той же сетке, что и RNN.

RNN оценивает отклонение прогноза на четырёх каналах, прореженных до 5 Гц.
Чтобы сравнивать честно, здесь считается AUROC сырой невязки на тех же самых
строках и с теми же масками: прореживание, прогрев окна, исключение строк без
метки. Никакого обучения, только порог по квантилю обучающих норм.

Запуск:
    python scripts/rnn_baseline.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
NORMAL_CAT = '1 нормальный полет'


def main() -> int:
    cfg = json.loads((ROOT / 'my_data/reports/rnn_mydata/rnn_config.json')
                     .read_text(encoding='utf-8'))
    step = int(cfg['resample'])
    window = int(cfg['window'])

    cats = pd.read_csv(ROOT / 'my_data/ulg/file_categories.csv')
    res = pd.read_csv(ROOT / 'ho_lln/mydata_run/data/interim/dataset2_residual.csv',
                      usecols=['residual_norm_m'])['residual_norm_m'].to_numpy()

    flights = {}
    offset = 0
    for log, n, cat in zip(cats['log'], cats['rows'], cats['cat']):
        p = ROOT / 'my_data/ulg/all' / f'{log}.csv'
        head = pd.read_csv(p, nrows=0).columns
        fam = (pd.read_csv(p, usecols=['family'])['family'].astype(str).to_numpy()
               if 'family' in head else np.full(n, 'unlabelled', dtype=object))
        r = res[offset:offset + n][::step]
        offset += n
        f = fam[::step]
        if np.all(f == 'unlabelled'):
            continue
        # NaN в невязке это строки без решения ГНСС. Они остаются NaN, а из
        # метрик выпадают по маске конечных значений.
        flights[log] = {'cat': cat, 'fam': f, 'res': r}

    hold = pd.read_csv(ROOT / 'my_data/reports/rnn_mydata/rnn_flights.csv')
    norm_logs = [l for l, f in flights.items() if f['cat'] == NORMAL_CAT]
    holdout = set(hold.loc[hold['split'] == 'norm_holdout', 'log'])
    train_logs = [l for l in norm_logs if l not in holdout]

    # Порог: 99-й процентиль невязки на обучающих нормах, прогрев окна пропущен.
    train_vals = np.concatenate([flights[l]['res'][window:] for l in train_logs])
    train_vals = train_vals[np.isfinite(train_vals)]
    q99 = float(np.percentile(train_vals, 99))

    def collect(logs, truth):
        s, y = [], []
        for l in logs:
            f = flights[l]
            r = f['res'][window:]
            fam = f['fam'][window:]
            ok = np.isfinite(r)
            if truth == 'folder':
                s.append(r[ok])
                y.append(np.full(int(ok.sum()), 0 if l in norm_logs else 1, dtype=int))
            else:
                ok = ok & (fam != 'unlabelled')
                s.append(r[ok])
                y.append((fam[ok] != 'nominal').astype(int))
        return np.concatenate(s), np.concatenate(y)

    attack_logs = [l for l, f in flights.items() if f['cat'] != NORMAL_CAT]
    rows = []
    for truth in ('xlsx', 'folder'):
        s_a, y_a = collect(attack_logs, truth)
        s_n, y_n = collect(sorted(holdout), 'folder')
        s = np.concatenate([s_a, s_n])
        y = np.concatenate([y_a, np.zeros(len(s_n), dtype=int)])
        rows.append({
            'test': f'атаки против отложенных норм ({truth})',
            'n': int(len(y)), 'pos_frac': round(float(y.mean()), 4),
            'auroc': round(float(roc_auc_score(y, s)), 4),
            'auprc': round(float(average_precision_score(y, s)), 4),
            'alarm_frac': round(float((s > q99).mean()), 4),
            'alarm_frac_normal': round(float((s_n > q99).mean()), 4),
        })
    for cat in sorted({f['cat'] for f in flights.values()} - {NORMAL_CAT}):
        logs = [l for l, f in flights.items() if f['cat'] == cat]
        s_a, y_a = collect(logs, 'xlsx')
        s_n, _ = collect(norm_logs, 'folder')
        s = np.concatenate([s_a, s_n])
        y = np.concatenate([y_a, np.zeros(len(s_n), dtype=int)])
        rows.append({
            'test': f'{cat} против нормы (xlsx)',
            'n': int(len(y)), 'pos_frac': round(float(y.mean()), 4),
            'auroc': round(float(roc_auc_score(y, s)), 4),
            'auprc': round(float(average_precision_score(y, s)), 4),
            'alarm_frac': round(float((s > q99).mean()), 4),
            'alarm_frac_normal': round(float((s_n > q99).mean()), 4),
        })

    t = pd.DataFrame(rows)
    dest = ROOT / 'my_data/reports/rnn_mydata'
    t.to_csv(dest / 'residual_baseline.csv', index=False)
    (dest / 'residual_baseline.json').write_text(json.dumps({
        'resample': step, 'window': window, 'q99_residual': q99,
        'train_flights': len(train_logs), 'holdout_flights': len(holdout),
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'порог q99 невязки {q99:.4f} м, обучение на {len(train_logs)} нормах')
    print(t.to_string(index=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

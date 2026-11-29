#!/usr/bin/env python3
"""
uav_e6_mini.py -- сокращённый прогон E6 на своих логах, когда нет полного набора автора.

Штатный E6 в uav_gnss_triage обучается на ~270 симуляционных полётах (4-фолдовое
кросс-обучение, калибровка конформных порогов, гейт распределения). Такой набор
генерируется на виртуальной машине с PX4 SITL и в этот репозиторий не входит.

Этот скрипт повторяет ту же цепочку на том эталонном наборе, который есть под рукой
(например, my_data/ref/t1_windows.csv, 9 полётов), и применяет её к нашим окнам. Отличия от
штатного E6, о которых он честно предупреждает:

  * обучение без кросс-валидации: модель окон и модель полёта видят одни и те же
    эталонные полёты, поэтому их уверенность завышена;
  * конформные множества и гейт распределения не строятся (нет калибровочных полётов);
  * вердикты и доли классов по окнам считаются, но сравнивать их с числами отчёта нельзя.

Скрипт использует функции автора (engineer, make_xgb, fit, predict_proba,
flight_aggregates, fit_temperature, apply_temperature), поэтому признаки и модели
те же, что в sih_model.py.

Примеры:
  python scripts/uav_e6_mini.py --ref my_data/ref/t1_windows.csv --real my_data/features --out my_data/reports/uav_mini
  python scripts/uav_e6_mini.py --ref my_data/ref/t1_windows.csv --real my_data/features --out my_data/reports/uav_mini --allow-reduced
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def load_module(repo_root: Path):
    sys.path.insert(0, str(repo_root / 'src'))
    import sih_model as M            # noqa: PLC0415
    return M


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ref', required=True, help='CSV с эталонными окнами автора (source=sih)')
    ap.add_argument('--real', required=True, help='папка с нашими окнами (windows.csv)')
    ap.add_argument('--out', required=True, help='куда писать вердикты')
    ap.add_argument('--repo', default='uav_gnss_triage', help='папка клона uav_gnss_triage')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--allow-reduced', action='store_true',
                    help='разрешить запуск при меньшем числе эталонных полётов, чем нужно штатному E6')
    args = ap.parse_args()

    repo = Path(args.repo).resolve()
    M = load_module(repo)

    ref_raw = pd.read_csv(args.ref)
    ref_raw = ref_raw[ref_raw.get('source', 'sih') == 'sih'].reset_index(drop=True)
    W = M.engineer(ref_raw)
    feats = [c for c in W.columns
             if c not in M.META and not c.startswith('rx_') and pd.api.types.is_numeric_dtype(W[c])]
    base = [c for c in feats if not (c.endswith('_d1') or c.endswith('_rmax3') or c.endswith('_rel'))]

    F = W.groupby('flight_id').agg(family=('family', 'first'), subtype=('subtype', 'first')).reset_index()
    per_class = F.family.value_counts().to_dict()
    print(f'эталон: {len(F)} полётов, {len(W)} окон, по семействам {per_class}')
    if min(per_class.values()) < 4 or len(per_class) < 4:
        msg = ('эталонного набора не хватает для штатного E6 (нужно >= 4 полётов на каждое '
               'из 4 семейств). Это сокращённый режим: числа несопоставимы с отчётом.')
        print('ВНИМАНИЕ: ' + msg)
        if not args.allow_reduced:
            print('добавьте --allow-reduced, если такой прогон нужен для проверки работоспособности')
            return 3

    real_raw = pd.read_csv(Path(args.real) / 'windows.csv')
    if 'source' in real_raw.columns:
        real_raw = real_raw[real_raw.source == 'real'].reset_index(drop=True)
    missing = [c for c in feats if c not in real_raw.columns]
    Wr = M.engineer(real_raw)
    absent = [c for c in feats if c not in Wr.columns]
    if absent:
        Wr = pd.concat([Wr, pd.DataFrame(np.nan, index=Wr.index, columns=absent)], axis=1)

    print(f'наши окна: {len(Wr)} окон, {Wr.flight_id.nunique()} полётов, '
          f'отсутствует признаков: {len(missing)} из {len(feats)}')

    # модель окон и модель полёта обучаются на эталоне без кросс-валидации
    wmodel = M.fit(M.make_xgb(args.seed), W[feats], W['window_label'])
    P_ref = M.predict_proba(wmodel, W[feats])
    T = M.fit_temperature(P_ref, np.array([M.CLASSES.index(v) for v in W['window_label']]))
    A_ref = M.flight_aggregates(W, P_ref)
    agg_cols = [c for c in A_ref.columns if c not in ('flight_id', 'family', 'subtype')]
    fmodel = M.fit(M.make_flight_model(args.seed), A_ref[agg_cols], A_ref['family'])

    Pr = M.predict_proba(wmodel, Wr[feats])
    Pr_t = M.apply_temperature(Pr, T)
    A_r = M.flight_aggregates(Wr, Pr)
    Q = M.predict_proba(fmodel, A_r[agg_cols])

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for i, fid in enumerate(A_r['flight_id']):
        idx = Wr.groupby('flight_id', sort=False).indices[fid]
        probs = Pr_t[idx]
        order = np.argsort(Wr.iloc[idx]['t_start'].to_numpy())
        p_non = 1.0 - probs[order, 0]
        t = Wr.iloc[idx]['t_start'].to_numpy()[order]
        alert = np.zeros(len(t), bool)
        for k in range(1, len(t)):
            if p_non[k] > 0.5 and p_non[k - 1] > 0.5:
                alert[k - 1] = alert[k] = True
        episodes = int(sum(1 for k in range(len(t)) if alert[k] and (k == 0 or not alert[k - 1])))
        miss_frac = float(Wr.iloc[idx][base].isna().to_numpy().mean())
        row = {'flight_id': fid,
               'pred': M.CLASSES[int(np.argmax(Q[i]))],
               'conf': float(np.max(Q[i])),
               'window_frac_nominal': float((probs.argmax(1) == 0).mean()),
               'alert_episodes': episodes,
               'missing_frac': miss_frac,
               'n_windows': int(len(idx))}
        for c, name in enumerate(M.CLASSES):
            row[f'q_{name}'] = float(Q[i, c])
        rows.append(row)
    S = pd.DataFrame(rows)
    S.to_csv(out / 'e6_mini_flight_verdicts.csv', index=False)

    summ = {'mode': 'reduced_no_crossfit',
            'reference_flights': int(len(F)),
            'reference_windows': int(len(W)),
            'real_flights': int(len(S)),
            'real_windows': int(len(Wr)),
            'missing_features': len(missing),
            'missing_frac_mean': float(S.missing_frac.mean()),
            'mean_conf': float(S.conf.mean()),
            'verdict_frac': {c: float((S.pred == c).mean()) for c in M.CLASSES},
            'frac_with_alert_episode': float((S.alert_episodes > 0).mean()),
            'verdicts_reliable': bool(float(S.missing_frac.mean()) <= 0.3),
            'note': 'Сокращённый режим: обучение без кросс-валидации, без конформных множеств '
                    'и без гейта распределения. Числа несопоставимы с E6 отчёта.'}
    (out / 'e6_mini_summary.json').write_text(json.dumps(summ, ensure_ascii=False, indent=2),
                                              encoding='utf-8')

    print('\nвердикты по полётам:')
    print(S[['flight_id', 'pred', 'conf', 'window_frac_nominal', 'alert_episodes',
             'missing_frac', 'n_windows']].round(3).to_string(index=False))
    bad = S[S.missing_frac > 0.3]
    if not bad.empty:
        print(f'\nВНИМАНИЕ: у {len(bad)} из {len(S)} полётов больше 30% базовых признаков пустые '
              f'(в среднем {bad.missing_frac.mean():.2f}). Модель обучена на полном наборе '
              f'признаков, поэтому её вердикты на таких окнах недостоверны: она видит '
              f'не сигнал, а отсутствие данных. Для содержательного прогона нужен лог '
              f'с невязками EKF, барометром, магнитометром и гироскопом.')
    print(f'\nсводка: {out / "e6_mini_summary.json"}')
    print('напоминание: это сокращённый режим, для чисел отчёта нужен полный набор автора')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

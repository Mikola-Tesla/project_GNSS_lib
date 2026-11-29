#!/usr/bin/env python3
"""
uav_e6_crossfit.py -- E6 в uav_gnss_triage на эталоне PX4 SIH без конформных множеств.

Штатный E6 (`sih_model.py --real_features`) требует 40 обучающих и 20 калибровочных
полётов на каждое из четырёх семейств, то есть около 240 полётов: калибровочные
нужны для конформных порогов и гейта распределения. Здесь эталона меньше, поэтому
воспроизводится только та часть E6, которая от калибровки не зависит:

  * модель окон обучается с кросс-валидацией по полётам (4 фолда, стратификация по
    семейству), температура калибруется на out-of-fold вероятностях;
  * модель полёта обучается на агрегатах out-of-fold, как в `stacked_pipeline`;
  * конформные множества и гейт распределения не строятся.

Качество самого E6 на эталоне измеряется внешним циклом по полётам: эталон делится
на K фолдов, на K-1 обучается вся цепочка, на отложенном фолде считаются метрики.
Это и есть число, с которым можно сравнивать авторский E6.

Отличия от `uav_e6_mini.py`: там модель окон обучалась и оценивалась на одних и тех
же полётах, поэтому уверенность была завышена. Здесь всё, что измеряется, получено
на полётах, которых модель не видела.

Несколько зёрен усредняются: метрики эталона даются как среднее и разброс, а
вероятности на своих логах усредняются по зёрнам (ансамбль по зёрнам).

Пример:
  python scripts/uav_e6_crossfit.py \\
      --ref my_data/ref/sih_mini/windows.csv \\
      --real my_data/ulg/features_all/windows.csv \\
      --out my_data/ulg/reports/uav_crossfit --seeds 0,1,2
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from uav_e6_mini import load_module  # noqa: E402
from mydata_e6_windows import build_segments  # noqa: E402

FAMILIES = ('nominal', 'spoof', 'gps_degrade', 'sensor_fault')


def feature_columns(M, W: pd.DataFrame) -> list[str]:
    return [c for c in W.columns
            if c not in M.META and not c.startswith('rx_')
            and pd.api.types.is_numeric_dtype(W[c])]


def fit_pipeline(M, W: pd.DataFrame, feats: list[str], seed: int):
    """Полная цепочка E6 на обучающих полётах (кросс-валидация внутри)."""
    return M.stacked_pipeline(W, feats, seed)


def predict(M, W: pd.DataFrame, feats: list[str], pipe):
    """Вероятности окон, агрегаты полётов и вероятности классов полёта."""
    wmodel, fmodel, agg_cols, T = pipe
    P = np.asarray(M.predict_proba(wmodel, W[feats]))
    P_t = np.asarray(M.apply_temperature(P, T))
    A = M.flight_aggregates(W, P)
    Q = np.asarray(M.predict_proba(fmodel, A[agg_cols]))
    return P_t, A, Q


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--repo', default=str(ROOT / 'uav_gnss_triage'))
    ap.add_argument('--ref', default='my_data/ref/sih_mini/windows.csv')
    ap.add_argument('--real', default='my_data/ulg/features_all/windows.csv')
    ap.add_argument('--out', default='my_data/ulg/reports/uav_crossfit')
    ap.add_argument('--folds', type=int, default=4, help='фолдов во внешнем цикле по полётам')
    ap.add_argument('--seeds', default='0', help='зёрна через запятую')
    ap.add_argument('--categories', default='my_data/ulg/file_categories.csv',
                    help='CSV лог -> папка dataReal (для AUROC по папкам); пусто чтобы пропустить')
    ap.add_argument('--min-windows', type=int, default=3)
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(',') if s.strip()]
    M = load_module(Path(args.repo).resolve())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ref = pd.read_csv(args.ref)
    ref = ref[ref.get('source', 'sih') == 'sih'].reset_index(drop=True)
    W = M.engineer(ref)
    feats = feature_columns(M, W)
    F = W.groupby('flight_id').agg(family=('family', 'first'),
                                   subtype=('subtype', 'first')).reset_index()
    per_class = F.family.value_counts().to_dict()
    print(f'эталон: {len(F)} полётов, {len(W)} окон, {len(feats)} признаков, '
          f'по семействам {per_class}')
    short = {k: v for k, v in per_class.items() if v < args.folds}
    if short:
        print(f'ВНИМАНИЕ: в семействах {short} меньше {args.folds} полётов, '
              f'стратификация по фолдам вырождается')
    if min(per_class.values()) < args.folds:
        raise SystemExit('полётов в семействе меньше числа фолдов: внешняя кросс-валидация '
                         'по полётам невозможна')

    real = pd.read_csv(args.real)
    R = M.engineer(real)
    if len(R) != len(real):
        raise SystemExit(f'engineer() изменил число окон: {len(real)} -> {len(R)}')

    # --- внешний цикл по зёрнам: честная оценка E6 на эталонных полётах
    fid = W['flight_id'].to_numpy()
    win_true, win_pred = [], []
    fl_rows = []
    fold_rows = []
    for seed in seeds:
        skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=seed)
        seed_true, seed_pred = [], []
        for k, (tr_i, ho_i) in enumerate(skf.split(F['flight_id'], F['family'])):
            tr = set(F['flight_id'].iloc[tr_i])
            ho = set(F['flight_id'].iloc[ho_i])
            m_tr = np.isin(fid, list(tr))
            m_ho = np.isin(fid, list(ho))
            pipe = fit_pipeline(M, W.loc[m_tr].reset_index(drop=True), feats, seed)
            P_t, A, Q = predict(M, W.loc[m_ho].reset_index(drop=True), feats, pipe)
            pred = [M.CLASSES[i] for i in Q.argmax(1)]
            truth = A['family'].to_list()
            seed_true += W.loc[m_ho, 'window_label'].to_list()
            seed_pred += [M.CLASSES[i] for i in P_t.argmax(1)]
            for f_id, t, p, q in zip(A['flight_id'], truth, pred, Q.max(1)):
                fl_rows.append({'seed': seed, 'fold': k, 'flight_id': f_id,
                                'family': t, 'pred': p, 'conf': float(q)})
            acc = float(np.mean([t == p for t, p in zip(truth, pred)]))
            fold_rows.append({'seed': seed, 'fold': k, 'held_out': len(ho),
                              'flight_accuracy': round(acc, 3)})
            print(f'  зерно {seed} фолд {k}: отложено {len(ho)} полётов, '
                  f'точность вердикта {acc:.3f}')
        win_true += seed_true
        win_pred += seed_pred
    FL = pd.DataFrame(fl_rows)
    FL.to_csv(out / 'e6_reference_folds.csv', index=False)
    pd.DataFrame(fold_rows).to_csv(out / 'e6_reference_fold_scores.csv', index=False)

    y_true = np.array([M.CLASSES.index(v) for v in win_true])
    y_pred = np.array([M.CLASSES.index(v) for v in win_pred])

    def metrics(y_t, y_p, ft, fp) -> dict:
        return {
            'window_accuracy': float(accuracy_score(y_t, y_p)),
            'window_macro_f1': float(f1_score(y_t, y_p, average='macro',
                                              labels=list(range(len(M.CLASSES))),
                                              zero_division=0)),
            'flight_accuracy': float((ft == fp).mean()),
            'flight_macro_f1': float(f1_score(ft, fp, average='macro',
                                              labels=list(M.CLASSES), zero_division=0)),
        }

    pooled = metrics(y_true, y_pred, FL['family'], FL['pred'])
    # метрики по окнам считаются на пуле всех зёрен, по полётам - отдельно на зерно
    seed_metrics = {}
    for s, g in FL.groupby('seed'):
        seed_metrics[int(s)] = {
            'flight_accuracy': round(float((g['family'] == g['pred']).mean()), 4),
            'flight_macro_f1': round(float(f1_score(g['family'], g['pred'], average='macro',
                                                    labels=list(M.CLASSES),
                                                    zero_division=0)), 4),
        }
    fl_acc = [v['flight_accuracy'] for v in seed_metrics.values()]
    ref_metrics = {
        'flights': int(len(F)),
        'windows': int(len(W)),
        'evaluated_flight_folds': int(len(FL)),
        'window_accuracy': round(pooled['window_accuracy'], 4),
        'window_macro_f1': round(pooled['window_macro_f1'], 4),
        'flight_accuracy_mean': round(float(np.mean(fl_acc)), 4),
        'flight_accuracy_min': round(float(np.min(fl_acc)), 4),
        'flight_accuracy_max': round(float(np.max(fl_acc)), 4),
        'per_seed': seed_metrics,
        'by_family': {},
    }
    # по семействам усредняем recall по зёрнам
    for f in FAMILIES:
        s = FL[FL['family'] == f]
        if not len(s):
            continue
        rec = [float((g['pred'] == f).mean()) for _, g in s.groupby('seed')]
        ref_metrics['by_family'][f] = {
            'flights': int(s['flight_id'].nunique()),
            'recall_mean': round(float(np.mean(rec)), 3),
            'recall_min': round(float(np.min(rec)), 3),
            'recall_max': round(float(np.max(rec)), 3),
        }
    cm = confusion_matrix([M.CLASSES.index(v) for v in FL['family']],
                          [M.CLASSES.index(v) for v in FL['pred']],
                          labels=list(range(len(M.CLASSES))))
    pd.DataFrame(cm, index=M.CLASSES, columns=M.CLASSES).to_csv(out / 'e6_reference_confusion.csv')
    print(f'\nэталон, окна: точность {ref_metrics["window_accuracy"]:.4f}, '
          f'macro F1 {ref_metrics["window_macro_f1"]:.4f}')
    print(f'эталон, полёты: точность {ref_metrics["flight_accuracy_mean"]:.4f} '
          f'(от {ref_metrics["flight_accuracy_min"]:.3f} до '
          f'{ref_metrics["flight_accuracy_max"]:.3f} по зёрнам)')
    for f, b in ref_metrics['by_family'].items():
        print(f'  recall {f:12s} {b["recall_mean"]:.3f} '
              f'({b["recall_min"]:.3f}-{b["recall_max"]:.3f})')
    print('матрица ошибок по полётам, все зёрна (строки - истина):')
    print(pd.DataFrame(cm, index=M.CLASSES, columns=M.CLASSES).to_string())

    # --- финальные модели на всём эталоне, усреднение вероятностей по зёрнам
    P_sum = np.zeros((len(R), len(M.CLASSES)))
    Q_sum = np.zeros((len(R.flight_id.unique()), len(M.CLASSES)))
    gate_flags = []
    gate_pct = []
    A_ref = None
    for seed in seeds:
        pipe = fit_pipeline(M, W, feats, seed)
        P_t, A_r, Q = predict(M, R, feats, pipe)
        P_sum += P_t
        Q_sum += Q
        A_ref = A_r
        # гейт распределения: считаем расстояние в пространстве агрегатов и сравниваем
        # с 95-м процентилем эталонных полётов (калибровочных полётов у нас нет)
        wmodel, fmodel, agg_cols, _T = pipe
        P_ref = np.asarray(M.predict_proba(wmodel, W[feats]))
        A_ref_agg = M.flight_aggregates(W, P_ref)
        gate = M.NoveltyGate(q=0.05, seed=seed).fit(A_ref_agg, agg_cols)
        s_ref = np.asarray(gate.scores(A_ref_agg)['mahal'], dtype=float)
        s_real = np.asarray(gate.scores(A_r)['mahal'], dtype=float)
        thr = float(np.nanquantile(s_ref, 0.95))
        gate_flags.append(s_real > thr)
        gate_pct.append([float(np.mean(s_ref <= v)) for v in s_real])
    gate_frac = np.mean(np.vstack(gate_flags), axis=0)
    gate_pct_mean = np.mean(np.vstack(gate_pct), axis=0)
    P_t = P_sum / len(seeds)
    Q = Q_sum / len(seeds)
    A_r = A_ref

    pred = [M.CLASSES[i] for i in P_t.argmax(1)]
    W_pred = R[['flight_id', 't_start', 't_end', 'family']].copy()
    W_pred['pred'] = pred
    W_pred['conf'] = P_t.max(1)
    for i, name in enumerate(M.CLASSES):
        W_pred[f'p_{name}'] = P_t[:, i]
    W_pred = build_segments(W_pred)
    W_pred.to_csv(out / 'e6_window_predictions.csv', index=False)

    V = A_r[['flight_id', 'family']].copy()
    V['pred'] = [M.CLASSES[i] for i in Q.argmax(1)]
    V['conf'] = Q.max(1)
    for i, name in enumerate(M.CLASSES):
        V[f'q_{name}'] = Q[:, i]
    base = [c for c in feats if not (c.endswith('_d1') or c.endswith('_rmax3')
                                     or c.endswith('_rel'))]
    V['missing_frac'] = R.groupby('flight_id')[base].apply(
        lambda d: float(d.isna().to_numpy().mean())).reindex(V['flight_id']).to_numpy()
    V['gate_mahal_frac'] = gate_frac
    V['gate_mahal_percentile'] = gate_pct_mean
    V.to_csv(out / 'e6_flight_verdicts.csv', index=False)

    lab = W_pred[W_pred['family'] != 'unlabelled']
    g = W_pred.groupby('segment_index').agg(
        flight_id=('flight_id', 'first'), family=('family', 'first'),
        t_start=('t_start', 'min'), t_end=('t_end', 'max'), n_windows=('pred', 'size'))
    g['pred'] = W_pred.groupby('segment_index')['pred'].agg(lambda s: s.value_counts().index[0])
    g['pred_share'] = W_pred.groupby('segment_index')['pred'].agg(
        lambda s: float(s.value_counts().iloc[0] / len(s)))
    g['mean_conf'] = W_pred.groupby('segment_index')['conf'].mean()
    g = g.reset_index()
    g.to_csv(out / 'e6_segments.csv', index=False)
    seg = g[(g['n_windows'] >= args.min_windows) & (g['family'] != 'unlabelled')]

    real_metrics = {
        'flights': int(W_pred.flight_id.nunique()),
        'windows': int(len(W_pred)),
        'labelled_windows': int(len(lab)),
        'window_accuracy': round(float((lab['pred'] == lab['family']).mean()), 4),
        'window_accuracy_by_family': {},
        'segments_total': int(len(g)),
        'segments_scored': int(len(seg)),
        'segment_accuracy': round(float((seg['pred'] == seg['family']).mean()), 4) if len(seg) else None,
        'verdict_frac': {c: round(float((V['pred'] == c).mean()), 3) for c in M.CLASSES},
        'mean_conf': round(float(V['conf'].mean()), 3),
        'mean_missing_frac': round(float(V['missing_frac'].mean()), 3),
        'gate_mahal_frac': round(float(V['gate_mahal_frac'].mean()), 3),
        'gate_mahal_median_percentile': round(float(V['gate_mahal_percentile'].median()), 3),
        'segments_by_family': {},
    }
    for f, s in lab.groupby('family'):
        real_metrics['window_accuracy_by_family'][f] = {
            'windows': int(len(s)),
            'accuracy': round(float((s['pred'] == f).mean()), 3),
            'pred_frac': {c: round(float((s['pred'] == c).mean()), 3) for c in M.CLASSES},
        }
    # качество ранжирования: не зависит от того, какой класс победил по вероятности
    ya = (lab['family'] != 'nominal').to_numpy()
    if ya.min() != ya.max():
        real_metrics['window_auroc_attack'] = round(
            float(roc_auc_score(ya, 1.0 - lab['p_nominal'].to_numpy())), 4)
    real_metrics['window_auroc_one_vs_rest'] = {}
    for c in M.CLASSES:
        yc = (lab['family'] == c).to_numpy()
        if yc.min() == yc.max():
            continue
        real_metrics['window_auroc_one_vs_rest'][c] = round(
            float(roc_auc_score(yc, lab[f'p_{c}'].to_numpy())), 4)

    # AUROC по папкам dataReal: папка это тип эксперимента, независимая от xlsx истина
    if args.categories and Path(args.categories).exists():
        cats = pd.read_csv(args.categories).set_index('log')['cat']
        cat = W_pred['flight_id'].map(cats)
        normal = cat.astype(str).str.startswith('1')
        real_metrics['folder_auroc'] = {}
        for c in sorted(cat.dropna().unique()):
            if str(c).startswith('1'):
                continue
            s = cat == c
            if not normal.any() or not s.any():
                continue
            y = np.r_[np.zeros(int(normal.sum())), np.ones(int(s.sum()))]
            p = np.r_[(1.0 - W_pred.loc[normal, 'p_nominal']).to_numpy(),
                      (1.0 - W_pred.loc[s, 'p_nominal']).to_numpy()]
            real_metrics['folder_auroc'][str(c)] = {
                'windows': int(s.sum()),
                'auroc_attack': round(float(roc_auc_score(y, p)), 3),
                'frac_windows_attack': round(float((p[len(y) - int(s.sum()):] > 0.5).mean()), 3),
            }
        real_metrics['normal_windows'] = int(normal.sum())
    for f in FAMILIES:
        s = seg[seg['family'] == f]
        if not len(s):
            continue
        real_metrics['segments_by_family'][f] = {
            'segments': int(len(s)),
            'recall': round(float((s['pred'] == f).mean()), 3),
            'pred_frac': {c: round(float((s['pred'] == c).mean()), 3) for c in M.CLASSES},
        }

    summary = {
        'mode': 'crossfit_no_conformal_no_gate',
        'note': ('Кросс-валидация по полётам внутри эталона, температура на out-of-fold '
                 'вероятностях, вероятности на своих логах усреднены по зёрнам. '
                 'Конформные множества и гейт распределения не строятся: для них нужны '
                 '20 калибровочных полётов на семейство.'),
        'seeds': seeds,
        'reference_flights': int(len(F)),
        'reference_windows': int(len(W)),
        'reference_per_family': {k: int(v) for k, v in per_class.items()},
        'reference_selfcheck': ref_metrics,
        'real': real_metrics,
    }
    (out / 'e6_crossfit_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')

    print(f'\nсвои логи: {len(W_pred)} окон, {real_metrics["flights"]} полётов')
    print(f'точность по окнам {real_metrics["window_accuracy"]:.4f}, '
          f'по отрезкам {real_metrics["segment_accuracy"]}')
    print(f'AUROC атаки по окнам {real_metrics.get("window_auroc_attack")}')
    print(f'вердикты по полётам: {real_metrics["verdict_frac"]}')
    print(f'гейт распределения: {real_metrics["gate_mahal_frac"]:.3f} полётов выше '
          f'95-го процентиля эталона, медианный процентиль '
          f'{real_metrics["gate_mahal_median_percentile"]:.3f}')
    if real_metrics.get('folder_auroc'):
        print(f'AUROC по папкам (окна нормы {real_metrics["normal_windows"]}):')
        for c, b in real_metrics['folder_auroc'].items():
            print(f'  {c:24s} окон {b["windows"]:5d}  AUROC {b["auroc_attack"]:.3f}  '
                  f'доля атаки {b["frac_windows_attack"]:.3f}')
    print(f'\nотчёт: {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

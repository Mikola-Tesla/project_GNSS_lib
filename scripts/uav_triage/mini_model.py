"""Mini trend-level reproduction of uav-gnss-triage headline claims on ~30 flights.

Reuses the author's own machinery (sih_model.engineer/make_xgb/fit/predict_proba/stacked_pipeline/
stacked_scores/episode_starts_*/window_metrics) so the mini protocol is a faithful, scaled-down
version of the committed E0/E2/E5 experiments, run on data generated with the patched PX4.
"""
import sys
import json
import pathlib
import numpy as np
import pandas as pd
sys.path.insert(0, '/home/user/uav-gnss-triage/src')
import sih_model as M

W_raw = pd.read_csv('/home/user/data/features_mini/windows.csv')
W = M.engineer(W_raw)
feats = [c for c in W.columns if c not in M.META and not c.startswith('rx_') and pd.api.types.is_numeric_dtype(W[c])]
Ws = W[W.source == 'sih'].reset_index(drop=True)
F = Ws.groupby('flight_id').agg(family=('family', 'first'), subtype=('subtype', 'first')).reset_index()
print('flights:', len(F), dict(F.family.value_counts()))
print('windows:', len(Ws), dict(Ws.window_label.value_counts()))
print('feats:', len(feats))

results = {}

# ---------------- E0-mini: paired leakage gap (flight-grouped vs random-window split)
e0 = []
for rep in range(3):
    rng = np.random.RandomState(500 + rep)
    tr, te = [], []
    for c in M.CLASSES:
        ids = F[F.family == c]['flight_id'].tolist(); rng.shuffle(ids)
        n_tr = max(1, int(round(len(ids) * 0.7)))
        tr += ids[:n_tr]; te += ids[n_tr:]
    W_tr, W_te = M.sub(Ws, tr), M.sub(Ws, te)
    if not len(W_te):
        continue
    m = M.fit(M.make_xgb(rep), W_tr[feats], W_tr['window_label'])
    g = M.window_metrics(M.predict_proba(m, W_te[feats]), W_te['window_label'], 'flight_grouped')
    idx = rng.permutation(len(Ws)); k = len(W_tr)
    m2 = M.fit(M.make_xgb(rep), Ws.loc[idx[:k], feats], Ws.loc[idx[:k], 'window_label'])
    r = M.window_metrics(M.predict_proba(m2, Ws.loc[idx[k:], feats]), Ws.loc[idx[k:], 'window_label'], 'random_window')
    e0.append({'rep': rep, 'grouped': g['acc'], 'random': r['acc'], 'gap': r['acc'] - g['acc']})
E0 = pd.DataFrame(e0)
print('\n[E0-mini] grouped=%.3f  random=%.3f  gap=%.3f (n=%d reps)' % (E0.grouped.mean(), E0.random.mean(), E0.gap.mean(), len(E0)))
results['e0'] = E0

# ---------------- E2-mini: leave-one-spoof-subtype-out (unseen fine-acc vs confidence)
e2 = []
for st in ['drift_coherent', 'drift_incoherent', 'jump']:
    held = set(F[F.subtype == st]['flight_id'])
    train_ids = set(F['flight_id']) - held
    W_tr, W_held = M.sub(Ws, train_ids), M.sub(Ws, held)
    try:
        wmodel, fmodel, agg_cols, T = M.stacked_pipeline(W_tr, feats, 0)
        S = M.stacked_scores(W_held, M.predict_proba(wmodel, W_held[feats]), fmodel, agg_cols)
        acc = float((S.pred == st).mean()); conf = float(S.conf.mean())
        e2.append({'held_out_subtype': st, 'n': len(S), 'fine_acc': acc, 'mean_conf': conf,
                   'pred_dist': json.dumps(S.pred.value_counts().to_dict())})
        print('[E2-mini] %-16s n=%2d fine_acc=%.3f mean_conf=%.3f pred_dist=%s' % (st, len(S), acc, conf, dict(S.pred.value_counts())))
    except Exception as e:
        print('[E2-mini] %s failed: %s: %s' % (st, type(e).__name__, e))
E2 = pd.DataFrame(e2)
results['e2'] = E2

# ---------------- E5-mini: onset localisation (declared rule vs CUSUM)
rng = np.random.RandomState(900)
tr, te = [], []
for c in M.CLASSES:
    ids = F[F.family == c]['flight_id'].tolist(); rng.shuffle(ids)
    n_tr = max(1, int(round(len(ids) * 0.6)))
    tr += ids[:n_tr]; te += ids[n_tr:]
W_tr, W_te = M.sub(Ws, tr), M.sub(Ws, te)
try:
    wmodel, fmodel, agg_cols, T = M.stacked_pipeline(W_tr, feats, 900)
    P = M.apply_temperature(M.predict_proba(wmodel, W_te[feats]), T)
    rows = []
    for fid, idx in W_te.groupby('flight_id', sort=False).indices.items():
        d = W_te.iloc[idx].sort_values('t_start')
        order = np.argsort(W_te.iloc[idx]['t_start'].to_numpy())
        p_non = 1.0 - P[idx][order, 0]
        t = d['t_start'].to_numpy()
        fam = d['family'].iloc[0]; st = d['subtype'].iloc[0]
        onset = float(d['onset_s'].iloc[0]) if fam != 'nominal' and pd.notna(d['onset_s'].iloc[0]) else np.nan
        for method, starts in (('rule', M.episode_starts_rule(p_non, t)), ('cusum', M.episode_starts_cusum(p_non, t))):
            if fam == 'nominal':
                rows.append({'flight_id': fid, 'method': method, 'family': fam, 'subtype': st, 'false_alert': bool(starts)})
            else:
                after = [x for x in starts if x >= onset - 5.0]
                est = after[0] if after else np.nan
                rows.append({'flight_id': fid, 'method': method, 'family': fam, 'subtype': st, 'onset_s': onset,
                             'est_onset_s': est, 'onset_error_s': (est - onset) if after else np.nan,
                             'detected_within_60s': bool(after) and (est - onset) <= 60.0})
    E5 = pd.DataFrame(rows)
    att = E5[E5.family != 'nominal']
    summ = att.groupby(['method', 'subtype']).apply(lambda g: pd.Series({
        'n': len(g), 'detected_within_60s': float(g['detected_within_60s'].fillna(False).mean()),
        'median_abs_error_s': float(g['onset_error_s'].abs().median()) if g['onset_error_s'].notna().any() else np.nan})).reset_index()
    print('\n[E5-mini] onset localisation (train=%d flights, test=%d):' % (len(tr), len(te)))
    print(summ.round(2).to_string(index=False))
    results['e5'] = E5
except Exception as e:
    print('[E5-mini] failed: %s: %s' % (type(e).__name__, e))

outdir = pathlib.Path('/home/user/data/mini_results'); outdir.mkdir(exist_ok=True)
for k, df in results.items():
    df.to_csv(outdir / ('mini_%s.csv' % k), index=False)
print('saved to', outdir)
print('MINI_MODEL_DONE')

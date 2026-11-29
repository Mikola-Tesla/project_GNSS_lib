"""Прогон RNN-Time-series-Anomaly-Detection на логах из `dataReal`.

Проект изначально работает с одномерными (или многоканальными) рядами из pkl и
обучает LSTM предсказывать следующий шаг. Аномалия это отклонение прогноза от
факта, измеренное расстоянием Махаланобиса по окну предсказания. Разметка атак
модели не нужна: обучение идёт только на нормальных полётах.

Здесь используется ровно этот метод: класс модели и функции оценки берутся из
клона проекта как есть (`model/model.py`, `anomalyDetector.py`), а меняется
только загрузка данных, потому что в `dataReal` нет pkl. Поэтому скрипт это
адаптер данных, а не переписанный детектор.

Обучение: 26 полётов из папки `1 нормальный полет`, проверка на 6 отложенных
нормальных и на всех атаках. Каналы: невязка ГНСС, число спутников, HDOP,
признак фикса.

Запуск:
    python scripts/rnn_mydata.py --epochs 40
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / 'RNN-Time-series-Anomaly-Detection'
sys.path.insert(0, str(REPO))

from model.model import RNNPredictor  # noqa: E402
from anomalyDetector import (  # noqa: E402
    anomalyScore,
    fit_norm_distribution_param,
)

CHANNELS = {
    'residual': 'невязка шага ГНСС и EKF, м',
    'sats': 'число спутников',
    'hdop': 'HDOP',
    'fix': 'признак фикса (0/1)',
}
NORMAL_CAT = '1 нормальный полет'
RESAMPLE = 10          # сетка 50 Гц -> 5 Гц
WINDOW = 10            # prediction_window_size, как в проекте по умолчанию


def load_flights() -> list[dict]:
    """Читает широкие CSV и невязку, режет на полёты, прореживает до 5 Гц."""
    cats = pd.read_csv(ROOT / 'my_data/ulg/file_categories.csv')
    res = pd.read_csv(ROOT / 'ho_lln/mydata_run/data/interim/dataset2_residual.csv',
                      usecols=['residual_norm_m'])
    offset = 0
    flights = []
    for log, n, cat in zip(cats['log'], cats['rows'], cats['cat']):
        p = ROOT / 'my_data/ulg/all' / f'{log}.csv'
        head = pd.read_csv(p, nrows=0).columns
        use = [c for c in ('rx_sats', 'GPS HDOP', 'rx_fix', 'family') if c in head]
        d = pd.read_csv(p, usecols=use)
        if 'family' not in d.columns:
            # лог без xlsx: метки нет, в обучение и в метрики он не идёт
            d['family'] = 'unlabelled'
        if len(d) != n:
            raise SystemExit(f'{log}: строк {len(d)}, ожидалось {n}')
        r = res['residual_norm_m'].to_numpy()[offset:offset + n]
        offset += n
        frame = pd.DataFrame({
            'residual': r,
            'sats': pd.to_numeric(d['rx_sats'], errors='coerce'),
            'hdop': pd.to_numeric(d['GPS HDOP'], errors='coerce'),
            'fix': (pd.to_numeric(d['rx_fix'], errors='coerce') > 0).astype(float),
        })
        frame = frame.ffill().bfill().fillna(0.0)
        # прореживание: один отсчёт из десяти, границы полёта сохраняются
        frame = frame.iloc[::RESAMPLE].reset_index(drop=True)
        fam = d['family'].astype(str).to_numpy()[::RESAMPLE]
        if np.all(fam == 'unlabelled'):
            # лог без xlsx: ни в обучение, ни в метрики не годится
            continue
        flights.append({
            'log': log,
            'cat': cat,
            'family': fam,
            'x': frame[list(CHANNELS)].to_numpy(dtype=np.float32),
        })
    if offset != len(res):
        raise SystemExit(f'невязка кончилась на {offset} из {len(res)}')
    return flights


def split_flights(flights: list[dict], n_holdout: int, seed: int) -> tuple[list, list]:
    """Делит нормальные полёты на обучающие и отложенные."""
    nominal = [f for f in flights if f['cat'] == NORMAL_CAT]
    rng = random.Random(seed)
    rng.shuffle(nominal)
    return nominal[n_holdout:], nominal[:n_holdout]


def make_model(nfeat: int, args) -> RNNPredictor:
    return RNNPredictor(rnn_type='LSTM', enc_inp_size=nfeat, rnn_inp_size=args.emsize,
                        rnn_hid_size=args.nhid, dec_out_size=nfeat, nlayers=args.nlayers,
                        dropout=args.dropout, tie_weights=False, res_connection=False)


def train_model(model, sequences: list[np.ndarray], mean: np.ndarray, std: np.ndarray,
                args) -> list[float]:
    """Обучение предсказанию следующего шага, как в 1_train_predictor.py."""
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    crit = nn.MSELoss()
    data = [torch.from_numpy((s - mean) / std) for s in sequences]
    hist = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, steps = 0.0, 0
        order = list(range(len(data)))
        random.shuffle(order)
        for idx in order:
            seq = data[idx]
            hidden = model.init_hidden(1)
            for i in range(0, len(seq) - args.bptt - 1, args.bptt):
                chunk = seq[i:i + args.bptt].unsqueeze(1)
                target = seq[i + 1:i + 1 + args.bptt].unsqueeze(1)
                hidden = model.repackage_hidden(hidden)
                out, hidden = model(chunk, hidden)
                loss = crit(out, target)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
                opt.step()
                total += loss.item()
                steps += 1
        hist.append(total / max(steps, 1))
        print(f'  эпоха {epoch:3d}/{args.epochs}  MSE {hist[-1]:.5f}', flush=True)
    return hist


def recursion(model, t: torch.Tensor, window: int) -> torch.Tensor:
    """Рекурсивный прогноз на `window` шагов вперёд для каждого момента.

    Повторяет цикл из `anomalyDetector.anomalyScore`, но считает все каналы
    сразу: рекурсия не зависит от канала, потому что на вход подаётся весь
    вектор признаков. Проект же прогоняет её заново на каждый канал, и это
    единственная разница. Результат: [T, window, nfeat], где
    `pred[t, k]` это прогноз на `k` шагов вперёд от момента `t`.
    """
    n = len(t)
    pred = torch.zeros(n, window, t.size(-1))
    hidden = model.init_hidden(1)
    with torch.no_grad():
        for i in range(n):
            out, hidden = model(t[i].unsqueeze(0).unsqueeze(0), hidden)
            pred[i, 0] = out[0, 0]
            hidden = model.repackage_hidden(hidden)
            # Роллаут идёт в отдельной переменной: состояние на шаге i не должно
            # перезаписываться прогнозами вперёд.
            step_out, step_hidden = out, hidden
            for k in range(1, window):
                step_out, step_hidden = model(step_out, step_hidden)
                pred[i, k] = step_out[0, 0]
    return pred


def errors_all(pred: torch.Tensor, t: torch.Tensor, window: int) -> torch.Tensor:
    """Ошибки прогноза в той же раскладке, что `errors` в `anomalyScore`.

    `rearranged[t, step] = pred[t - window + step, window - 1 - step]`, затем
    вычитается фактическое значение в момент `t`. Первые `window` моментов
    не определены и заполняются нулями, как в проекте.
    """
    n = len(t)
    err = torch.zeros(n, window, t.size(-1))
    for i in range(window, n):
        idx = torch.arange(i - window, i)
        hor = torch.arange(window - 1, -1, -1)
        err[i] = pred[idx, hor] - t[i]
    return err


def norm_params(err: torch.Tensor, window: int, nfeat: int):
    """Среднее и ковариация ошибок по окну, отдельно на каждый канал.

    Тот же расчёт, что `fit_norm_distribution_param`, но по всем каналам сразу.
    """
    e = err[window:]                                  # [N, window, nfeat]
    means, covs = [], []
    for c in range(nfeat):
        ec = e[:, :, c]                               # [N, window]
        m = ec.mean(dim=0)
        cov = ec.t() @ ec / ec.size(0) - m.unsqueeze(1) @ m.unsqueeze(0)
        means.append(m)
        covs.append(cov)
    return means, covs


def score_one(model, t: torch.Tensor, means, covs, window: int) -> np.ndarray:
    """Оценки аномальности [T, nfeat] для одного полёта.

    Расстояние Махаланобиса по вектору ошибок окна, как в `anomalyScore`.
    Первые `window` отсчётов это прогрев, они помечаются NaN.
    """
    pred = recursion(model, t, window)
    err = errors_all(pred, t, window)
    out = np.full((len(t), len(means)), np.nan, dtype=np.float64)
    # Ковариация ошибок окна почти вырождена, поэтому расстояние считается в
    # float64: в float32 обращение матрицы теряет значащие цифры.
    err64 = err.double()
    with torch.no_grad():
        for c in range(len(means)):
            e = err64[:, :, c] - means[c].double().unsqueeze(0)
            inv = torch.inverse(covs[c].double())
            sc = torch.einsum('tw,wu,tu->t', e, inv, e)
            out[window:, c] = sc[window:].numpy()
    return out


def verify_against_project(model, t: torch.Tensor, nfeat: int) -> dict:
    """Сверяет быстрый расчёт с авторскими функциями на коротком ряду.

    Нужна, чтобы в отчёте было чем подтвердить, что ускорение не изменило
    математику: сравниваются средние, ковариации и сами оценки.
    """
    ns = SimpleNamespace(prediction_window_size=WINDOW, device='cpu')
    sub = t[:400]
    pred = recursion(model, sub, WINDOW)
    err = errors_all(pred, sub, WINDOW)
    means, covs = norm_params(err, WINDOW, nfeat)
    fast = score_one(model, sub, means, covs, WINDOW)
    sub_b = sub.unsqueeze(1)          # авторские функции ждут [T, batch, nfeat]

    out = {'mean_max_absdiff': 0.0, 'cov_max_absdiff': 0.0,
           'score_max_absdiff': 0.0, 'score_max_rel_diff': 0.0,
           'score_scale': 0.0, 'n_compared': 0}
    with torch.no_grad():
        for c in range(nfeat):
            m_ref, cov_ref = fit_norm_distribution_param(ns, model, sub_b, channel_idx=c)
            out['mean_max_absdiff'] = max(out['mean_max_absdiff'],
                                          float((m_ref - means[c]).abs().max()))
            out['cov_max_absdiff'] = max(out['cov_max_absdiff'],
                                         float((cov_ref - covs[c]).abs().max()))
            sc_ref, _, _, _, _ = anomalyScore(ns, model, sub_b, m_ref, cov_ref, channel_idx=c)
            ref = sc_ref.numpy()[WINDOW:].astype(np.float64)
            got = fast[WINDOW:, c].astype(np.float64)
            out['score_max_absdiff'] = max(out['score_max_absdiff'],
                                           float(np.abs(ref - got).max()))
            out['score_scale'] = max(out['score_scale'], float(np.abs(ref).max()))
            denom = np.maximum(np.abs(ref), 1e-9)
            out['score_max_rel_diff'] = max(out['score_max_rel_diff'],
                                            float((np.abs(ref - got) / denom).max()))
            out['cond_max'] = max(out.get('cond_max', 0.0),
                                  float(torch.linalg.cond(covs[c].double())))
            out['n_compared'] += len(ref)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--bptt', type=int, default=50)
    ap.add_argument('--emsize', type=int, default=32)
    ap.add_argument('--nhid', type=int, default=32)
    ap.add_argument('--nlayers', type=int, default=2)
    ap.add_argument('--dropout', type=float, default=0.2)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--clip', type=float, default=10.0)
    ap.add_argument('--holdout', type=int, default=6)
    ap.add_argument('--seed', type=int, default=1111)
    ap.add_argument('--verify', action='store_true',
                    help='сверить быстрый расчёт с авторскими функциями и выйти')
    ap.add_argument('--out', default='my_data/reports/rnn_mydata')
    args = ap.parse_args()

    # Сидируем и torch, и стандартный random: порядок полётов в эпохе
    # тасуется через `random.shuffle`, без этого прогон с тем же seed
    # давал другой результат.
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)

    flights = load_flights()
    train, holdout = split_flights(flights, args.holdout, args.seed)
    nfeat = len(CHANNELS)
    print(f'полётов всего {len(flights)}, обучение на {len(train)} нормальных, '
          f'отложено {len(holdout)}')

    stacked = np.concatenate([f['x'] for f in train])
    mean = stacked.mean(axis=0)
    std = stacked.std(axis=0)
    std[std < 1e-6] = 1.0
    print(f'обучающих строк {len(stacked)} на 5 Гц')

    model = make_model(nfeat, args)
    if args.verify:
        model.eval()
        t = torch.from_numpy(((stacked[:400] - mean) / std).astype(np.float32))
        chk = verify_against_project(model, t, nfeat)
        print('сверка с author-функциями:', json.dumps(chk, ensure_ascii=False))
        return 0
    hist = train_model(model, [f['x'] for f in train], mean, std, args)

    model.eval()
    train_t = torch.from_numpy(((stacked - mean) / std).astype(np.float32))
    train_err = errors_all(recursion(model, train_t, WINDOW), train_t, WINDOW)
    means, covs = norm_params(train_err, WINDOW, nfeat)
    conds = [float(torch.linalg.cond(c.double())) for c in covs]
    print('число обусловленности ковариации по каналам: '
          + ', '.join(f'{n}={c:.2g}' for n, c in zip(CHANNELS, conds)))

    # Оценка: каждый полёт отдельно, чтобы скрытое состояние не переносилось
    # через границу записи.
    keep = {}
    rows = []
    for f in flights:
        t = torch.from_numpy(((f['x'] - mean) / std).astype(np.float32))
        keep[f['log']] = score_one(model, t, means, covs, WINDOW)
        rows.append({'log': f['log'], 'cat': f['cat'], 'rows': int(len(f['family']))})

    # Порог по обучающей выборке: 99-й процентиль отдельно по каналу.
    # Оценки обучающих полётов уже есть в `keep`, второй прогон не нужен.
    q99 = np.nanpercentile(np.concatenate([keep[f['log']] for f in train], axis=0), 99, axis=0)
    q99[q99 <= 0] = 1.0
    print('q99 по каналам: ' + ', '.join(f'{n}={v:.3g}' for n, v in zip(CHANNELS, q99)))

    meta = pd.DataFrame(rows)
    hold = {f['log'] for f in holdout}
    # Сначала все нормальные помечаются как обучающие, потом отложенные
    # перебиваются: иначе присваивание по папке затирает отложенные.
    meta['split'] = 'attack'
    meta.loc[meta['cat'] == NORMAL_CAT, 'split'] = 'norm_train'
    meta.loc[meta['log'].isin(hold), 'split'] = 'norm_holdout'

    names = list(CHANNELS)
    fam_by_log = {f['log']: f['family'] for f in flights}
    summary = []

    def collect(logs, channel, truth):
        """Склеивает оценки и метки по списку полётов.

        truth='xlsx' берёт построчную метку из xlsx, truth='folder' считает
        атакой весь полёт, кроме папки с нормальными.
        """
        s, y = [], []
        for log in logs:
            sc = keep[log][:, channel]
            ok = ~np.isnan(sc)
            if truth == 'folder':
                s.append(sc[ok])
                y.append(np.full(ok.sum(), 0 if log in norm_logs else 1, dtype=int))
            else:
                fam = fam_by_log[log]
                ok = ok & (fam != 'unlabelled')
                s.append(sc[ok])
                y.append((fam[ok] != 'nominal').astype(int))
        return np.concatenate(s), np.concatenate(y)

    norm_logs = {f['log'] for f in flights if f['cat'] == NORMAL_CAT}
    attack_logs = [r['log'] for r in rows if r['cat'] != NORMAL_CAT]

    # 1) Атаки против отложенных норм: честная проверка на невиданных полётах.
    for truth in ('xlsx', 'folder'):
        for i, ch in enumerate(names):
            s_a, y_a = collect(attack_logs, i, truth)
            s_n, y_n = collect(sorted(hold), i, 'folder')
            s = np.concatenate([s_a, s_n])
            y = np.concatenate([y_a, np.zeros(len(y_n), dtype=int)])
            if y.min() == y.max():
                continue
            summary.append({
                'test': f'атаки против отложенных норм ({truth})',
                'channel': ch, 'n': int(len(y)), 'pos_frac': round(float(y.mean()), 4),
                'auroc': round(float(roc_auc_score(y, s)), 4),
                'auprc': round(float(average_precision_score(y, s)), 4),
                'alarm_frac': round(float((s > q99[i]).mean()), 4),
                'alarm_frac_normal': round(float((s_n > q99[i]).mean()), 4),
            })
    # 2) Внутри каждой папки: атака против нормы, чтобы видеть, различает ли
    #    модель именно тип воздействия, а не саму запись.
    for cat in sorted(set(r['cat'] for r in rows) - {NORMAL_CAT}):
        logs = [r['log'] for r in rows if r['cat'] == cat]
        for i, ch in enumerate(names):
            s_a, y_a = collect(logs, i, 'xlsx')
            s_n, _ = collect(sorted(norm_logs), i, 'folder')
            s = np.concatenate([s_a, s_n])
            y = np.concatenate([y_a, np.zeros(len(s_n), dtype=int)])
            if y.min() == y.max():
                continue
            summary.append({
                'test': f'{cat} против нормы (xlsx)',
                'channel': ch, 'n': int(len(y)), 'pos_frac': round(float(y.mean()), 4),
                'auroc': round(float(roc_auc_score(y, s)), 4),
                'auprc': round(float(average_precision_score(y, s)), 4),
                'alarm_frac': round(float((s > q99[i]).mean()), 4),
                'alarm_frac_normal': round(float((s_n > q99[i]).mean()), 4),
            })
        # 2b) Строго внутри папки: атакующие строки против строк `nominal` той же
        #     папки. Так метрика не зависит от того, что нормы сняты в другом месте.
        for i, ch in enumerate(names):
            s_all, y_all = collect(logs, i, 'xlsx')
            s_a, s_n = s_all[y_all == 1], s_all[y_all == 0]
            if not len(s_a) or not len(s_n):
                continue
            s = np.concatenate([s_a, s_n])
            y = np.concatenate([np.ones(len(s_a), dtype=int), np.zeros(len(s_n), dtype=int)])
            summary.append({
                'test': f'{cat}: внутри папки (xlsx)',
                'channel': ch, 'n': int(len(y)), 'pos_frac': round(float(y.mean()), 4),
                'auroc': round(float(roc_auc_score(y, s)), 4),
                'auprc': round(float(average_precision_score(y, s)), 4),
                'alarm_frac': round(float((s_a > q99[i]).mean()), 4),
                'alarm_frac_normal': round(float((s_n > q99[i]).mean()), 4),
            })
    summ = pd.DataFrame(summary)

    dest = ROOT / args.out
    dest.mkdir(parents=True, exist_ok=True)
    summ.to_csv(dest / 'rnn_channels.csv', index=False)
    meta.to_csv(dest / 'rnn_flights.csv', index=False)
    pd.DataFrame({'epoch': np.arange(1, len(hist) + 1), 'mse': hist}).to_csv(
        dest / 'rnn_train_curve.csv', index=False)
    (dest / 'rnn_config.json').write_text(json.dumps({
        'channels': names, 'resample': RESAMPLE, 'window': WINDOW,
        'train_flights': len(train), 'holdout_flights': len(holdout),
        'train_rows': int(len(stacked)), 'epochs': args.epochs, 'bptt': args.bptt,
        'emsize': args.emsize, 'nhid': args.nhid, 'nlayers': args.nlayers,
        'lr': args.lr, 'dropout': args.dropout, 'seed': args.seed,
        'q99_train': q99.tolist(), 'cov_cond': conds,
    }, ensure_ascii=False, indent=2), encoding='utf-8')

    print('\nRNN: AUROC каналов по разным постановкам:')
    print(summ.to_string(index=False))

    # Доля тревог по папкам: порог q99 из обучения, канал невязки.
    by_cat = []
    for cat in sorted(meta['cat'].unique()):
        logs = [r['log'] for r in rows if r['cat'] == cat]
        entry = {'cat': cat, 'flights': len(logs)}
        for i, ch in enumerate(names):
            s, _ = collect(logs, i, 'folder')
            entry[f'alarm_{ch}'] = round(float((s > q99[i]).mean()), 4)
        by_cat.append(entry)
    by_cat = pd.DataFrame(by_cat)
    by_cat.to_csv(dest / 'rnn_by_folder.csv', index=False)
    print('\nдоля отсчётов выше порога q99 по папкам:')
    print(by_cat.to_string(index=False))
    print(f'\nотчёт: {dest}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

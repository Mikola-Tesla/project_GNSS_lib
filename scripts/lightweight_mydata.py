#!/usr/bin/env python3
"""
lightweight_mydata.py -- прогон lightweight-privacy-preserving-ai-uav-attack-detection
на реальных логах БПЛА из `dataReal`.

Проект BABABUSOLA/lightweight-privacy-preserving-ai-uav-attack-detection построен как
стенд реального времени: MAVSDK принимает телеметрию из PX4 SITL, рекуррентный
автоэнкодер реконструирует окно из 50 отсчётов, тревога это ошибка реконструкции
выше порога. Сам детектор от стенда не зависит: это обычный автоэнкодер над
вектором из 10 признаков, поэтому его можно прогнать на записях `.ulg` без PX4.

Признаки взяты из авторского ноутбука (`eda_1.ipynb`, ячейка 10), порядок сохранён:
  lat_deg, lon_deg, rel_alt_m, accel_x/y/z, gyro_x/y/z, battery_remaining_pct
Окно 50 отсчётов на 10 Гц, то есть 5 секунд. Модель: GRU, 10 -> 32 -> 16 -> 32 -> 10,
обучение только на нормальных полётах, MSE, Adam lr=1e-3, 30 эпох, батч 64.
Порог у автора это 95-й процентиль ошибки на отложенных нормальных окнах.

Два режима:

  --transfer  авторский чекпойнт и авторский скалер как есть, без переобучения.
              Показывает, переносится ли готовый детектор на другой борт и другую
              местность. Ожидаемо нет: скалер обучен на широте 25.3, у нас 47.2,
              поэтому нормированные координаты выходят за пределы обучения.

  --train     переобучение на своих нормах: 26 полётов обучение, 6 отложены для
              порога, все атаки только на проверке. Это честная постановка
              «учим норму, ловим отклонение», та же, что у RNN multi-step.

Данные: широкий CSV из `my_data/ulg/all` (сетка 50 Гц, метки по строкам) плюс заряд
батареи из `.ulg`, потому что в широком CSV его нет.

Примеры:
  python scripts/lightweight_mydata.py --transfer
  python scripts/lightweight_mydata.py --train --epochs 30
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# Авторский вектор признаков. Две координаты в нём абсолютные (широта и долгота),
# и это главная проблема переноса: скалер обучен на разбросе в сотни метров, поэтому
# другая местность даёт z-score в миллионы. Поэтому добавлен вариант `relative`,
# где те же две координаты заменены на смещение от точки старта в метрах.
FEATURE_SETS = {
    'author': ['lat_deg', 'lon_deg', 'rel_alt_m',
               'accel_x_mps2', 'accel_y_mps2', 'accel_z_mps2',
               'gyro_x_rps', 'gyro_y_rps', 'gyro_z_rps',
               'battery_remaining_pct'],
    'relative': ['pos_n', 'pos_e', 'rel_alt_m',
                 'accel_x_mps2', 'accel_y_mps2', 'accel_z_mps2',
                 'gyro_x_rps', 'gyro_y_rps', 'gyro_z_rps',
                 'battery_remaining_pct'],
}
FEATURES = FEATURE_SETS['author']
SEQ_LEN = 50
GRID_HZ = 10
WIDE_HZ = 50
DECIMATE = WIDE_HZ // GRID_HZ          # 50 Гц -> 10 Гц
AUTHOR_THRESHOLD = 3.403265            # из ноутбука, ячейка 48


# ------------------------------------------------------------------ модель
class GRUAutoencoder(nn.Module):
    """Копия класса из `anomaly_detector_px4.py` (декодер выдаёт n_features напрямую)."""

    def __init__(self, n_features: int = 10, hidden_size: int = 32,
                 latent_size: int = 16, num_layers: int = 1):
        super().__init__()
        self.n_features = n_features
        self.hidden_size = hidden_size
        self.latent_size = latent_size
        self.num_layers = num_layers
        self.encoder_gru = nn.GRU(n_features, hidden_size, num_layers, batch_first=True)
        self.encoder_fc = nn.Linear(hidden_size, latent_size)
        self.decoder_fc = nn.Linear(latent_size, hidden_size)
        self.decoder_gru = nn.GRU(hidden_size, n_features, num_layers, batch_first=True)

    def forward(self, x):
        batch_size, seq_len, _ = x.size()
        _, h_n = self.encoder_gru(x)
        z = self.encoder_fc(h_n[-1])
        dec_in = self.decoder_fc(z).unsqueeze(1).repeat(1, seq_len, 1)
        dec_out, _ = self.decoder_gru(dec_in)
        return dec_out


class SeqDataset(Dataset):
    def __init__(self, X: np.ndarray):
        self.X = torch.from_numpy(X).float()

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, i):
        return self.X[i]


# ------------------------------------------------------------------ данные
def battery_from_ulg(path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Заряд батареи: время в секундах от начала лога и процент."""
    from pyulog import ULog  # noqa: PLC0415

    u = ULog(str(path))
    d = [x for x in u.data_list if x.name == 'battery_status']
    if not d:
        return None
    dd = d[0].data
    t = (dd['timestamp'] - u.start_timestamp) / 1e6
    pct = np.asarray(dd['remaining'], dtype=float) * 100.0
    pct = np.clip(pct, 0.0, 100.0)
    return t, pct


def load_flight(wide_csv: Path, ulg_path: Path | None) -> pd.DataFrame | None:
    """Один полёт на сетке 10 Гц с авторским вектором признаков и меткой строки."""
    need = ['time_s', 'GPS Latitude', 'GPS Longitude', 'Relative Altitude (m)',
            'ax', 'ay', 'az', 'gx', 'gy', 'gz', 'localN', 'localE']
    head = pd.read_csv(wide_csv, nrows=0).columns
    if any(c not in head for c in need):
        return None
    use = need + (['family'] if 'family' in head else [])
    d = pd.read_csv(wide_csv, usecols=use)
    d = d.iloc[::DECIMATE].reset_index(drop=True)

    out = pd.DataFrame({
        't': d['time_s'].to_numpy(dtype=float),
        'lat_deg': d['GPS Latitude'].to_numpy(dtype=float),
        'lon_deg': d['GPS Longitude'].to_numpy(dtype=float),
        'pos_n': d['localN'].to_numpy(dtype=float),
        'pos_e': d['localE'].to_numpy(dtype=float),
        'rel_alt_m': d['Relative Altitude (m)'].to_numpy(dtype=float),
        'accel_x_mps2': d['ax'].to_numpy(dtype=float),
        'accel_y_mps2': d['ay'].to_numpy(dtype=float),
        'accel_z_mps2': d['az'].to_numpy(dtype=float),
        'gyro_x_rps': d['gx'].to_numpy(dtype=float),
        'gyro_y_rps': d['gy'].to_numpy(dtype=float),
        'gyro_z_rps': d['gz'].to_numpy(dtype=float),
    })
    out['battery_remaining_pct'] = np.nan
    if ulg_path is not None and ulg_path.exists():
        bat = battery_from_ulg(ulg_path)
        if bat is not None:
            bt, bp = bat
            order = np.argsort(bt)
            out['battery_remaining_pct'] = np.interp(out['t'], bt[order], bp[order],
                                                     left=bp[order][0], right=bp[order][-1])
    if 'family' in d:
        out['family'] = d['family'].fillna('unlabelled').to_numpy()
    else:
        out['family'] = 'unlabelled'
    out = out.dropna(subset=FEATURES[:9]).reset_index(drop=True)
    return out


def find_ulg(log: str) -> Path | None:
    hits = glob.glob(str(ROOT / 'dataReal' / '**' / f'{log}.ulg'), recursive=True)
    return Path(hits[0]) if hits else None


def build_dataset(args) -> tuple[dict, pd.DataFrame]:
    cats = pd.read_csv(args.categories)
    flights = {}
    meta = []
    for _, r in cats.iterrows():
        log, cat = r['log'], r['cat']
        w = Path(args.wide) / f'{log}.csv'
        if not w.exists():
            continue
        d = load_flight(w, find_ulg(log))
        if d is None or len(d) < SEQ_LEN + 1:
            continue
        flights[log] = d
        meta.append({'log': log, 'cat': cat, 'rows': len(d),
                     'dur_s': float(d['t'].iloc[-1] - d['t'].iloc[0])})
    return flights, pd.DataFrame(meta)


def sequences(X: np.ndarray, stride: int) -> np.ndarray:
    if len(X) < SEQ_LEN:
        return np.zeros((0, SEQ_LEN, X.shape[1]), dtype=np.float32)
    starts = range(0, len(X) - SEQ_LEN + 1, stride)
    return np.stack([X[s:s + SEQ_LEN] for s in starts]).astype(np.float32)


def window_scores(model, Xs: np.ndarray, batch: int = 256) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(Xs), batch):
            b = torch.from_numpy(Xs[i:i + batch]).float()
            recon = model(b)
            out.append(((recon - b) ** 2).mean(dim=(1, 2)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


# ------------------------------------------------------------------ режимы
def split_normals(meta: pd.DataFrame, seed: int, holdout: int) -> tuple[list, list]:
    norm = meta[meta['cat'].astype(str).str.startswith('1')]['log'].tolist()
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(norm))
    ho = [norm[i] for i in idx[:holdout]]
    tr = [norm[i] for i in idx[holdout:]]
    return tr, ho


def run_transfer(flights, meta, args) -> dict:
    model = GRUAutoencoder()
    model.load_state_dict(torch.load(args.checkpoint, map_location='cpu'))
    model.eval()
    scaler = joblib.load(args.scaler)

    rows = []
    for log, d in flights.items():
        X = d[FEATURES].to_numpy(dtype=float)
        X = np.nan_to_num(X, nan=0.0)
        Xs = scaler.transform(X.reshape(-1, X.shape[1])).reshape(X.shape)
        s = window_scores(model, sequences(Xs.astype(np.float32), args.stride))
        if not len(s):
            continue
        rows.append({'log': log, 'mse_median': float(np.median(s)),
                     'mse_max': float(np.max(s)),
                     'alarm_frac': float((s > AUTHOR_THRESHOLD).mean()),
                     'n_windows': int(len(s))})
    R = pd.DataFrame(rows).merge(meta[['log', 'cat']], on='log', how='left')
    summ = {
        'mode': 'author_checkpoint_as_is',
        'checkpoint': str(args.checkpoint),
        'author_threshold': AUTHOR_THRESHOLD,
        'flights': int(len(R)),
        'alarm_frac_mean': round(float(R['alarm_frac'].mean()), 4),
        'flights_all_alarm': int((R['alarm_frac'] > 0.99).sum()),
        'mse_median_over_flights': float(R['mse_median'].median()),
        'mse_over_threshold': float(R['mse_median'].median() / AUTHOR_THRESHOLD),
        'by_folder': {str(k): {'flights': int(len(g)),
                               'alarm_frac_mean': round(float(g['alarm_frac'].mean()), 3),
                               'mse_median': float(g['mse_median'].median())}
                      for k, g in R.groupby('cat')},
    }
    return R, summ


def run_train(flights, meta, args) -> dict:
    tr, ho = split_normals(meta, args.seed, args.holdout)
    print(f'нормы: обучение {len(tr)}, отложено {len(ho)}')
    Xtr = np.concatenate([flights[k][FEATURES].to_numpy(dtype=float) for k in tr])
    scaler = StandardScaler().fit(Xtr)
    Xtr = scaler.transform(Xtr)
    S_tr = sequences(Xtr.astype(np.float32), SEQ_LEN)
    print(f'обучающих окон: {len(S_tr)}')

    torch.manual_seed(args.seed)
    model = GRUAutoencoder()
    crit = nn.MSELoss(reduction='mean')
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loader = DataLoader(SeqDataset(S_tr), batch_size=args.batch, shuffle=True)
    hist = []
    for ep in range(1, args.epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for b in loader:
            opt.zero_grad()
            loss = crit(model(b), b)
            loss.backward()
            opt.step()
            tot += float(loss) * len(b)
            n += len(b)
        hist.append({'epoch': ep, 'train_mse': tot / max(n, 1)})
        if ep % 5 == 0 or ep == 1:
            print(f'  эпоха {ep:2d}: MSE {tot / max(n, 1):.6f}')

    # порог на отложенных нормах: правило автора (95-й процентиль) и 99-й для сравнения
    ho_scores = []
    for k in ho:
        X = np.nan_to_num(flights[k][FEATURES].to_numpy(dtype=float), nan=0.0)
        ho_scores.append(window_scores(model, sequences(scaler.transform(X).astype(np.float32), args.stride)))
    ho_scores = np.concatenate([s for s in ho_scores if len(s)])
    q95 = float(np.quantile(ho_scores, 0.95))
    q99 = float(np.quantile(ho_scores, 0.99))
    print(f'порог q95 {q95:.6f}, q99 {q99:.6f}, медиана отложенной нормы {np.median(ho_scores):.6f}')

    rows, wins = [], []
    for log, d in flights.items():
        X = np.nan_to_num(d[FEATURES].to_numpy(dtype=float), nan=0.0)
        Xs = scaler.transform(X).astype(np.float32)
        starts = list(range(0, len(Xs) - SEQ_LEN + 1, args.stride))
        s = window_scores(model, sequences(Xs, args.stride))
        if not len(s):
            continue
        fam = d['family'].to_numpy()
        lab = np.array([fam[i:i + SEQ_LEN] for i in starts], dtype=object)
        # окно считается атакой, если больше половины отсчётов помечены не нормой
        non_nom = np.array([float((w != 'nominal').mean()) for w in lab])
        rows.append({'log': log, 'mse_median': float(np.median(s)), 'mse_max': float(np.max(s)),
                     'alarm_q95': float((s > q95).mean()), 'alarm_q99': float((s > q99).mean()),
                     'n_windows': int(len(s))})
        for st, v, non_nom_frac in zip(starts, s, non_nom):
            wins.append((log, st, float(v), float(non_nom_frac)))
    R = pd.DataFrame(rows).merge(meta[['log', 'cat']], on='log', how='left')
    Wn = pd.DataFrame(wins, columns=['log', 'start', 'mse', 'non_nominal_frac']).merge(
        meta[['log', 'cat']], on='log', how='left')

    def auroc_frame(Ws: pd.DataFrame) -> dict:
        out = {}
        norm = Ws[Ws['cat'].astype(str).str.startswith('1')]
        for c in sorted(Ws['cat'].dropna().unique()):
            if str(c).startswith('1'):
                continue
            a = Ws[Ws['cat'] == c]
            if not len(a) or not len(norm):
                continue
            y = np.r_[np.zeros(len(norm)), np.ones(len(a))]
            p = np.r_[norm['mse'].to_numpy(), a['mse'].to_numpy()]
            out[str(c)] = {'windows': int(len(a)), 'auroc': round(float(roc_auc_score(y, p)), 4)}
        # только по меткам строк, чтобы не смешивать папку и xlsx
        lab = Ws[Ws['non_nominal_frac'] >= 0.5]
        nl = Ws[Ws['non_nominal_frac'] <= 0.02]
        if len(lab) and len(nl):
            y = np.r_[np.zeros(len(nl)), np.ones(len(lab))]
            p = np.r_[nl['mse'].to_numpy(), lab['mse'].to_numpy()]
            out['by_xlsx_labels'] = {'attack_windows': int(len(lab)), 'normal_windows': int(len(nl)),
                                     'auroc': round(float(roc_auc_score(y, p)), 4)}
        return out

    summ = {
        'mode': 'retrained_on_own_normals',
        'feature_set': args.feature_set,
        'features': FEATURES,
        'note': ('Авторская архитектура и гиперпараметры, переобучение на своих нормах. '
                 'Порог q95 это правило автора, q99 для сравнения с RNN.'),
        'train_normals': len(tr), 'holdout_normals': len(ho),
        'train_windows': int(len(S_tr)),
        'epochs': args.epochs, 'lr': args.lr, 'batch': args.batch,
        'seq_len': SEQ_LEN, 'grid_hz': GRID_HZ,
        'threshold_q95': q95, 'threshold_q99': q99,
        'holdout_normal_mse_median': float(np.median(ho_scores)),
        'holdout_normal_alarm_frac_q95': float((ho_scores > q95).mean()),
        'holdout_normal_alarm_frac_q99': float((ho_scores > q99).mean()),
        'by_folder': {str(k): {'flights': int(len(g)),
                               'alarm_q95': round(float(g['alarm_q95'].mean()), 3),
                               'alarm_q99': round(float(g['alarm_q99'].mean()), 3),
                               'mse_median': float(g['mse_median'].median())}
                      for k, g in R.groupby('cat')},
        'auroc': auroc_frame(Wn),
        'train_curve': hist,
    }
    return R, Wn, summ


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--wide', default=str(ROOT / 'my_data/ulg/all'))
    ap.add_argument('--categories', default=str(ROOT / 'my_data/ulg/file_categories.csv'))
    ap.add_argument('--out', default=str(ROOT / 'my_data/reports/lightweight_mydata'))
    ap.add_argument('--checkpoint', default=str(ROOT / 'lightweight_privacy/cpts_539_drone/models/gru_autoencoder.pth'))
    ap.add_argument('--scaler', default=str(ROOT / 'lightweight_privacy/cpts_539_drone/models/scaler.pkl'))
    ap.add_argument('--transfer', action='store_true', help='авторский чекпойнт как есть')
    ap.add_argument('--train', action='store_true', help='переобучение на своих нормах')
    ap.add_argument('--feature-set', default='author', choices=sorted(FEATURE_SETS),
                    help='author: широта и долгота как у автора; relative: смещение от старта в метрах')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--stride', type=int, default=5, help='шаг окна при оценке, отсчётов на 10 Гц')
    ap.add_argument('--holdout', type=int, default=6, help='сколько норм отложить для порога')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    if not (args.transfer or args.train):
        ap.error('нужен хотя бы один режим: --transfer или --train')
    if args.transfer and args.feature_set != 'author':
        ap.error('--transfer работает только с авторским набором признаков')
    global FEATURES
    FEATURES = FEATURE_SETS[args.feature_set]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    flights, meta = build_dataset(args)
    print(f'полётов загружено: {len(flights)}, строк на 10 Гц: {int(meta["rows"].sum())}')

    if args.transfer:
        R, summ = run_transfer(flights, meta, args)
        R.to_csv(out / 'transfer_by_flight.csv', index=False)
        (out / 'transfer_summary.json').write_text(
            json.dumps(summ, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f"\nперенос авторского чекпойнта: медиана MSE по полётам "
              f"{summ['mse_median_over_flights']:.3g} при пороге {AUTHOR_THRESHOLD}")
        print(f"в раз выше порога: {summ['mse_over_threshold']:.3g}")
        print(f"полётов, где тревога на 100 % окон: {summ['flights_all_alarm']} "
              f"из {summ['flights']}")
        for k, b in summ['by_folder'].items():
            print(f'  {k:24s} полётов {b["flights"]:3d}  тревог {b["alarm_frac_mean"]:.3f}  '
                  f'MSE {b["mse_median"]:.3g}')

    if args.train:
        R, Wn, summ = run_train(flights, meta, args)
        R.to_csv(out / 'train_by_flight.csv', index=False)
        Wn.to_csv(out / 'train_windows.csv', index=False)
        (out / 'train_summary.json').write_text(
            json.dumps(summ, ensure_ascii=False, indent=2), encoding='utf-8')
        print('\nдоли тревог по папкам (q95 это правило автора, q99 для сравнения с RNN):')
        for k, b in summ['by_folder'].items():
            print(f'  {k:24s} полётов {b["flights"]:3d}  q95 {b["alarm_q95"]:.3f}  '
                  f'q99 {b["alarm_q99"]:.3f}  MSE {b["mse_median"]:.3g}')
        print('\nAUROC по папкам:')
        for k, b in summ['auroc'].items():
            print(f'  {k:24s} {b}')
    print(f'\nотчёт: {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

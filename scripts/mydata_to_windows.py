#!/usr/bin/env python3
"""
mydata_to_windows.py -- окна физической согласованности из своих CSV.

Собирает тот же windows.csv, что и авторский src/sih_features.py, но из CSV, а не
из ULog. Логика признаков не дублируется: вызывается функция window_features()
из клона uav_gnss_triage, поэтому признаки совпадают с авторскими по определению.

Каналы строятся из карты колонок (та же, что для HO-LLN) плюс необязательная
секция "channels" для полей, которых нет в AV-GPS:
  {"channels": {"eN": "local_x", "eE": "local_y", "eD": "local_z",
                "ax": "ax", "ay": "ay", "az": "az",
                "inn_gpsHpos0": "innov_x", "rx_eph": "eph"}}

Примеры:
  python scripts/mydata_to_windows.py --in my_data/raw --map my_data/mapped/avgps_map.json --out my_data/features
  python scripts/mydata_to_windows.py --in my_data/raw --map my_data/mapped/avgps_map.json --out my_data/features --hz 5
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'uav_gnss_triage' / 'src'))

from mydata_inspect import read_table, collect, find_time_column   # noqa: E402
from mydata_to_avgps import to_seconds, build_label      # noqa: E402

try:
    from sih_features import window_features, HZ as REPO_HZ   # noqa: E402
except Exception as e:                                    # noqa: BLE001
    raise SystemExit(f'не удалось импортировать sih_features из uav_gnss_triage: {e}\n'
                     f'проверьте, что клон лежит в {ROOT / "uav_gnss_triage"}')

EARTH = 111320.0


# --------------------------------------------------------------- каналы
def euler_to_quat(roll_deg, pitch_deg, yaw_deg):
    r = np.radians(np.asarray(roll_deg, dtype=float))
    p = np.radians(np.asarray(pitch_deg, dtype=float))
    y = np.radians(np.asarray(yaw_deg, dtype=float))
    cr, sr = np.cos(r / 2), np.sin(r / 2)
    cp, sp = np.cos(p / 2), np.sin(p / 2)
    cy, sy = np.cos(y / 2), np.sin(y / 2)
    return np.stack([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ], axis=1)


def col(df: pd.DataFrame, name: str) -> np.ndarray | None:
    if name and name in df.columns:
        return pd.to_numeric(df[name], errors='coerce').to_numpy(dtype=float)
    return None


def build_channels(df: pd.DataFrame, cfg: dict, hz: float) -> tuple[pd.DataFrame, dict]:
    """Строит таблицу каналов на равномерной сетке hz Гц."""
    tspec = cfg.get('time') or {}
    tcol = tspec.get('column')
    if tcol is None or tcol not in df.columns:
        tcol = find_time_column(df)
    if tcol is None:
        raise KeyError('не найдена колонка времени')
    t = to_seconds(df[tcol], tspec.get('unit', 'auto'))
    t = t - np.nanmin(t[np.isfinite(t)])
    ok = np.isfinite(t)
    t, df = t[ok], df.loc[ok].reset_index(drop=True)
    backsteps = int(np.sum(np.diff(t) < 0))
    order = np.argsort(t)
    t, df = t[order], df.iloc[order].reset_index(drop=True)

    grid = np.arange(0.0, max(float(t[-1]), 1.0), 1.0 / hz)
    dt = np.diff(t)
    dt = dt[np.isfinite(dt) & (dt > 0)]
    native_hz = float(1.0 / np.median(dt)) if dt.size else float('nan')
    info = {'time_column': tcol, 'rows': int(len(df)), 'duration_s': round(float(t[-1]), 2),
            'grid_points': int(len(grid)), 'native_hz': round(native_hz, 3),
            'time_backsteps': backsteps, 'channels': []}

    def interp(v, max_gap=0.6):
        if v is None:
            return None
        s = pd.Series(v).interpolate(limit_direction='both', limit=int(max_gap * hz))
        return np.interp(grid, t, s.to_numpy(dtype=float), left=np.nan, right=np.nan)

    def hold(v):
        if v is None:
            return None
        idx = np.clip(np.searchsorted(t, grid, side='right') - 1, 0, len(t) - 1)
        return np.asarray(v, dtype=float)[idx]

    m = cfg.get('columns') or {}
    ch = {'t': grid}

    lat = interp(col(df, m.get('GPS Latitude')))
    lon = interp(col(df, m.get('GPS Longitude')))
    if lat is None or lon is None:
        raise KeyError('нет широты или долготы: без них признаки не построить')
    lat0 = float(np.nanmean(lat[:max(1, int(hz))]))
    lon0 = float(np.nanmean(lon[:max(1, int(hz))]))
    ch['gN'] = (lat - lat0) * EARTH
    ch['gE'] = (lon - lon0) * EARTH * math.cos(math.radians(lat0))

    alt = interp(col(df, m.get('Altitude AMSL (m)')))
    if alt is None:
        alt = interp(col(df, m.get('Relative Altitude (m)')))
    ch['gD'] = -(alt - alt[0]) if alt is not None else np.zeros_like(grid)

    vn = interp(col(df, m.get('Longitudinal Velocity (m/s)')))
    ve = interp(col(df, m.get('Lateral Velocity (m/s)')))
    if vn is None or ve is None:
        speed = interp(col(df, m.get('Velocity (m/s)')))
        head = interp(col(df, m.get('Heading (deg)')))
        if head is None:
            head = interp(col(df, m.get('Yaw (deg)')))
        if speed is None or head is None:
            raise KeyError('нет скорости или курса: без них признаки не построить')
        vn = speed * np.cos(np.radians(head))
        ve = speed * np.sin(np.radians(head))
    ch['gvN'], ch['gvE'] = vn, ve
    ch['gvD'] = np.zeros_like(grid)

    # валидность фикса
    gq = cfg.get('gps_quality') or {}
    valid = np.ones_like(grid)
    for key, cmp, default in (('fix_column', 'ge', 3), ('satellites_column', 'ge', 5), ('hdop_column', 'le', 5.0)):
        src = gq.get(key)
        if src in df.columns:
            v = hold(col(df, src))
            thr = float(gq.get('fix_min' if key == 'fix_column' else
                               'satellites_min' if key == 'satellites_column' else 'hdop_max', default))
            valid *= (v >= thr) if cmp == 'ge' else (v <= thr)
    ch['gps_msg'] = np.ones_like(grid)
    ch['gps_valid'] = valid.astype(float)

    # приёмниковый канал: колонки создаются всегда, иначе window_features падает на w[c]
    extra = cfg.get('channels') or {}
    rx_map = {'rx_eph': extra.get('rx_eph') or gq.get('eph_column'),
              'rx_sats': extra.get('rx_sats') or gq.get('satellites_column'),
              'rx_fix': extra.get('rx_fix') or gq.get('fix_column'),
              'rx_jam': extra.get('rx_jam'),
              'rx_noise': extra.get('rx_noise'),
              'rx_svar': extra.get('rx_svar')}
    for name, src in rx_map.items():
        if src in df.columns:
            ch[name] = hold(col(df, src))
            info['channels'].append(name)
        else:
            ch[name] = np.full_like(grid, np.nan)

    # барометр
    bsrc = extra.get('baroAlt') or m.get('Baro Altitude (m)')
    if bsrc in df.columns:
        ch['baroAlt'] = interp(col(df, bsrc))
        info['channels'].append('baroAlt')

    # EKF-оценка и ориентация
    for name in ('eN', 'eE', 'eD', 'evN', 'evE', 'evD'):
        src = extra.get(name)
        if src in df.columns:
            ch[name] = interp(col(df, src))
            info['channels'].append(name)

    roll = col(df, m.get('Roll (deg)'))
    pitch = col(df, m.get('Pitch (deg)'))
    yaw = col(df, m.get('Yaw (deg)'))
    if yaw is None:
        yaw = col(df, m.get('Heading (deg)'))
    if roll is not None and pitch is not None and yaw is not None:
        q = euler_to_quat(roll, pitch, yaw)
        qi = np.stack([interp(q[:, i]) for i in range(4)], axis=1)
        nrm = np.linalg.norm(qi, axis=1)
        qi = qi / np.where(nrm > 0, nrm, np.nan)[:, None]
        for i in range(4):
            ch[f'q{i}'] = qi[:, i]
        info['channels'].extend(['q0', 'q1', 'q2', 'q3'])

    # IMU
    ax, ay, az = (col(df, extra.get(k)) for k in ('ax', 'ay', 'az'))
    if ax is not None and ay is not None and az is not None:
        idx = np.clip(np.searchsorted(grid, t) - 1, 0, len(grid) - 1)
        for j, (k, v) in enumerate((('ax', ax), ('ay', ay), ('az', az))):
            s = pd.Series(v).groupby(idx).mean()
            ch[k] = s.reindex(range(len(grid))).to_numpy()
            info['channels'].append(k)
    gx, gy, gz = (col(df, extra.get(k)) for k in ('gx', 'gy', 'gz'))
    if gx is not None and gy is not None and gz is not None:
        gnorm = np.sqrt(np.nan_to_num(gx) ** 2 + np.nan_to_num(gy) ** 2 + np.nan_to_num(gz) ** 2)
        # std по одному отсчёту в ячейке сетки всегда NaN, поэтому считаем скользящее
        # std по времени: окно 0.2 с (при 5 Гц это 3 отсчёта минимум). У автора
        # гироскоп приходит с 250 Гц, у нас частота лога может совпадать с сеткой.
        nh = info.get('native_hz')
        win = max(3, int(round(0.2 * (nh if nh == nh else hz))))
        gs = pd.Series(gnorm).rolling(win, min_periods=2, center=True).std()
        ch['gyro_std'] = np.interp(grid, t, gs.to_numpy(dtype=float))
        info['channels'].append('gyro_std')

    # магнитометр
    mx, my, mz = (col(df, extra.get(k)) for k in ('mx', 'my', 'mz'))
    if mx is not None and my is not None and mz is not None:
        ch['magNorm'] = interp(np.sqrt(np.nan_to_num(mx) ** 2 + np.nan_to_num(my) ** 2 + np.nan_to_num(mz) ** 2))
        info['channels'].append('magNorm')

    # отдельные каналы «сырых» датчиков: у автора это другие топики, у нас одна колонка
    # с готовой величиной (норма поля или давление). Дают признаки mag_raw_std / baro_raw_std.
    for key in ('magRaw', 'baroRaw'):
        src = extra.get(key)
        if src in df.columns:
            ch[key] = interp(col(df, src), max_gap=2.5)
            info['channels'].append(key)

    # невязки EKF
    for name in [k for k in extra if k.startswith('inn_') or k.startswith('tr_')]:
        src = extra[name]
        if src in df.columns:
            ch[name] = interp(col(df, src))
            info['channels'].append(name)

    return pd.DataFrame(ch), info


# --------------------------------------------------------------- окна
def _label_windows_family(win: pd.DataFrame, df: pd.DataFrame, cfg: dict,
                          t0: float, fam_col: str) -> pd.DataFrame:
    """Метка окна по семейству атаки (spoof, gps_degrade, sensor_fault).

    Эталонный набор автора размечает окна не бинарно, а семейством, поэтому
    `window_label` и `family` получают одно и то же значение. Если в окне
    несколько семейств, берётся самое частое.
    """
    tspec = cfg.get('time') or {}
    tcol = tspec.get('column')
    if tcol is None or tcol not in df.columns:
        win['window_label'] = 'unlabelled'
        win['family'] = 'unlabelled'
        win['subtype'] = 'none'
        return win
    t = to_seconds(df[tcol], tspec.get('unit', 'auto'))
    t = t - np.nanmin(t[np.isfinite(t)]) - t0
    fam = df[fam_col].fillna('').astype(str).str.strip().str.lower().to_numpy()
    ignore = {'', 'nan', 'none', 'normal', 'nominal', 'unknown'}
    labels, families, subtypes = [], [], []
    for _, r in win.iterrows():
        m = (t >= r['t_start']) & (t < r['t_end'])
        attack = [v for v in fam[m] if v not in ignore]
        if attack:
            pick = pd.Series(attack).value_counts().idxmax()
            labels.append(pick)
            families.append(pick)
            subtypes.append('unknown')
        else:
            labels.append('nominal')
            families.append('nominal')
            subtypes.append('none')
    win['window_label'] = labels
    win['family'] = families
    win['subtype'] = subtypes
    return win


def label_windows(win: pd.DataFrame, df: pd.DataFrame, cfg: dict, t0: float) -> pd.DataFrame:
    """Метка окна: attack, если внутри окна есть хотя бы одна атакованная строка."""
    spec = cfg.get('label') or {}
    fam_col = spec.get('family_column')
    if fam_col and fam_col in df.columns:
        return _label_windows_family(win, df, cfg, t0, fam_col)
    label, has = build_label(df, spec)
    if not has:
        win['window_label'] = 'unlabelled'
        win['family'] = 'unlabelled'
        win['subtype'] = 'none'
        return win
    tspec = cfg.get('time') or {}
    tcol = tspec.get('column')
    if tcol is None or tcol not in df.columns:
        win['window_label'] = 'unlabelled'
        win['family'] = 'unlabelled'
        win['subtype'] = 'none'
        return win
    t = to_seconds(df[tcol], tspec.get('unit', 'auto'))
    t = t - np.nanmin(t[np.isfinite(t)]) - t0
    labels = []
    for _, r in win.iterrows():
        m = (t >= r['t_start']) & (t < r['t_end'])
        labels.append('spoof' if (m.any() and label[m].max() == 1) else 'nominal')
    win['window_label'] = labels
    win['family'] = labels
    # подтип у наших логов неизвестен: sih_model требует колонку, но для вердикта она не нужна
    win['subtype'] = [('none' if v == 'nominal' else 'unknown') for v in labels]
    return win


def process(path: Path, cfg: dict, hz: float) -> tuple[pd.DataFrame, dict]:
    df, _ = read_table(path)
    ch, info = build_channels(df, cfg, hz)
    feats = window_features(ch)
    if feats.empty:
        raise RuntimeError(f'{path.name}: окна не построены, запись короче окна 5 с')
    feats.insert(0, 'flight_id', path.stem)
    feats.insert(1, 'source', 'real')
    feats = label_windows(feats, df, cfg, 0.0)
    info['windows'] = int(len(feats))
    info['window_labels'] = {str(k): int(v) for k, v in feats['window_label'].value_counts().items()}
    return feats, info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--in', dest='inp', required=True)
    ap.add_argument('--map', dest='mapfile', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--hz', type=float, default=5.0, help='частота сетки, по умолчанию 5 Гц как в репозитории')
    args = ap.parse_args()

    cfg = json.loads(Path(args.mapfile).read_text(encoding='utf-8'))
    files = collect(Path(args.inp))
    if not files:
        print(f'нет CSV по пути {args.inp}', file=sys.stderr)
        return 1

    all_win, flights, infos = [], [], []
    for f in files:
        try:
            w, info = process(f, cfg, args.hz)
        except Exception as e:                            # noqa: BLE001
            print(f'[{f.name}] ОШИБКА: {type(e).__name__}: {e}')
            infos.append({'file': f.name, 'error': str(e)})
            continue
        all_win.append(w)
        flights.append({'flight_id': f.stem, 'source': 'real', 'rows': info['rows'],
                        'duration_s': info['duration_s'], 'windows': info['windows']})
        infos.append({'file': f.name, **info})
        print(f'[{f.name}] {info["duration_s"]} с, окон {info["windows"]}, '
              f'метки {info["window_labels"]}')
        nh = info.get('native_hz')
        if info.get('time_backsteps', 0) > 0:
            print(f'  ВНИМАНИЕ: время в файле идёт назад {info["time_backsteps"]} раз. '
                  f'Скорее всего в одном CSV лежит несколько полётов: строки пересортированы '
                  f'по времени и окна на стыке полётов бессмысленны. Разделите файл по полётам.')
        if nh == nh and nh < 0.8 * args.hz:
            print(f'  ВНИМАНИЕ: родная частота лога {nh} Гц ниже сетки {args.hz} Гц. '
                  f'Окна получатся на интерполированных значениях: признаки сгладятся, '
                  f'а разброс (std, RMS) окажется заниженным. Для честного сравнения '
                  f'лучше лог с частотой не ниже 5 Гц.')

    if not all_win:
        print('ни одного файла не обработано', file=sys.stderr)
        return 2

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    W = pd.concat(all_win, ignore_index=True)
    W.to_csv(out / 'windows.csv', index=False)
    pd.DataFrame(flights).to_csv(out / 'flights.csv', index=False)
    (out / 'windows_summary.json').write_text(
        json.dumps({'hz': args.hz, 'files': infos}, ensure_ascii=False, indent=2), encoding='utf-8')

    print(f'\nокон всего {len(W)}, полётов {len(flights)}')
    print(f'записано: {out / "windows.csv"}, {out / "flights.csv"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

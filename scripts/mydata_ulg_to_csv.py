#!/usr/bin/env python3
"""
mydata_ulg_to_csv.py -- конвертер логов PX4 (.ulg) в CSV и карту колонок.

Зачем нужен отдельный конвертер:
  * CSV-выгрузки `*_OPT (0).csv` рядом с логами содержат 13 колонок и не годятся
    ни для HO-LLN, ни для признаков uav_gnss_triage;
  * `.ulg` содержит всё нужное, но читать его умеет только pyulog;
  * конвертер переводит единицы, строит общую сетку времени и называет колонки
    так, чтобы их находили `mydata_inspect`, `mydata_make_map` и `window_features()`.

Карта колонок пишется сразу точной: конвертер знает, что куда положил, поэтому
угадывания по синонимам не нужно.

Примеры:
  python scripts/mydata_ulg_to_csv.py --in "dataReal/1 нормальный полет/02.08.22" --out my_data/ulg
  python scripts/mydata_ulg_to_csv.py --in "dataReal/2 асинхронные атаки" --out my_data/ulg --labels dataReal/2\\ асинхронные\\ атаки
  python scripts/mydata_ulg_to_csv.py --in my.ulg --out my_data/ulg --hz 100 --speed gps
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from mydata_ulg import ulog_to_frame, write_csv          # noqa: E402

# Колонки, которые конвертер кладёт в CSV, и их канонические имена в AV-GPS.
AVGPS_MAP = {
    'GPS Latitude': 'GPS Latitude',
    'GPS Longitude': 'GPS Longitude',
    'Altitude AMSL (m)': 'Altitude AMSL (m)',
    'Relative Altitude (m)': 'Relative Altitude (m)',
    'Velocity (m/s)': 'Velocity (m/s)',
    'Heading (deg)': 'Heading (deg)',
    'Yaw (deg)': 'Yaw (deg)',
    'Roll (deg)': 'Roll (deg)',
    'Pitch (deg)': 'Pitch (deg)',
    'GPS HDOP': 'GPS HDOP',
    'GPS VDOP': 'GPS VDOP',
    'Satellite Count': 'Satellite Count',
}

# Каналы для uav_gnss_triage: имя канала -> колонка CSV.
CHANNEL_MAP = {
    'eN': 'localN', 'eE': 'localE', 'eD': 'localD',
    'evN': 'velN', 'evE': 'velE', 'evD': 'velD',
    'ax': 'ax', 'ay': 'ay', 'az': 'az',
    'gx': 'gx', 'gy': 'gy', 'gz': 'gz',
    'mx': 'mx', 'my': 'my', 'mz': 'mz',
    'magRaw': 'magRaw', 'baroAlt': 'baroAlt', 'baroRaw': 'baroRaw',
    'rx_eph': 'rx_eph', 'rx_sats': 'rx_sats', 'rx_fix': 'rx_fix',
    'rx_jam': 'rx_jam', 'rx_noise': 'rx_noise', 'rx_svar': 'rx_svar',
}


def build_map(cols) -> dict:
    """Точная карта колонок по фактическому набору колонок CSV.

    `cols` это набор имён колонок, а не один файл: у логов без меток нет
    колонки `label`, и карта не должна от этого зависеть.
    """
    cols = set(cols)
    columns = {c: c for c in AVGPS_MAP if c in cols}
    channels = {k: v for k, v in CHANNEL_MAP.items() if v in cols}
    for c in cols:
        if c.startswith('inn_') or c.startswith('tr_'):
            channels[c] = c

    # Velocity (m/s) есть всегда (EKF или приёмник), Longitudinal/Lateral не заполняем:
    # это NED-компоненты, а не оси корпуса, и HO-LLN по умолчанию их не использует.
    gps_quality = {'fix_min': 3, 'satellites_min': 5, 'hdop_max': 5.0}
    if 'Satellite Count' in cols:
        gps_quality['satellites_column'] = 'Satellite Count'
    if 'GPS HDOP' in cols:
        gps_quality['hdop_column'] = 'GPS HDOP'
    if 'rx_fix' in cols:
        gps_quality['fix_column'] = 'rx_fix'
    if 'rx_eph' in cols:
        gps_quality['eph_column'] = 'rx_eph'

    label = {'column': 'label' if 'label' in cols else None}
    if 'family' in cols:
        label['family_column'] = 'family'
    return {
        '_комментарий': 'Карта собрана конвертером ULog: соответствия точные, не угаданные.',
        'flight_id': 'filename',
        'time': {'column': 'timestamp_us', 'unit': 'us'},
        'label': label,
        'columns': columns,
        'units': {},
        'gps_quality': gps_quality,
        'channels': channels,
    }


# --------------------------------------------------------------- метки
def load_labels(labels_dir: Path | None, stem: str) -> pd.DataFrame | None:
    """Ищет файл меток для лога: точное имя, нормализованное, затем xlsx."""
    if labels_dir is None or not labels_dir.exists():
        return None
    from mydata_ulg_labels import match_label_file, read_xlsx_labels   # noqa: PLC0415
    cand = match_label_file(labels_dir, stem, '_labels.csv')
    if cand is not None:
        return pd.read_csv(cand)
    xlsx = match_label_file(labels_dir, stem, '.xlsx')
    if xlsx is not None:
        return read_xlsx_labels(xlsx)
    return None


def attach_labels(df: pd.DataFrame, labels: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Приклеивает метки по времени: последняя метка не позже отсчёта.

    Метки пишутся на каждой проверке детектора (около 10 Гц), отсчёты идут с
    частотой сетки, поэтому допуск 1 с: разрыв больше означает, что детектор
    молчал, и метку брать нельзя.
    """
    lab = labels.sort_values('timestamp_us')
    out = pd.merge_asof(df.sort_values('timestamp_us'), lab,
                        on='timestamp_us', direction='backward',
                        tolerance=1_000_000)
    info = {'label_rows': int(lab.shape[0]),
            'label_matched': int(out['label'].notna().sum()) if 'label' in out else 0,
            'label_unmatched': int(out['label'].isna().sum()) if 'label' in out else len(out)}
    if 'label' in out:
        out['label'] = out['label'].fillna(0).astype(int)
        info['attack_frac'] = round(float(out['label'].mean()), 4)
    if 'attack_status' in out:
        info['label_counts'] = {str(k): int(v) for k, v in
                                out['attack_status'].value_counts(dropna=False).items()}
    if 'family' in out:
        info['family_counts'] = {str(k): int(v) for k, v in
                                 out['family'].value_counts(dropna=False).items()}
    return out, info


# --------------------------------------------------------------- CLI
def collect_ulgs(path: Path) -> list[Path]:
    """Все .ulg, кроме служебных: macOS кладёт рядом `._имя.ulg`, а `test.ulg`
    в наборе это пустая заготовка без топиков."""
    if not path.is_dir():
        return [path]
    out = []
    for p in sorted(path.rglob('*.ulg')):
        if p.name.startswith('._') or p.stem.lower() == 'test':
            continue
        if p.stat().st_size == 0:
            continue
        out.append(p)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--in', dest='inp', required=True, help='файл .ulg или папка с логами')
    ap.add_argument('--out', required=True, help='папка для CSV')
    ap.add_argument('--map-out', default=None,
                    help='куда записать карту (по умолчанию <out>/ulg_map.json)')
    ap.add_argument('--labels', default=None,
                    help='папка с <имя>_labels.csv или xlsx с метками')
    ap.add_argument('--hz', type=float, default=50.0, help='частота сетки (по умолчанию 50)')
    ap.add_argument('--speed', choices=['ekf', 'gps', 'both'], default='ekf',
                    help='источник скорости: EKF (по умолчанию), приёмник, оба')
    ap.add_argument('--heading', choices=['ekf', 'yaw', 'course'], default='ekf',
                    help='источник курса: EKF (по умолчанию), кватернион, направление движения')
    ap.add_argument('--no-imu', action='store_true', help='не выгружать IMU')
    ap.add_argument('--limit', type=int, default=0, help='обработать только первые N логов')
    args = ap.parse_args()

    files = collect_ulgs(Path(args.inp))
    if not files:
        print(f'нет .ulg по пути {args.inp}', file=sys.stderr)
        return 1
    if args.limit:
        files = files[:args.limit]

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    labels_dir = Path(args.labels) if args.labels else None

    infos, frames = [], []
    for f in files:
        try:
            df, info = ulog_to_frame(f, hz=args.hz, speed_source=args.speed,
                                     heading_source=args.heading,
                                     with_imu=not args.no_imu)
        except Exception as e:                              # noqa: BLE001
            print(f'[{f.name}] ОШИБКА: {type(e).__name__}: {e}')
            infos.append({'file': str(f), 'error': f'{type(e).__name__}: {e}'})
            continue

        lab = load_labels(labels_dir, f.stem)
        if lab is not None:
            df, linfo = attach_labels(df, lab)
            info['labels'] = linfo
            info['columns'] = int(df.shape[1])

        dst = write_csv(df, outdir / f'{f.stem}.csv')
        info['csv'] = str(dst)
        infos.append(info)
        frames.append((f.stem, df))

        print(f'\n[{f.name}]')
        print(f'  длительность {info["duration_s"]} с, строк {info["rows"]}, '
              f'колонок {info["columns"]}, сетка {args.hz:g} Гц')
        print(f'  топиков: {len(info["topics"])}')
        if info.get('imu_source'):
            print(f'  IMU: {info["imu_source"]}')
        if info.get('labels'):
            L = info['labels']
            print(f'  метки: строк {L["label_rows"]}, сопоставлено {L["label_matched"]}, '
                  f'доля атаки {L.get("attack_frac")}')
            if L.get('label_counts'):
                print(f'    классы: {L["label_counts"]}')
        missing = [k for k, col in CHANNEL_MAP.items() if col not in df.columns]
        if missing:
            print(f'  каналов нет: {", ".join(missing)}')
        worst = [(k, v) for k, v in info['nan_frac'].items() if v > 0.001]
        if worst:
            worst.sort(key=lambda kv: -kv[1])
            print('  больше всего пропусков: ' +
                  ', '.join(f'{k} {v:.0%}' for k, v in worst[:5]))

    if not frames:
        print('\nни один лог не сконвертирован', file=sys.stderr)
        return 2

    # карта по объединению колонок всех логов: у лога без меток нет `label`
    all_cols = set()
    for _, df in frames:
        all_cols.update(df.columns)
    mp = build_map(all_cols)
    map_path = Path(args.map_out) if args.map_out else outdir / 'ulg_map.json'
    map_path.parent.mkdir(parents=True, exist_ok=True)
    map_path.write_text(json.dumps(mp, ensure_ascii=False, indent=2), encoding='utf-8')

    summary = outdir / 'ulg_convert_summary.json'
    summary.write_text(json.dumps({'hz': args.hz, 'speed': args.speed,
                                   'heading': args.heading, 'map': str(map_path),
                                   'files': infos}, ensure_ascii=False, indent=2),
                       encoding='utf-8')
    print(f'\nсконвертировано {len(frames)} из {len(files)}')
    print(f'карта: {map_path}')
    print(f'сводка: {summary}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

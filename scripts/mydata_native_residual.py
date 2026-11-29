"""Невязка на нативной частоте ГНСС, посчитанная прямо из `.ulg`.

Зачем отдельный скрипт. Конвертер раскладывает всё на сетку 50 Гц, а в логах
нативные частоты другие: `vehicle_gps_position` идёт около 2.06 Гц, а
`vehicle_local_position` около 10 Гц. Поэтому в широком CSV координата ГНСС уже
интерполирована, и восстановить по ней нативные интервалы нельзя.

Здесь берутся исходные топики: для каждой пары соседних сообщений
`vehicle_gps_position` считается перемещение по координатам, и с ним
сравнивается перемещение EKF (`vehicle_local_position`) за тот же интервал,
взятое линейной интерполяцией по времени. Разность это невязка на нативном шаге.

Результат: `native_residual_by_folder.csv` и `native_residual_by_flight.csv`
(по полёту медиана, q99 и худший шаг; по папке медиана этих величин по полётам).

Запуск:
    python scripts/mydata_native_residual.py
"""

from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'my_data/ulg/reports/attack_subtypes'
EARTH_R = 6_371_000.0


def find_ulg(name: str) -> Path | None:
    hits = glob.glob(str(ROOT / 'dataReal' / '**' / f'{name}.ulg'), recursive=True)
    return Path(hits[0]) if hits else None


def topic(ulog, names: tuple[str, ...]):
    """Первый топик из списка, причём порядок в списке важнее порядка в логе."""
    for name in names:
        for d in ulog.data_list:
            if d.name == name:
                return d.data
    return None


def flight_residual(path: Path) -> dict | None:
    from pyulog import ULog

    u = ULog(str(path))
    gps = topic(u, ('vehicle_gps_position', 'sensor_gps'))
    loc = topic(u, ('vehicle_local_position',))
    if gps is None or loc is None:
        return None

    t_gps = gps['timestamp'].astype(np.float64) / 1e6
    lat = gps['lat'].astype(np.float64) * 1e-7
    lon = gps['lon'].astype(np.float64) * 1e-7
    alt = gps['alt'].astype(np.float64) * 1e-3

    t_loc = loc['timestamp'].astype(np.float64) / 1e6
    # В PX4 это NED, ось z смотрит вниз; знак для длины шага не важен.
    enu = [loc['x'].astype(np.float64), loc['y'].astype(np.float64),
           loc['z'].astype(np.float64)]

    order = np.argsort(t_gps)
    t_gps, lat, lon, alt = t_gps[order], lat[order], lon[order], alt[order]
    if len(t_gps) < 10:
        return None

    la = np.radians(lat)
    d_n = np.diff(la) * EARTH_R
    d_e = np.diff(np.radians(lon)) * EARTH_R * np.cos(la[:-1])
    d_u = np.diff(alt)
    step_gps = np.sqrt(d_n ** 2 + d_e ** 2 + d_u ** 2)

    # Положение EKF в те же моменты: линейная интерполяция по времени.
    inside = (t_gps >= t_loc[0]) & (t_gps <= t_loc[-1])
    t_pair = t_gps[:-1][inside[:-1] & inside[1:]]
    t_pair_next = t_gps[1:][inside[:-1] & inside[1:]]
    pos = [np.interp(t_gps, t_loc, c) for c in enu]
    d_ekf = np.sqrt(sum((np.interp(t_pair_next, t_gps, c)
                         - np.interp(t_pair, t_gps, c)) ** 2 for c in pos))

    r = np.abs(step_gps[inside[:-1] & inside[1:]] - d_ekf)
    r = r[np.isfinite(r)]
    if r.size < 10:
        return None
    return {'updates': int(r.size), 'median': float(np.median(r)),
            'q99': float(np.percentile(r, 99)), 'max': float(np.max(r))}


def main() -> int:
    cats = pd.read_csv(ROOT / 'my_data/ulg/file_categories.csv')
    rows = []
    for log, cat in zip(cats['log'], cats['cat']):
        p = find_ulg(log)
        if p is None:
            print(f'нет файла для {log}')
            continue
        r = flight_residual(p)
        if r is None:
            print(f'не хватило топиков в {log}')
            continue
        r.update({'cat': cat, 'log': log})
        rows.append(r)

    per_flight = pd.DataFrame(rows)
    table = (per_flight.groupby('cat')
             .agg(flights=('log', 'count'),
                  updates=('updates', 'sum'),
                  residual_median=('median', 'median'),
                  residual_q99=('q99', 'median'),
                  residual_worst=('max', 'median'))
             .round(4).reset_index())
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / 'native_residual_by_folder.csv', index=False)
    per_flight.round(6).to_csv(OUT / 'native_residual_by_flight.csv', index=False)
    print(table.to_string(index=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

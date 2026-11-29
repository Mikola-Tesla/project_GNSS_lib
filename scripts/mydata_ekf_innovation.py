#!/usr/bin/env python3
"""
mydata_ekf_innovation.py -- два числа про ГНСС и EKF прямо из `.ulg`.

Зачем. В отчёте (таблица 19) рядом стоят две разные величины:

1. Расхождение координат ГНСС с оценкой EKF. Это расстояние между положением,
   которое даёт приёмник, и положением, которое даёт фильтр. Считается на нативных
   отсчётах ГНСС: широта и долгота из `vehicle_gps_position` переводятся в метры
   NED относительно `ref_lat`/`ref_lon` фильтра, из `vehicle_local_position`
   интерполируются `x`/`y` на те же моменты, берётся длина разности.
2. Невязка самого EKF. Это то, что фильтр считает расхождением измерения с
   прогнозом; берётся из `estimator_innovations`, поля `gps_hpos[0]` и
   `gps_hpos[1]`, как длина вектора.

Обе величины считаются на нативной частоте ГНСС, а не на сетке 50 Гц: на сетке
интерполяция размазывает шаг на 21 строку и медиана падает в разы.

Берётся экземпляр EKF с `multi_id = 0`: в логах PX4 пишутся четыре экземпляра
мульти-фильтра, и нулевой это основной. По полёту берётся медиана, по папке
медиана по полётам.

Пишет:
  my_data/ulg/gps_vs_ekf_offset.csv                       -- по полётам
  my_data/ulg/reports/attack_subtypes/ekf_gps_innovation_by_flight.csv
  my_data/ulg/reports/attack_subtypes/ekf_gps_innovation_by_folder.csv
  my_data/ulg/reports/attack_subtypes/ekf_gps_innovation.json

Пример:
  python scripts/mydata_ekf_innovation.py
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

DEFAULT_ULG = ROOT / 'dataReal'
DEFAULT_CATS = ROOT / 'my_data/ulg/file_categories.csv'
DEFAULT_OUT = ROOT / 'my_data/ulg/reports/attack_subtypes'
DEFAULT_OFFSET = ROOT / 'my_data/ulg/gps_vs_ekf_offset.csv'

M_PER_DEG = 111320.0


def flight_metrics(path: Path) -> dict | None:
    """Расхождение ГНСС с EKF и невязка EKF по одному логу, нативные отсчёты."""
    from pyulog import ULog  # noqa: PLC0415

    u = ULog(str(path))
    gps = [x for x in u.data_list if x.name == 'vehicle_gps_position']
    loc = [x for x in u.data_list
           if x.name == 'vehicle_local_position' and getattr(x, 'multi_id', 0) == 0]
    innov = [x for x in u.data_list
             if x.name == 'estimator_innovations' and getattr(x, 'multi_id', 0) == 0]
    if not gps or not loc:
        return None

    g = gps[0].data
    l = loc[0].data
    lat = np.asarray(g['lat'], dtype=float) * 1e-7
    lon = np.asarray(g['lon'], dtype=float) * 1e-7
    t = np.asarray(g['timestamp'], dtype=float) / 1e6
    ok = np.isfinite(lat) & np.isfinite(lon)
    lat, lon, t = lat[ok], lon[ok], t[ok]
    if len(t) < 2:
        return None

    tl = np.asarray(l['timestamp'], dtype=float) / 1e6
    xl = np.asarray(l['x'], dtype=float)
    yl = np.asarray(l['y'], dtype=float)
    ref_lat = float(l['ref_lat'][0])
    ref_lon = float(l['ref_lon'][0])
    if not (np.isfinite(ref_lat) and np.isfinite(ref_lon)):
        return None

    inside = (t >= tl[0]) & (t <= tl[-1])
    if inside.sum() < 2:
        return None
    t, lat, lon = t[inside], lat[inside], lon[inside]
    x = np.interp(t, tl, xl)
    y = np.interp(t, tl, yl)

    dn = (lat - ref_lat) * M_PER_DEG
    de = (lon - ref_lon) * M_PER_DEG * np.cos(np.radians(ref_lat))
    d = np.hypot(dn - x, de - y)
    d = d[np.isfinite(d)]
    if not len(d):
        return None

    out = {
        'dev_median': float(np.median(d)),
        'dev_p95': float(np.percentile(d, 95)),
        'dev_max': float(np.max(d)),
        'n': int(len(d)),
        'innov_median': np.nan,
    }

    if innov:
        h0 = np.asarray(innov[0].data['gps_hpos[0]'], dtype=float)
        h1 = np.asarray(innov[0].data['gps_hpos[1]'], dtype=float)
        norm = np.hypot(h0, h1)
        norm = norm[np.isfinite(norm)]
        if len(norm):
            out['innov_median'] = float(np.median(norm))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ulg', default=str(DEFAULT_ULG))
    ap.add_argument('--categories', default=str(DEFAULT_CATS))
    ap.add_argument('--out', default=str(DEFAULT_OUT))
    ap.add_argument('--offset-out', default=str(DEFAULT_OFFSET))
    args = ap.parse_args()

    cats = pd.read_csv(args.categories)
    cat_of = dict(zip(cats['log'], cats['cat']))

    rows = []
    skipped = []
    files = sorted(glob.glob(str(Path(args.ulg) / '**' / '*.ulg'), recursive=True))
    for f in files:
        log = Path(f).stem
        # имя файла в file_categories.csv это префикс до первой даты
        key = log.split('_202')[0] if '_202' in log else log
        cat = cat_of.get(key)
        if cat is None:
            for k, v in cat_of.items():
                if log.startswith(k):
                    cat, key = v, k
                    break
        if cat is None:
            # `test.ulg` и прочие файлы вне канонического списка 112 логов
            skipped.append(log)
            continue
        m = flight_metrics(Path(f))
        if m is None:
            skipped.append(log)
            continue
        m.update({'log': key, 'cat': cat})
        rows.append(m)

    d = pd.DataFrame(rows)[['log', 'cat', 'dev_median', 'dev_p95', 'dev_max',
                            'n', 'innov_median']]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    Path(args.offset_out).parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(args.offset_out, index=False)

    agg = (d.groupby('cat')
           .agg(flights=('log', 'count'),
                dev_p95=('dev_p95', 'median'),
                innov_median=('innov_median', 'median'))
           .reset_index())
    agg.to_csv(out / 'ekf_gps_innovation_by_folder.csv', index=False)
    d.to_csv(out / 'ekf_gps_innovation_by_flight.csv', index=False)

    with open(out / 'ekf_gps_innovation.json', 'w', encoding='utf-8') as fh:
        json.dump({'source': ('vehicle_gps_position против vehicle_local_position '
                              'и estimator_innovations, multi_id=0, нативные отсчёты'),
                   'flights': int(len(d)),
                   'skipped': skipped,
                   'by_folder': agg.round(4).to_dict(orient='records')},
                  fh, ensure_ascii=False, indent=1)

    print(agg.round(4).to_string(index=False))
    print(f'полётов: {len(d)}, пропущено: {len(skipped)}, записано: {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

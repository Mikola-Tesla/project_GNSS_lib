#!/usr/bin/env python3
"""
mydata_inspect.py -- осмотр своих логов с БПЛА перед прогоном конвейеров.

Что делает:
  * принимает файл, папку или маску (CSV, TSV, TXT, .ulg);
  * определяет кодировку и разделитель;
  * печатает схему: колонки, типы, пропуски, диапазоны;
  * находит колонку времени и оценивает частоту, находит разрывы;
  * ищет колонку метки и печатает распределение классов;
  * сверяет набор колонок с требованиями AV-GPS (HO-LLN) и топиками PX4 (uav_gnss_triage);
  * пишет JSON-отчёт для последующей автоматической сборки карты колонок.

Примеры:
  python scripts/mydata_inspect.py --in my_data/raw
  python scripts/mydata_inspect.py --in my_data/raw --out my_data/reports/inspect.json
  python scripts/mydata_inspect.py --in my_data/raw/flight_01.csv --head 5
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ENCODINGS = ('utf-8-sig', 'utf-8', 'cp1251', 'latin-1')
DELIMS = (',', ';', '\t', '|')

# Имена колонок AV-GPS, которые нужны HO-LLN (см. ho_lln/repo/configs/dataset.yaml).
AVGPS_REQUIRED = [
    'GPS Latitude', 'GPS Longitude', 'Velocity (m/s)', 'Heading (deg)',
    'Yaw (deg)', 'Yaw Rate (deg/s)', 'Steering Angle (deg)',
]
AVGPS_TIME = ['Run Time', 'Hobbs', 'Clock Date', 'Clock Time']
AVGPS_LABEL = 'Data Type'
AVGPS_OPTIONAL = [
    'Relative Altitude (m)', 'Altitude AMSL (m)', 'Roll (deg)', 'Pitch (deg)',
    'Longitudinal Position (m)', 'Lateral Position (m)', 'Vertical Position (m)',
    'Longitudinal Velocity (m/s)', 'Lateral Velocity (m/s)', 'Vertical Velocity (m/s)',
    'GPS HDOP', 'GPS VDOP', 'Satellite Count', 'Satellite Locks',
    'Throttle (%)', 'Distance To Home (m)', 'Travelled Distance (m)',
    'X-Track Error', 'Mission Index', 'Distance To GCS (m)',
    'Temperature (F)', 'Longitudinal Vibration', 'Lateral Vibration', 'Vertical Vibration',
]

# Топики PX4, которые читает sih_features.py.
PX4_TOPICS = {
    'sensor_gps': ['latitude_deg', 'longitude_deg', 'altitude_msl_m', 'vel_n_m_s', 'vel_e_m_s',
                   'vel_d_m_s', 'fix_type', 'satellites_used', 'eph', 'jamming_indicator'],
    'vehicle_air_data': ['baro_alt_meter'],
    'vehicle_local_position': ['x', 'y', 'z', 'vx', 'vy', 'vz'],
    'vehicle_attitude': ['q[0]', 'q[1]', 'q[2]', 'q[3]'],
    'sensor_combined': ['accelerometer_m_s2[0]', 'accelerometer_m_s2[1]',
                        'accelerometer_m_s2[2]', 'gyro_rad[0]'],
    'vehicle_magnetometer': ['magnetometer_ga[0]', 'magnetometer_ga[1]', 'magnetometer_ga[2]'],
    'estimator_innovations': ['gps_hpos[0]', 'gps_hpos[1]', 'gps_vpos'],
}

TIME_HINTS = ('time', 'timestamp', 'utc', 'clock', 't_', 'date', 'hobbs', 'runtime')
LABEL_HINTS = ('data type', 'label', 'attack', 'spoof', 'class', 'target', 'anomaly', 'fault')


# --------------------------------------------------------------- чтение
def sniff_text(path: Path) -> tuple[str, str, str]:
    """Возвращает (encoding, delimiter, первые 4 КБ как текст)."""
    raw = path.read_bytes()[:65536]
    text, enc_used = None, None
    for enc in ENCODINGS:
        try:
            text = raw.decode(enc)
            enc_used = enc
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        text, enc_used = raw.decode('latin-1', errors='replace'), 'latin-1'

    sample = text[:8192]
    best, best_score = ',', -1
    for d in DELIMS:
        rows = list(csv.reader(io.StringIO(sample), delimiter=d))
        if not rows:
            continue
        widths = [len(r) for r in rows[:50]]
        if not widths:
            continue
        mode = max(set(widths), key=widths.count)
        score = mode * widths.count(mode)
        if mode > 1 and score > best_score:
            best, best_score = d, score
    return enc_used, best, text


def read_table(path: Path) -> tuple[pd.DataFrame, dict]:
    enc, delim, text = sniff_text(path)
    first = text.splitlines()[0] if text.splitlines() else ''
    has_header = any(c.isalpha() for c in first)
    kwargs = dict(encoding=enc, sep=delim, header=0 if has_header else None, on_bad_lines='skip')
    try:
        # быстрый C-парсер: на больших логах разница в разы
        df = pd.read_csv(path, engine='c', **kwargs)
    except (ValueError, TypeError, pd.errors.ParserError):
        df = pd.read_csv(path, engine='python', **kwargs)
    if not has_header:
        df.columns = [f'col{i}' for i in range(df.shape[1])]
    meta = {'encoding': enc, 'delimiter': delim, 'has_header': has_header,
            'rows': int(len(df)), 'cols': int(df.shape[1])}
    return df, meta


def read_ulog(path: Path) -> tuple[pd.DataFrame, dict]:
    from pyulog import ULog
    u = ULog(str(path))
    frames = {}
    for d in u.data_list:
        frames[d.name] = pd.DataFrame(d.data)
    meta = {'format': 'ulog', 'topics': sorted(frames), 'rows': int(sum(len(f) for f in frames.values())),
            'cols': int(sum(len(f.columns) for f in frames.values())),
            'duration_s': float(max((f['timestamp'].iloc[-1] - f['timestamp'].iloc[0]) / 1e6
                                    for f in frames.values() if len(f) > 1)) if frames else 0.0}
    flat = pd.DataFrame()
    if 'sensor_gps' in frames:
        g = frames['sensor_gps']
        flat = pd.DataFrame({'timestamp': g['timestamp']})
        for c in g.columns:
            if c != 'timestamp':
                flat[c] = g[c]
    return flat, meta


# --------------------------------------------------------------- анализ
def _time_seconds(series: pd.Series) -> np.ndarray | None:
    """Числовое время или дата-время -> секунды. None, если разобрать не удалось."""
    v = pd.to_numeric(series, errors='coerce')
    if len(v) and float(v.notna().mean()) >= 0.5:
        arr = v.to_numpy(dtype=float)
        return arr
    txt = series.astype(str).str.strip()
    for kw in ({'format': 'mixed'}, {}):
        try:
            dt = pd.to_datetime(txt, errors='coerce', **kw)
            break
        except (ValueError, TypeError):
            dt = None
    if dt is None or dt.notna().mean() < 0.9:
        return None
    return (dt - dt.min()).dt.total_seconds().to_numpy(dtype=float)


def find_time_column(df: pd.DataFrame) -> str | None:
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    for c in df.columns:
        low = str(c).lower()
        if any(h in low for h in TIME_HINTS) and c in numeric:
            return c
    # колонка с датой-временем в виде текста
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]):
            continue
        low = str(c).lower()
        if not any(h in low for h in TIME_HINTS):
            continue
        sec = _time_seconds(df[c].head(500))
        if sec is not None and np.all(np.diff(sec) >= 0):
            return c
    # монотонная числовая колонка с постоянным шагом
    # (координаты и расстояния исключаем: они тоже монотонны, но временем не являются)
    skip = ('lat', 'lon', 'lng', 'alt', 'height', 'distance', 'dist', 'pos', 'utm', 'wp')
    for c in numeric:
        low = str(c).lower()
        if any(k in low for k in skip):
            continue
        s = df[c].to_numpy(dtype=float)
        if len(s) > 10 and np.all(np.diff(s) >= 0) and np.nanstd(np.diff(s)) < 1e-9 + abs(np.nanmean(np.diff(s))) * 0.05:
            return c
    return None


def find_label_column(df: pd.DataFrame) -> str | None:
    """Колонка метки: точное `label` в приоритете над прочими подсказками.

    В логах PX4 рядом лежат и текстовая `attack_status`, и числовая `label`.
    Текстовая не подходит: конвертер меток уже перевёл её в 0/1, а `build_label`
    сопоставляет значения по списку и не знает строк вроде GPS_SPOOFING.
    """
    for c in df.columns:
        if normalize(c) == 'label':
            return c
    for c in df.columns:
        low = str(c).lower()
        if any(h in low for h in LABEL_HINTS):
            nun = df[c].nunique(dropna=True)
            if 1 < nun <= 20:
                return c
    return None


def column_profile(df: pd.DataFrame) -> list[dict]:
    out = []
    for c in df.columns:
        s = df[c]
        item = {'column': str(c), 'dtype': str(s.dtype),
                'n_nan': int(s.isna().sum()), 'n_unique': int(s.nunique(dropna=True))}
        if pd.api.types.is_numeric_dtype(s):
            v = s.to_numpy(dtype=float)
            finite = v[np.isfinite(v)]
            if finite.size:
                item.update({'min': float(np.min(finite)), 'max': float(np.max(finite)),
                             'mean': float(np.mean(finite)),
                             'p01': float(np.percentile(finite, 1)),
                             'p99': float(np.percentile(finite, 99))})
        else:
            vc = s.astype(str).value_counts().head(5)
            item['top'] = {str(k): int(v) for k, v in vc.items()}
        out.append(item)
    return out


def guess_unit(tcol: str, values: np.ndarray, step: float) -> str:
    """Определяет единицу времени: s, ms, us, ns."""
    low = str(tcol).lower()
    if any(h in low for h in ('_ms', 'msec', 'milli', 'ms_')):
        return 'ms'
    if any(h in low for h in ('_us', 'usec', 'micro', 'us_')):
        return 'us'
    if any(h in low for h in ('_ns', 'nsec', 'nano')):
        return 'ns'
    finite = values[np.isfinite(values)]
    if finite.size:
        mag = float(np.nanmax(np.abs(finite)))
        if mag > 1e17:
            return 'ns'
        if mag > 1e14:
            return 'us'
        if mag > 1e11:              # эпоха Unix в миллисекундах
            return 'ms'
    if step >= 10:                  # шаг 10 и больше при полётных логах это миллисекунды
        return 'ms'
    if step >= 5:
        return 'ms'
    return 's'


def timing(df: pd.DataFrame, tcol: str | None) -> dict:
    if tcol is None:
        return {'time_column': None}
    t = _time_seconds(df[tcol])
    if t is None:
        return {'time_column': tcol, 'note': 'время не разобрано'}
    if len(t) < 3:
        return {'time_column': tcol, 'note': 'too few rows'}
    dt = np.diff(t)
    dt = dt[np.isfinite(dt)]
    med = float(np.median(dt))
    if med == 0:
        return {'time_column': tcol, 'note': 'zero median step'}
    if pd.api.types.is_numeric_dtype(df[tcol]):
        unit = guess_unit(tcol, t, med)
        scale = {'s': 1.0, 'ms': 1e-3, 'us': 1e-6, 'ns': 1e-9}[unit]
    else:
        unit, scale = 'datetime', 1.0
    med_s = med * scale
    gaps = np.where(dt * scale > max(3 * med_s, 1.0))[0]
    return {
        'time_column': tcol,
        'unit': unit,
        'median_step_s': round(med_s, 6),
        'rate_hz': round(1.0 / med_s, 3) if med_s > 0 else None,
        'duration_s': round(float((t[-1] - t[0]) * scale), 2),
        'n_gaps': int(gaps.size),
        'gap_positions': [int(i) for i in gaps[:10]],
        'max_gap_s': round(float(np.max(dt) * scale), 3) if dt.size else None,
        'monotonic': bool(np.all(dt >= 0)),
    }


def normalize(name: str) -> str:
    return ''.join(ch for ch in str(name).lower() if ch.isalnum())


def match_columns(df: pd.DataFrame, wanted: list[str]) -> dict:
    index = {normalize(c): str(c) for c in df.columns}
    found, missing = {}, []
    for w in wanted:
        key = normalize(w)
        if key in index:
            found[w] = index[key]
            continue
        # частичное совпадение по вхождению
        hits = [str(c) for k, c in index.items() if key and (key in k or k in key)]
        if len(hits) == 1:
            found[w] = hits[0]
        else:
            missing.append(w)
    return {'found': found, 'missing': missing}


def check_requirements(df: pd.DataFrame) -> dict:
    return {
        'avgps_required': match_columns(df, AVGPS_REQUIRED),
        'avgps_time': match_columns(df, AVGPS_TIME),
        'avgps_label': match_columns(df, [AVGPS_LABEL]),
        'avgps_optional': match_columns(df, AVGPS_OPTIONAL),
        'px4_fields': match_columns(df, sorted({f for v in PX4_TOPICS.values() for f in v})),
    }


def inspect_file(path: Path, head: int = 0) -> dict:
    if path.suffix.lower() == '.ulg':
        df, meta = read_ulog(path)
    else:
        df, meta = read_table(path)

    tcol = find_time_column(df)
    lcol = find_label_column(df)

    rep = {'file': str(path), 'size_mb': round(path.stat().st_size / 1e6, 2),
           'meta': meta, 'time': timing(df, tcol), 'label_column': lcol}

    if lcol is not None:
        vc = df[lcol].astype(str).value_counts()
        rep['label_counts'] = {str(k): int(v) for k, v in vc.head(20).items()}

    rep['columns'] = column_profile(df)
    rep['requirements'] = check_requirements(df)
    rep['candidates'] = candidate_columns(df, AVGPS_REQUIRED)

    if head:
        rep['head'] = df.head(head).astype(str).to_dict(orient='records')
    return rep


SYNONYMS = {
    'GPS Latitude': ['lat', 'latitude'],
    'GPS Longitude': ['lon', 'lng', 'longitude'],
    'Velocity (m/s)': ['speed', 'vel', 'gs', 'groundspeed'],
    'Heading (deg)': ['heading', 'course', 'track', 'yaw'],
    'Yaw (deg)': ['yaw', 'heading', 'course'],
    'Relative Altitude (m)': ['alt', 'altitude', 'height', 'baro'],
    'Satellite Count': ['sat', 'sats', 'nsv', 'numsat'],
    'GPS HDOP': ['hdop', 'eph', 'acc'],
    'Roll (deg)': ['roll'],
    'Pitch (deg)': ['pitch'],
}


def candidate_columns(df: pd.DataFrame, wanted: list[str]) -> dict[str, list[str]]:
    """Подсказки для карты: какие колонки похожи на нужное поле по синонимам."""
    out = {}
    for w in wanted:
        keys = SYNONYMS.get(w)
        if not keys:
            continue
        hits = []
        for c in df.columns:
            low = str(c).lower()
            if any(k in low for k in keys):
                hits.append(str(c))
        if hits:
            out[w] = hits[:6]
    return out


def print_report(rep: dict) -> None:
    print(f"\n=== {Path(rep['file']).name} ({rep['size_mb']} MB)")
    m = rep['meta']
    if m.get('format') == 'ulog':
        print(f"  ULog, топиков {len(m['topics'])}, длительность {m.get('duration_s', 0):.0f} с")
        print(f"  топики: {', '.join(m['topics'][:12])}")
    else:
        print(f"  кодировка {m['encoding']}, разделитель {m['delimiter']!r}, "
              f"строк {m['rows']}, колонок {m['cols']}, заголовок {m['has_header']}")

    t = rep['time']
    if t.get('time_column'):
        print(f"  время: {t['time_column']} ({t.get('unit', '?')}), шаг {t['median_step_s']} с "
              f"({t['rate_hz']} Гц), длительность {t['duration_s']} с, "
              f"разрывов {t['n_gaps']}, монотонно {t['monotonic']}")
    else:
        print("  время: колонка не найдена")

    if rep.get('label_column'):
        print(f"  метка: {rep['label_column']}, распределение {rep['label_counts']}")
    else:
        print("  метка: не найдена (окна получат window_label = unlabelled)")

    r = rep['requirements']
    req = r['avgps_required']
    print(f"  AV-GPS обязательные: найдено {len(req['found'])}/{len(req['found']) + len(req['missing'])}")
    if req['missing']:
        print(f"    нет: {', '.join(req['missing'])}")
        soft = [c for c in req['missing'] if c in ('Yaw Rate (deg/s)', 'Steering Angle (deg)')]
        if soft:
            print(f"    из них достраивается конвертером: {', '.join(soft)}")
    opt = r['avgps_optional']
    print(f"  AV-GPS дополнительные: найдено {len(opt['found'])}/{len(opt['found']) + len(opt['missing'])}")
    px = r['px4_fields']
    print(f"  поля PX4: найдено {len(px['found'])}/{len(px['found']) + len(px['missing'])}")

    cand = rep.get('candidates') or {}
    if cand:
        print('  подсказки для карты колонок:')
        for canon, cols in cand.items():
            print(f"    {canon} <- {', '.join(cols)}")


def collect(path: Path) -> list[Path]:
    """Список файлов без дублей (на Windows glob не различает регистр)."""
    if path.is_dir():
        seen, out = set(), []
        for pat in ('*.csv', '*.tsv', '*.txt', '*.ulg'):
            for f in sorted(path.glob(pat)):
                key = str(f.resolve()).lower()
                if key in seen:
                    continue
                seen.add(key)
                out.append(f)
        return out
    return [path]


def _fmt_range(mn, mx) -> str:
    """Диапазон с точностью по ширине: у координат ширина мала, нужны знаки после запятой."""
    if mn is None or mx is None:
        return ''
    if not np.isfinite(mn) or not np.isfinite(mx):
        return ''
    width = abs(float(mx) - float(mn))
    if width == 0:
        return f'{float(mn):.6g}'
    dec = int(np.clip(3 - np.floor(np.log10(width)), 0, 8))
    return f'{float(mn):.{dec}f} .. {float(mx):.{dec}f}'


def print_column_table(rep: dict) -> None:
    """Печатает колонки с диапазонами: помогает проверить карту глазами.

    Пустое соответствие лучше неверного, поэтому перед конвертацией полезно
    убедиться, что `alt` это метры высоты, а не счётчик, и что `speed` не в км/ч.
    """
    cols = rep.get('columns') or []
    if not cols:
        return
    rows = []
    for c in cols:
        name = str(c.get('column'))
        rng = _fmt_range(c.get('min'), c.get('max'))
        rows.append((name[:34], str(c.get('dtype'))[:10], str(c.get('n_nan', '')),
                     rng[:26], str(c.get('n_unique', ''))))
    w0 = max(len('колонка'), max(len(r[0]) for r in rows))
    w1 = max(len('тип'), max(len(r[1]) for r in rows))
    w3 = max(len('диапазон'), max(len(r[3]) for r in rows))
    print(f'\n  {"колонка":<{w0}}  {"тип":<{w1}}  {"nan":>6}  {"диапазон":<{w3}}  уникальных')
    for r in rows:
        print(f'  {r[0]:<{w0}}  {r[1]:<{w1}}  {r[2]:>6}  {r[3]:<{w3}}  {r[4]}')


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--in', dest='inp', required=True, help='файл, папка или маска')
    ap.add_argument('--out', default=None, help='куда записать JSON-отчёт')
    ap.add_argument('--head', type=int, default=0, help='сколько первых строк включить в отчёт')
    ap.add_argument('--quiet', action='store_true', help='только JSON, без печати')
    ap.add_argument('--columns', action='store_true',
                    help='напечатать таблицу колонок с диапазонами: по ним видно, та ли это колонка')
    args = ap.parse_args()

    files = collect(Path(args.inp))
    if not files:
        print(f'нет файлов по пути {args.inp}', file=sys.stderr)
        return 1

    reports = []
    for f in files:
        try:
            rep = inspect_file(f, head=args.head)
        except Exception as e:                      # noqa: BLE001 - отчёт важнее падения
            rep = {'file': str(f), 'error': f'{type(e).__name__}: {e}'}
        reports.append(rep)
        if not args.quiet:
            if 'error' in rep:
                print(f"\n=== {f.name}: ОШИБКА {rep['error']}")
            else:
                print_report(rep)
                if args.columns:
                    print_column_table(rep)

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = reports[0] if len(reports) == 1 else {'files': reports}
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'\nотчёт записан: {out}')

    ok = sum(1 for r in reports if 'error' not in r)
    print(f'\nвсего файлов {len(reports)}, разобрано {ok}')
    return 0 if ok else 2


if __name__ == '__main__':
    raise SystemExit(main())

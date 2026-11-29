#!/usr/bin/env python3
"""
mydata_to_avgps.py -- перевод своих CSV с БПЛА в формат AV-GPS (вход HO-LLN).

Формат AV-GPS, который ждёт ho_lln/repo:
  * колонка метки "Data Type" (0 норма, 1 атака);
  * время в виде "Run Time" (H:MM:SS), "Hobbs" (секунды), "Clock Date" + "Clock Time";
  * координаты "GPS Latitude" / "GPS Longitude";
  * движение "Velocity (m/s)" и хотя бы одна из "Heading (deg)" / "Yaw (deg)";
  * остальные 40 признаков по возможности (без них часть диагностик пустая).

Карта колонок берётся из JSON (см. scripts/avgps_map.example.json). Чего нет в
карте, то восстанавливается из имеющегося (время из timestamp, курс из
скорости, продольная и поперечная скорость из скорости и курса) или остаётся пустым.

Примеры:
  python scripts/mydata_to_avgps.py --in my_data/raw --map my_data/mapped/avgps_map.json --out my_data/mapped --dry-run
  python scripts/mydata_to_avgps.py --in my_data/raw --map my_data/mapped/avgps_map.json --out my_data/mapped
  python scripts/mydata_to_avgps.py --in my_data/raw --map my_data/mapped/avgps_map.json --out ho_lln/repo/data/raw --layout avgps4
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mydata_inspect import read_table, collect   # noqa: E402

CANON = [
    'Roll (deg)', 'Pitch (deg)', 'Heading (deg)', 'Yaw (deg)', 'Yaw Rate (deg/s)',
    'Velocity (m/s)', 'Steering Angle (deg)', 'Relative Altitude (m)', 'Altitude AMSL (m)',
    'X-Track Error', 'Travelled Distance (m)', 'Run Time', 'Distance To Home (m)',
    'Mission Index', 'Throttle (%)', 'Hobbs', 'Clock Time', 'Clock Date',
    'GPS Latitude', 'GPS Longitude', 'GPS HDOP', 'GPS VDOP', 'Satellite Count',
    'Satellite Locks', 'Longitudinal Position (m)', 'Lateral Position (m)', 'Vertical Position (m)',
    'Longitudinal Velocity (m/s)', 'Lateral Velocity (m/s)', 'Vertical Velocity (m/s)',
    'Temperature (F)', 'Longitudinal Vibration', 'Lateral Vibration', 'Vertical Vibration',
    'Data Type',
]

AVGPS4 = {
    'dataset1': 'AV-GPS-Dataset-1.csv',
    'dataset2': 'AV-GPS-Dataset-2.csv',
    'dataset3': 'AV-GPS-Dataset-3.csv',
    'dataset1_normal': 'AV-GPS-Dataset-1-Normal-Data.csv',
}


# --------------------------------------------------------------- время
def to_seconds(series: pd.Series, unit: str) -> np.ndarray:
    """Приводит колонку времени к секундам.

    Числовые колонки делятся по масштабу (s, ms, us, ns). Строковые разбираются как
    дата-время (unit = iso) или как H:MM:SS (unit = hhmmss). При unit = auto режим
    выбирается по содержимому: если числа разбираются меньше чем в половине строк,
    колонка считается текстовой.
    """
    v = pd.to_numeric(series, errors='coerce')
    numeric_frac = float(v.notna().mean()) if len(v) else 0.0
    if unit in ('iso', 'hhmmss') or (unit == 'auto' and numeric_frac < 0.5):
        txt = series.astype(str).str.strip()
        if unit == 'hhmmss':
            td = pd.to_timedelta(txt, errors='coerce')
            return td.dt.total_seconds().to_numpy(dtype=float)
        dt = None
        for kw in ({'format': 'mixed'}, {}):
            try:
                dt = pd.to_datetime(txt, errors='coerce', **kw)
                break
            except (ValueError, TypeError):
                continue
        if dt is None or dt.notna().sum() < 2:
            return np.full(len(series), np.nan)
        return (dt - dt.min()).dt.total_seconds().to_numpy(dtype=float)

    arr = v.to_numpy(dtype=float)
    if unit == 'auto':
        finite = arr[np.isfinite(arr)]
        if finite.size < 2:
            return arr
        step = float(np.nanmedian(np.diff(finite[:min(len(finite), 5000)])))
        if step <= 0:
            return arr
        mag = float(np.nanmax(np.abs(finite)))
        if mag > 1e17:
            unit = 'ns'
        elif mag > 1e14:
            unit = 'us'
        elif mag > 1e11:            # эпоха Unix в миллисекундах
            unit = 'ms'
        elif step >= 5:             # полётные логи с таким шагом это миллисекунды
            unit = 'ms'
        else:
            unit = 's'
    scale = {'s': 1.0, 'ms': 1e-3, 'us': 1e-6, 'ns': 1e-9}.get(unit, 1.0)
    return arr * scale


def build_time_columns(df: pd.DataFrame, tcol: str | None, unit: str,
                       day_offset: int = 0) -> tuple[dict, np.ndarray | None]:
    """Возвращает (колонки времени AV-GPS, секунды от начала полёта).

    Доли секунды обязательны: HO-LLN берёт delta_t из Clock Time, а на частоте
    выше 1 Гц целые секунды дают нулевой шаг и почти все переходы становятся
    невалидными. Поэтому Clock Time и Run Time пишутся с тремя знаками.
    day_offset сдвигает дату для каждого следующего полёта, чтобы при склейке
    нескольких файлов часы не шли назад.
    """
    if tcol is None or tcol not in df.columns:
        return {}, None
    sec = to_seconds(df[tcol], unit)
    sec = sec - np.nanmin(sec[np.isfinite(sec)]) if np.isfinite(sec).any() else sec

    run_time, clock_time = [], []
    for s in sec:
        if not np.isfinite(s):
            run_time.append('')
            clock_time.append('')
            continue
        whole = int(np.floor(s))
        frac = float(s) - whole
        h, rem = divmod(whole, 3600)
        m, ss = divmod(rem, 60)
        tail = f'.{int(round(frac * 1000)):03d}' if frac > 0 else ''
        run_time.append(f'{h}:{m:02d}:{ss:02d}{tail}')
        clock_time.append(f'{h:02d}:{m:02d}:{ss:02d}{tail}')

    base = pd.Timestamp('2024-01-01') + pd.Timedelta(days=int(day_offset))
    clock_date = [(base + pd.Timedelta(seconds=float(s))).strftime('%m/%d/%Y')
                  if np.isfinite(s) else '' for s in sec]
    return {'Run Time': run_time, 'Hobbs': sec, 'Clock Time': clock_time,
            'Clock Date': clock_date}, sec


# --------------------------------------------------------------- метки
def build_label(df: pd.DataFrame, spec: dict) -> tuple[np.ndarray, bool]:
    col = spec.get('column')
    if not col or col not in df.columns:
        return np.zeros(len(df), dtype=int), False
    raw = df[col]
    attack = {str(v).strip().lower() for v in spec.get('attack_values', [1, 'attack', 'spoof'])}
    normal = {str(v).strip().lower() for v in spec.get('normal_values', [0, 'normal', 'nominal'])}
    out = []
    for v in raw.astype(str).str.strip().str.lower():
        if v in attack:
            out.append(1)
        elif v in normal:
            out.append(0)
        else:
            out.append(np.nan)
    arr = np.array(out, dtype=float)
    # числовые значения вне списков трактуем как есть
    num = pd.to_numeric(raw, errors='coerce').to_numpy(dtype=float)
    arr = np.where(np.isnan(arr), num, arr)
    return np.nan_to_num(arr, nan=0.0).astype(int), True


# --------------------------------------------------------------- производные
# та же константа, что в sih_features.py и mydata_to_windows.py: метров в градусе
EARTH_DEG_M = 111320.0


def _smooth_centered(values: np.ndarray, window: int) -> np.ndarray:
    """Центрированное скользящее среднее: гасит шум координат перед разностью.

    Позиция ГНСС шумит на метр и больше, а шаг между отсчётами доли секунды, поэтому
    скорость по сырым разностям выходит в разы больше реальной. Среднее по окну
    примерно в секунду уменьшает шум в корень из числа отсчётов.
    """
    if window <= 1:
        return values
    s = pd.Series(values, dtype=float)
    return s.rolling(window, min_periods=1, center=True).mean().to_numpy(dtype=float)


def derive_speed_from_positions(out: pd.DataFrame) -> bool:
    """Скорость из смещения координат, если в логе нет колонки скорости.

    Многие выгрузки PX4 содержат только координаты и ориентацию: скорость лежит в
    другом топике и в CSV не попадает. Без `Velocity (m/s)` конвейер падает, поэтому
    считаем путевую скорость по координатам (центральная разность по сглаженным
    координатам). Это то же движение, которое видит приёмник: при спуфинге оно и
    должно искажаться.
    """
    if 'Velocity (m/s)' in out.columns:
        have = pd.to_numeric(out['Velocity (m/s)'], errors='coerce')
        if have.notna().mean() > 0.5:
            return False
    if 'GPS Latitude' not in out.columns or 'GPS Longitude' not in out.columns:
        return False
    if 'Hobbs' not in out.columns:
        return False
    lat = pd.to_numeric(out['GPS Latitude'], errors='coerce').to_numpy(dtype=float)
    lon = pd.to_numeric(out['GPS Longitude'], errors='coerce').to_numpy(dtype=float)
    t = pd.to_numeric(out['Hobbs'], errors='coerce').to_numpy(dtype=float)
    if len(t) < 3:
        return False
    dt = np.diff(t)
    good_dt = dt[np.isfinite(dt) & (dt > 0)]
    if good_dt.size == 0:
        return False
    # окно сглаживания около секунды, но не больше девяти отсчётов
    window = int(round(1.0 / float(np.median(good_dt))))
    window = max(1, min(window, 9))
    lat_s, lon_s = _smooth_centered(lat, window), _smooth_centered(lon, window)
    # приращения в градусах, множитель 111320 м на градус; косинус широты требует радиан
    dn = np.diff(lat_s) * EARTH_DEG_M
    de = np.diff(lon_s) * EARTH_DEG_M * np.cos(np.radians(lat_s[:-1]))
    step = np.hypot(dn, de)
    with np.errstate(divide='ignore', invalid='ignore'):
        seg = np.where(dt > 0, step / dt, np.nan)
    speed = np.full(len(t), np.nan)
    if len(seg) >= 2:
        speed[1:-1] = 0.5 * (seg[:-1] + seg[1:])
    speed[0], speed[-1] = seg[0], seg[-1]
    out['Velocity (m/s)'] = speed
    return True


def derive_heading_from_motion(out: pd.DataFrame) -> bool:
    """Курс из направления движения, если в логе нет ни Heading, ни Yaw."""
    if 'Heading (deg)' in out.columns or 'Yaw (deg)' in out.columns:
        return False
    if 'GPS Latitude' not in out.columns or 'GPS Longitude' not in out.columns:
        return False
    lat = pd.to_numeric(out['GPS Latitude'], errors='coerce').to_numpy(dtype=float)
    lon = pd.to_numeric(out['GPS Longitude'], errors='coerce').to_numpy(dtype=float)
    if len(lat) < 3:
        return False
    dn = np.diff(lat) * EARTH_DEG_M
    de = np.diff(lon) * EARTH_DEG_M * np.cos(np.radians(lat[:-1]))
    bearing = np.degrees(np.arctan2(de, dn)) % 360.0
    head = np.full(len(lat), np.nan)
    head[1:-1] = 0.5 * (bearing[:-1] + bearing[1:])
    head[0], head[-1] = bearing[0], bearing[-1]
    out['Heading (deg)'] = head
    return True


def derive_motion(out: pd.DataFrame) -> None:
    """Достраивает курс, продольную и поперечную скорость, скорость рыскания."""
    if 'Velocity (m/s)' not in out.columns:
        return
    speed = pd.to_numeric(out['Velocity (m/s)'], errors='coerce')
    if 'Heading (deg)' not in out.columns and 'Yaw (deg)' in out.columns:
        out['Heading (deg)'] = pd.to_numeric(out['Yaw (deg)'], errors='coerce') % 360.0
    if 'Heading (deg)' in out.columns:
        head = np.radians(pd.to_numeric(out['Heading (deg)'], errors='coerce').to_numpy(dtype=float))
        # проекция путевой скорости на оси корпуса: угол между курсом и рысканием
        rel = head
        if 'Yaw (deg)' in out.columns:
            yaw = np.radians(pd.to_numeric(out['Yaw (deg)'], errors='coerce').to_numpy(dtype=float))
            rel = head - yaw
        if 'Longitudinal Velocity (m/s)' not in out.columns:
            out['Longitudinal Velocity (m/s)'] = speed.to_numpy(dtype=float) * np.cos(rel)
        if 'Lateral Velocity (m/s)' not in out.columns:
            out['Lateral Velocity (m/s)'] = speed.to_numpy(dtype=float) * np.sin(rel)
    derive_yaw_rate(out)


def derive_yaw_rate(out: pd.DataFrame) -> None:
    """Скорость рыскания из разности курса (обратная разность, без заглядывания вперёд).

    Колонка нужна конвейеру HO-LLN по факту наличия (шаг 6 проверяет только
    присутствие), но посчитать её из курса физически корректно, поэтому считаем.
    """
    if 'Yaw Rate (deg/s)' in out.columns:
        return
    src = 'Heading (deg)' if 'Heading (deg)' in out.columns else ('Yaw (deg)' if 'Yaw (deg)' in out.columns else None)
    if src is None or 'Hobbs' not in out.columns:
        return
    yaw = pd.to_numeric(out[src], errors='coerce').to_numpy(dtype=float)
    t = pd.to_numeric(out['Hobbs'], errors='coerce').to_numpy(dtype=float)
    rate = np.full(len(yaw), np.nan)
    if len(yaw) > 1:
        dyaw = np.diff(yaw)
        dyaw = (dyaw + 180.0) % 360.0 - 180.0          # переход через 0/360
        dt = np.diff(t)
        with np.errstate(divide='ignore', invalid='ignore'):
            step = np.where(dt > 0, dyaw / dt, np.nan)
        rate[1:] = step
    out['Yaw Rate (deg/s)'] = rate
    if 'Steering Angle (deg)' not in out.columns:
        # у БПЛА нет рулевого угла: колонка нужна конвейеру, значения отсутствуют
        out['Steering Angle (deg)'] = np.nan


def derive_altitude(out: pd.DataFrame) -> None:
    """Заглушка: высоту берём как есть из карты, досчитывать нечего."""
    return

# --------------------------------------------------------------- сборка
def convert_one(path: Path, cfg: dict, tcol_override: str | None,
                day_offset: int = 0) -> tuple[pd.DataFrame, dict]:
    df, meta = read_table(path)
    out = pd.DataFrame(index=df.index)
    info = {'file': path.name, 'rows': int(len(df)), 'mapped': {}, 'missing': [], 'derived': []}

    tcol = tcol_override or (cfg.get('time') or {}).get('column')
    if not tcol or tcol not in df.columns:
        from mydata_inspect import find_time_column   # noqa: PLC0415 - избегаем цикла на импорте
        auto = find_time_column(df)
        if auto:
            tcol = auto
            info['derived'].append(f'колонка времени определена автоматически: {auto}')
    unit = (cfg.get('time') or {}).get('unit', 'auto')
    tcols, sec = build_time_columns(df, tcol, unit, day_offset=day_offset)
    if tcols:
        for k, v in tcols.items():
            out[k] = v
        info['derived'].append(f'время из {tcol}')
        finite = sec[np.isfinite(sec)] if sec is not None else np.array([])
        info['time_backsteps'] = int(np.sum(np.diff(finite) < 0)) if finite.size > 1 else 0
        info['duration_s'] = round(float(finite[-1] - finite[0]), 2) if finite.size > 1 else 0.0
    else:
        info['missing'].extend(['Run Time', 'Hobbs', 'Clock Date', 'Clock Time'])

    for canon, src in (cfg.get('columns') or {}).items():
        if not src or src not in df.columns:
            if src:
                info['missing'].append(f'{canon} (нет колонки {src})')
            continue
        scale = float((cfg.get('units') or {}).get(canon, 1.0))
        vals = pd.to_numeric(df[src], errors='coerce') * scale
        out[canon] = vals
        info['mapped'][canon] = src

    # флаги качества фикса
    gq = cfg.get('gps_quality') or {}
    # спутники и HDOP часто описаны только в gps_quality: дублируем их в AV-GPS колонки
    for canon, key in (('Satellite Count', 'satellites_column'), ('GPS HDOP', 'hdop_column')):
        src = gq.get(key)
        if canon not in out.columns and src in df.columns:
            out[canon] = pd.to_numeric(df[src], errors='coerce')
            info['derived'].append(f'{canon} из {src}')
    valid = np.ones(len(df), dtype=bool)
    if gq.get('fix_column') in df.columns:
        valid &= pd.to_numeric(df[gq['fix_column']], errors='coerce').fillna(0) >= float(gq.get('fix_min', 3))
    if gq.get('satellites_column') in df.columns:
        valid &= pd.to_numeric(df[gq['satellites_column']], errors='coerce').fillna(0) >= float(gq.get('satellites_min', 5))
    if gq.get('hdop_column') in df.columns:
        hd = pd.to_numeric(df[gq['hdop_column']], errors='coerce')
        valid &= ~(hd > float(gq.get('hdop_max', 5.0)))
    info['valid_fix_frac'] = round(float(valid.mean()), 4) if len(valid) else None
    # при отсутствии фикса координаты не трогаем (как в AV-GPS), но помечаем долю
    info['gps_bad_rows'] = int((~valid).sum())

    if derive_speed_from_positions(out):
        info['derived'].append('Velocity (m/s) из смещения координат')
        info['speed_from_positions'] = True
    if derive_heading_from_motion(out):
        info['derived'].append('Heading (deg) из направления движения')
    before = set(out.columns)
    derive_motion(out)
    derive_altitude(out)
    info['derived'].extend(sorted(set(out.columns) - before))

    label, has_label = build_label(df, cfg.get('label') or {})
    out['Data Type'] = label
    info['has_label'] = has_label
    info['attack_frac'] = round(float(label.mean()), 4) if len(label) else None

    # порядок колонок: канонический, затем всё нестандартное
    ordered = [c for c in CANON if c in out.columns]
    extra = [c for c in out.columns if c not in ordered]
    out = out[ordered + extra]

    missing_core = [c for c in ('GPS Latitude', 'GPS Longitude', 'Velocity (m/s)') if c not in out.columns]
    if missing_core:
        raise KeyError(f'{path.name}: нет обязательных колонок {missing_core}. Проверьте карту.')
    if 'Heading (deg)' not in out.columns and 'Yaw (deg)' not in out.columns:
        raise KeyError(f'{path.name}: нет ни "Heading (deg)", ни "Yaw (deg)".')

    info['columns_out'] = int(out.shape[1])
    return out, info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--in', dest='inp', required=True, help='файл или папка с CSV')
    ap.add_argument('--map', dest='mapfile', required=True, help='JSON-карта колонок')
    ap.add_argument('--out', required=True, help='папка результата')
    ap.add_argument('--time-column', default=None, help='переопределить колонку времени')
    ap.add_argument('--layout', choices=['per-file', 'avgps4', 'external'], default='per-file',
                    help='per-file: <имя>_avgps.csv на каждый полёт; '
                         'avgps4: все четыре файла AV-GPS заполняются нашими данными '
                         '(самодостаточный прогон без обучения на данных автора); '
                         'external: только AV-GPS-Dataset-2.csv (наши данные как внешний тест HO-LLN)')
    ap.add_argument('--dry-run', action='store_true', help='только проверить карту, ничего не писать')
    args = ap.parse_args()

    cfg = json.loads(Path(args.mapfile).read_text(encoding='utf-8'))
    files = collect(Path(args.inp))
    if not files:
        print(f'нет CSV по пути {args.inp}', file=sys.stderr)
        return 1

    outdir = Path(args.out)
    infos, frames = [], []
    for idx, f in enumerate(files):
        try:
            df, info = convert_one(f, cfg, args.time_column, day_offset=idx)
        except Exception as e:                          # noqa: BLE001
            print(f'\n[{f.name}] ОШИБКА: {type(e).__name__}: {e}')
            infos.append({'file': f.name, 'error': str(e)})
            continue
        infos.append(info)
        frames.append((f.stem, df))
        print(f'\n[{f.name}] строк {info["rows"]}, колонок {info["columns_out"]}, '
              f'метка {"есть" if info["has_label"] else "нет"}, '
              f'доля атаки {info["attack_frac"]}, валидный фикс {info["valid_fix_frac"]}, '
              f'длительность {info.get("duration_s")} с')
        if info.get('time_backsteps', 0) > 0:
            print(f'  ВНИМАНИЕ: время идёт назад {info["time_backsteps"]} раз. '
                  f'Похоже, в файле несколько полётов: HO-LLN получит отрицательные delta_t '
                  f'на стыках. Разделите файл по полётам.')
        if info.get('speed_from_positions'):
            print('  ВНИМАНИЕ: скорость достроена из координат, потому что в логе её нет.')
            print('  Для HO-LLN это плохо: невязка там считается как разность перемещения по ГНСС')
            print('  и перемещения по скорости, а обе величины берутся из одного источника. Даже')
            print('  при спуфинге невязка выйдет почти нулевой. Для содержательного прогона HO-LLN')
            print('  нужна независимая скорость: IMU, инерциальная система или отдельный топик.')
            print('  Для uav_gnss_triage это не так критично: там скорость просто один из признаков.')
        if info['mapped']:
            print(f'  сопоставлено: {len(info["mapped"])} колонок')
        if info['missing']:
            print(f'  не найдено: {", ".join(info["missing"][:12])}')

    if args.dry_run:
        print('\n--dry-run: файлы не записаны')
        return 0 if frames else 2

    outdir.mkdir(parents=True, exist_ok=True)
    if args.layout in ('avgps4', 'external'):
        if not frames:
            print('нечего писать', file=sys.stderr)
            return 2
        merged = pd.concat([d for _, d in frames], ignore_index=True)
        if args.layout == 'avgps4':
            for key, fname in AVGPS4.items():
                merged.to_csv(outdir / fname, index=False)
                print(f'записан {fname}: {len(merged)} строк')
        else:
            fname = AVGPS4['dataset2']
            merged.to_csv(outdir / fname, index=False)
            print(f'записан {fname}: {len(merged)} строк (роль внешнего теста)')
    else:
        for name, d in frames:
            dst = outdir / f'{name}_avgps.csv'
            d.to_csv(dst, index=False)
            print(f'записан {dst.name}: {len(d)} строк')

    summary = outdir / 'convert_summary.json'
    summary.write_text(json.dumps({'map': str(args.mapfile), 'layout': args.layout,
                                   'files': infos}, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\nсводка: {summary}')
    return 0 if frames else 2


if __name__ == '__main__':
    raise SystemExit(main())

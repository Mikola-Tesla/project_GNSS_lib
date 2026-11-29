#!/usr/bin/env python3
"""
mydata_make_map.py -- черновик карты колонок по отчёту инспектора.

Заполнять карту из 40 полей руками долго и легко ошибиться, поэтому скрипт делает
черновик по строгим правилам: только точное совпадение имени или известный синоним
(lat, lon, alt, speed, heading, yaw, roll, pitch, sats, hdop и т.п.). Всё, что
угадано неоднозначно, остаётся пустым: лучше пропустить поле, чем подставить
не ту колонку и получить красивые, но ложные метрики.

После запуска черновик нужно просмотреть: скрипт печатает, что заполнил и что
оставил на вас.

Примеры:
  python scripts/mydata_make_map.py --inspect my_data/reports/inspect.json --out my_data/mapped/avgps_map.json
  python scripts/mydata_make_map.py --csv my_data/raw/flight_01.csv --out my_data/mapped/avgps_map.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from mydata_inspect import read_table, find_time_column, find_label_column   # noqa: E402

# Синонимы по каноническим именам AV-GPS. Порядок важен: первое совпадение выигрывает.
AVGPS_SYNONYMS = {
    'GPS Latitude': ['gpslatitude', 'latitude', 'lat', 'latdeg', 'gpslat'],
    'GPS Longitude': ['gpslongitude', 'longitude', 'lon', 'lng', 'londeg', 'gpslon'],
    'Altitude AMSL (m)': ['altitudeamsl', 'altitudeamslm', 'altitude', 'altitudem', 'gpsaltitude', 'alt', 'altm', 'altitudemeter'],
    'Relative Altitude (m)': ['relativealtitude', 'relativealtitudem', 'relalt', 'height', 'altitudeagl'],
    'Velocity (m/s)': ['velocity', 'velocityms', 'speed', 'speedms', 'groundspeed', 'gspeed'],
    'Heading (deg)': ['heading', 'headingdeg', 'course', 'courseoverground'],
    'Yaw (deg)': ['yaw', 'yawdeg'],
    'Yaw Rate (deg/s)': ['yawrate', 'yawratedegs', 'yawratepersecond'],
    'Roll (deg)': ['roll', 'rolldeg'],
    'Pitch (deg)': ['pitch', 'pitchdeg'],
    'Longitudinal Velocity (m/s)': ['longitudinalvelocity', 'veln', 'vx', 'velocitynorth'],
    'Lateral Velocity (m/s)': ['lateralvelocity', 'vele', 'vy', 'velocityeast'],
    'Vertical Velocity (m/s)': ['verticalvelocity', 'veld', 'vz', 'velocitydown'],
    'GPS HDOP': ['gpshdop', 'hdop'],
    'GPS VDOP': ['gpsvdop', 'vdop'],
    'Satellite Count': ['satellitecount', 'satellites', 'sats', 'satellitesused', 'numsats', 'nsv'],
    'Satellite Locks': ['satellitelocks', 'locks'],
    'Throttle (%)': ['throttle', 'throttlepct'],
    'Distance To Home (m)': ['distancetohome', 'disthome', 'distancehome'],
    'Travelled Distance (m)': ['travelleddistance', 'distanceflown', 'odometer'],
}

CHANNEL_SYNONYMS = {
    'baroAlt': ['baroalt', 'baroaltitude', 'baroaltitudem', 'altitudebaro', 'pressurealtitude'],
    'ax': ['ax', 'accx', 'accelx', 'accelerometerx'],
    'ay': ['ay', 'accy', 'accely', 'accelerometery'],
    'az': ['az', 'accz', 'accelz', 'accelerometerz'],
    'gx': ['gx', 'gyrox', 'gyroscopex', 'gyroradx'],
    'gy': ['gy', 'gyroy', 'gyroscopey', 'gyrorady'],
    'gz': ['gz', 'gyroz', 'gyroscopez', 'gyroradz'],
    'mx': ['mx', 'magx', 'magnetometerx'],
    'my': ['my', 'magy', 'magnetometery'],
    'mz': ['mz', 'magz', 'magnetometerz'],
    'magRaw': ['magraw', 'magfield', 'magneticfield'],
    'baroRaw': ['baroraw', 'pressure', 'pressurepa', 'absolutepressure'],
    # положение по EKF в локальных координатах (NED), метры
    'eN': ['localn', 'posn', 'ekfn', 'positionn'],
    'eE': ['locale', 'pose', 'ekfe', 'positione'],
    'eD': ['locald', 'posd', 'ekfd', 'positiond'],
    'rx_eph': ['eph', 'hacc', 'horizaccuracy'],
    'rx_sats': ['satellites', 'sats', 'satellitesused', 'numsats', 'nsv'],
    'rx_fix': ['fixtype', 'gpsfix', 'fix'],
    'rx_jam': ['jammingindicator', 'jam', 'jamming'],
    'rx_noise': ['noise', 'noiseperms'],
    'rx_svar': ['svar', 'variance'],
}

# Невязки EKF: у автора это топики estimator_innovations / estimator_innovation_test_ratios,
# у нас одна таблица. Имена каналов должны совпадать с sih_features, поэтому ищем
# колонку по каноническому хвосту и признаку топика в имени (innov / ratio).
INNOVATION_KEYS = {
    'gpsHpos0': ('gpshpos0',), 'gpsHpos1': ('gpshpos1',), 'gpsVpos': ('gpsvpos',),
    'gpsHvel0': ('gpshvel0',), 'gpsHvel1': ('gpshvel1',), 'gpsVvel': ('gpsvvel',),
    'baroVpos': ('barovpos',), 'heading': ('heading',),
    'mag0': ('mag0', 'magfield0'), 'mag1': ('mag1', 'magfield1'),
    'mag2': ('mag2', 'magfield2'),
}

# Запасные шаблоны без индекса: в части логов колонка называется tr_gps_hpos без номера.
# Применяются, только если точный шаблон ничего не нашёл, иначе gps_hpos_1 ушёл бы в gpsHpos0.
INNOVATION_FALLBACK = {
    'gpsHpos0': ('gpshpos',), 'gpsHpos1': ('gpshpos',),
    'gpsHvel0': ('gpshvel',), 'gpsHvel1': ('gpshvel',),
}


def normalize(name: str) -> str:
    return ''.join(ch for ch in str(name).lower() if ch.isalnum())


UNIT_SUFFIXES = ('mps', 'ms', 'deg', 'degps', 'rad', 'radps', 'm', 'kmh', 'pct', 'hz', 's',
                 'ft', 'feet')


def pick(columns: list[str], canon: str, table: dict[str, list[str]],
         used: set[str]) -> str | None:
    """Ищет колонку по синонимам; одна колонка не может закрыть два поля.

    Сначала точное совпадение нормализованного имени, потом синоним с единицей
    измерения в конце (speed -> speed_mps, speed_deg и т.п.). Так `speed_mps`
    находится, а `speed_target` нет.
    """
    index = {normalize(c): c for c in columns}
    for syn in table.get(canon, []):
        key = normalize(syn)
        if key in index and index[key] not in used:
            return index[key]
    for syn in table.get(canon, []):
        key = normalize(syn)
        for suffix in UNIT_SUFFIXES:
            hit = index.get(key + suffix)
            if hit and hit not in used:
                return hit
    return None


def pick_innovations(columns: list[str], used: set[str]) -> dict[str, str]:
    """Находит колонки невязок и тестовых отношений EKF.

    Имена каналов должны быть ровно `inn_<ключ>` и `tr_<ключ>`, иначе
    `window_features()` их не увидит. Колонку считаем невязкой, только если в имени
    есть `innov`, а отношением, если есть `ratio` или имя начинается с `tr`.
    """
    norm = [(normalize(c), c) for c in columns]
    out: dict[str, str] = {}

    def take(kind: str, key: str, patterns: tuple[str, ...]) -> bool:
        for nc, col in norm:
            if col in used:
                continue
            if not any(p in nc for p in patterns):
                continue
            is_ratio = 'ratio' in nc or nc.startswith('tr')
            is_innov = 'innov' in nc or nc.startswith('inn')
            if kind == 'tr' and not is_ratio:
                continue
            if kind == 'inn' and (is_ratio or not is_innov):
                continue
            out[f'{kind}_{key}'] = col
            used.add(col)
            return True
        return False

    # сначала все невязки, потом все отношения: иначе колонка tr_gps_hpos досталась бы
    # каналу inn_gpsHpos0 и название перестало бы совпадать с авторским
    for kind in ('inn', 'tr'):
        for key, patterns in INNOVATION_KEYS.items():
            if not take(kind, key, patterns) and key in INNOVATION_FALLBACK:
                take(kind, key, INNOVATION_FALLBACK[key])
    return out


def guess_unit(time_col: str) -> str:
    low = time_col.lower()
    if any(h in low for h in ('_ms', 'msec', 'milli')):
        return 'ms'
    if any(h in low for h in ('_us', 'usec', 'micro')):
        return 'us'
    if any(h in low for h in ('_ns', 'nsec', 'nano')):
        return 'ns'
    if any(h in low for h in ('iso', 'utc', 'datetime', 'date')):
        return 'iso'
    return 'auto'


# Единицы, которые видно прямо в имени колонки. Если имя говорит «км/ч» или «футы»,
# подставлять значение как есть нельзя: скорость выйдет в 3,6 раза больше, высота
# в 3,28 раза больше. Масштаб пишется в блок units, конвертер его применит.
SCALE_BY_SUFFIX = {
    'velocity': [('kmh', 1 / 3.6), ('km_h', 1 / 3.6), ('kph', 1 / 3.6),
                 ('knots', 0.514444), ('kt', 0.514444)],
    'length': [('ft', 0.3048), ('feet', 0.3048)],
    'angle': [('rad', 57.29577951308232)],
}

SPEED_FIELDS = ('Velocity (m/s)', 'Longitudinal Velocity (m/s)',
                'Lateral Velocity (m/s)', 'Vertical Velocity (m/s)')
LENGTH_FIELDS = ('Altitude AMSL (m)', 'Relative Altitude (m)', 'Distance To Home (m)',
                 'Travelled Distance (m)')
ANGLE_FIELDS = ('Heading (deg)', 'Yaw (deg)', 'Roll (deg)', 'Pitch (deg)', 'Yaw Rate (deg/s)')


def guess_scale(canon: str, src: str) -> tuple[float, str]:
    """Возвращает (множитель, пояснение) по единице измерения в имени колонки."""
    low = src.lower()
    if canon in SPEED_FIELDS:
        rules = SCALE_BY_SUFFIX['velocity']
    elif canon in LENGTH_FIELDS:
        rules = SCALE_BY_SUFFIX['length']
    elif canon in ANGLE_FIELDS:
        rules = SCALE_BY_SUFFIX['angle']
    else:
        return 1.0, ''
    for suffix, scale in rules:
        if suffix in low:
            return scale, f'{canon} <- {src} (единица в имени: {suffix}, множитель {scale:.6g})'
    return 1.0, ''


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--inspect', default=None, help='JSON от mydata_inspect.py')
    ap.add_argument('--csv', default=None, help='один CSV напрямую (без инспектора)')
    ap.add_argument('--out', required=True, help='куда записать карту')
    args = ap.parse_args()

    if args.inspect:
        payload = json.loads(Path(args.inspect).read_text(encoding='utf-8'))
        if 'files' in payload:
            files = [f for f in payload['files'] if 'columns' in f]
            if not files:
                print('в отчёте инспектора нет разобранных файлов', file=sys.stderr)
                return 2
            base = files[0]
            if len(files) > 1:
                names = {tuple(c['column'] for c in f['columns']) for f in files}
                if len(names) > 1:
                    print('ВНИМАНИЕ: у файлов разные наборы колонок. Карта построена по '
                          f'{Path(base["file"]).name}, остальные файлы могут не сконвертироваться.')
        else:
            base = payload
        columns = [c['column'] for c in base['columns']]
        time_col = (base.get('time') or {}).get('time_column')
        label_col = base.get('label_column')
        if time_col is None:
            print('в отчёте не найдена колонка времени; укажите её в карте вручную',
                  file=sys.stderr)
    elif args.csv:
        df, _ = read_table(Path(args.csv))
        columns = [str(c) for c in df.columns]
        time_col = find_time_column(df)
        label_col = find_label_column(df)
    else:
        print('нужен --inspect или --csv', file=sys.stderr)
        return 2

    used: set[str] = set()
    if time_col:
        used.add(time_col)
    if label_col:
        used.add(label_col)

    columns_map, filled, empty = {}, [], []
    units, scaled = {}, []
    for canon in AVGPS_SYNONYMS:
        src = pick(columns, canon, AVGPS_SYNONYMS, used)
        columns_map[canon] = src
        if src:
            used.add(src)
            filled.append((canon, src))
            scale, note = guess_scale(canon, src)
            if scale != 1.0:
                units[canon] = scale
                scaled.append(note)
        else:
            empty.append(canon)

    channels = {}
    ch_filled = []
    for key, syns in CHANNEL_SYNONYMS.items():
        src = pick(columns, key, {key: syns}, used)
        channels[key] = src
        if src:
            used.add(src)
            ch_filled.append((key, src))

    innovations = pick_innovations(columns, used)
    channels.update(innovations)

    gps_quality = {'fix_min': 3, 'satellites_min': 5, 'hdop_max': 5.0}
    for key, canon in (('satellites_column', 'Satellite Count'), ('hdop_column', 'GPS HDOP')):
        if columns_map.get(canon):
            gps_quality[key] = columns_map[canon]

    unit = guess_unit(time_col) if time_col else 'auto'
    out = {
        '_комментарий': 'Черновик карты. Проверьте глазами: неверное соответствие даёт '
                        'правдоподобные, но ложные метрики.',
        'flight_id': 'filename',
        'time': {'column': time_col, 'unit': unit},
        'label': {'column': label_col},
        'columns': columns_map,
        'units': units,
        'gps_quality': gps_quality,
        'channels': channels,
    }

    dst = Path(args.out)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')

    print(f'время: {time_col} ({unit})')
    print(f'метка: {label_col or "нет"}')
    print(f'\nзаполнено {len(filled)} из {len(columns_map)} полей AV-GPS:')
    for canon, src in filled:
        print(f'  {canon} <- {src}')
    if empty:
        print(f'\nоставлено пустым ({len(empty)}): {", ".join(empty)}')
    if scaled:
        print('\nединицы измерения взяты из имени колонки, множитель записан в units:')
        for note in scaled:
            print(f'  {note}')
    if ch_filled:
        print(f'\nканалы для uav ({len(ch_filled)}):')
        for key, src in ch_filled:
            print(f'  {key} <- {src}')
    if innovations:
        print(f'\nневязки EKF ({len(innovations)}):')
        for key, src in innovations.items():
            print(f'  {key} <- {src}')
    print(f'\nчерновик: {dst}')
    print('проверьте карту перед конвертацией: инспектор печатает диапазоны значений, '
          'по ним видно, та ли это колонка')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

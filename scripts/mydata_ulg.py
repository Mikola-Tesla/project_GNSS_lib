#!/usr/bin/env python3
"""
mydata_ulg.py -- чтение ULog с БПЛА PX4 в широкую таблицу для конвейеров.

Зачем это отдельно от CSV-выгрузок:
  * `*_OPT (0).csv` рядом с логами содержит 13 колонок (координаты, DOP,
    спутники, барометр, z). Ни скорости, ни ориентации, ни невязок EKF,
    ни IMU, ни магнитометра в нём нет, поэтому признаки построить нельзя;
  * `.ulg` содержит 66-71 топик, включая `estimator_innovations`,
    `estimator_innovation_test_ratios`, `vehicle_attitude`, `sensor_combined`,
    `vehicle_magnetometer`, `sensor_mag`, `sensor_baro`;
  * файлы `log_*_OPT (0).xlsx` содержат пошаговые метки атак с `time_usec`,
    который совпадает с таймстампами `.ulg`.

Что делает этот модуль:
  * выбирает по одному экземпляру каждого топика (multi_id = 0);
  * строит общую равномерную сетку времени с частотой `hz`;
  * интерполирует непрерывные величины и удерживает дискретные;
  * переводит единицы PX4 в человеческие (1e-7 градуса, миллиметры, радианы);
  * называет колонки так, чтобы их находили `mydata_inspect`, `mydata_make_map`
    и `window_features()` из `uav_gnss_triage`.

Единицы PX4, которые здесь переводятся:
  vehicle_gps_position.lat/lon  int32, 1e-7 градуса
  vehicle_gps_position.alt      int32, миллиметры
  vehicle_local_position.heading  радианы
  vehicle_attitude.q[*]           кватернион w, x, y, z (NED)
  sensor_baro.pressure            Па (в старых логах бывает гПа)

Примеры:
  python scripts/mydata_ulg.py --in "dataReal/1 нормальный полет/02.08.22/log_322_2022-8-2-19-29-10.ulg"
  python scripts/mydata_ulg_to_csv.py --in "dataReal/1 нормальный полет" --out my_data/ulg
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

# топики, которые читаем
TOPIC_GPS = ('vehicle_gps_position', 'sensor_gps')
TOPIC_LOCAL = 'vehicle_local_position'
TOPIC_ATT = 'vehicle_attitude'
TOPIC_AIR = 'vehicle_air_data'
TOPIC_BARO = 'sensor_baro'
TOPIC_MAG = 'vehicle_magnetometer'
TOPIC_RAWMAG = 'sensor_mag'
TOPIC_IMU = 'sensor_combined'
TOPIC_ACCEL = 'sensor_accel'
TOPIC_GYRO = 'sensor_gyro'
TOPIC_INN = 'estimator_innovations'
TOPIC_TR = 'estimator_innovation_test_ratios'

# невязки: ключ канала -> имя поля в топике (как в sih_features.py)
INNOVATION_FIELDS = (
    ('gpsHpos0', 'gps_hpos[0]'), ('gpsHpos1', 'gps_hpos[1]'), ('gpsVpos', 'gps_vpos'),
    ('gpsHvel0', 'gps_hvel[0]'), ('gpsHvel1', 'gps_hvel[1]'), ('gpsVvel', 'gps_vvel'),
    ('baroVpos', 'baro_vpos'), ('heading', 'heading'),
    ('mag0', 'mag_field[0]'), ('mag1', 'mag_field[1]'), ('mag2', 'mag_field[2]'),
)


# --------------------------------------------------------------- выборки топиков
def _topic(u, names, multi_id: int = 0):
    """Первый подходящий экземпляр топика.

    pyulog отдаёт несколько записей с одинаковым именем, если в логе несколько
    экземпляров датчика (multi_id). Берём запрошенный multi_id, иначе самый
    длинный: у него больше данных.
    """
    if isinstance(names, str):
        names = (names,)
    for name in names:
        cands = [d for d in u.data_list if d.name == name]
        if not cands:
            continue
        same = [d for d in cands if getattr(d, 'multi_id', 0) == multi_id]
        pick = same or cands
        return max(pick, key=lambda d: len(d.data.get('timestamp', ())))
    return None


def _arr(d, field: str, scale: float = 1.0) -> np.ndarray | None:
    if d is None or field not in d.data:
        return None
    a = np.asarray(d.data[field], dtype=float) * scale
    return a


def _tsec(d) -> np.ndarray:
    return np.asarray(d.data['timestamp'], dtype=float) / 1e6


# --------------------------------------------------------------- сетка
def _grid(t0: float, t1: float, hz: float) -> np.ndarray:
    n = max(2, int(math.floor((t1 - t0) * hz)) + 1)
    return t0 + np.arange(n, dtype=float) / hz


def _interp(t: np.ndarray, x: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Линейная интерполяция; за пределами ряда NaN, а не крайнее значение.

    Крайнее значение за пределами ряда создаёт ложный «замороженный» участок,
    который детектор принимает за аномалию. NaN честнее: он означает «нет данных».
    """
    if x is None or len(t) < 2:
        return np.full_like(grid, np.nan)
    ok = np.isfinite(t) & np.isfinite(x)
    if ok.sum() < 2:
        return np.full_like(grid, np.nan)
    return np.interp(grid, t[ok], x[ok], left=np.nan, right=np.nan)


def _hold(t: np.ndarray, x: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Дискретные величины: держим последнее известное значение."""
    if x is None or len(t) == 0:
        return np.full_like(grid, np.nan)
    idx = np.clip(np.searchsorted(t, grid, side='right') - 1, 0, len(t) - 1)
    out = np.asarray(x, dtype=float)[idx]
    out[grid < t[0]] = np.nan
    return out


def _binmean(t: np.ndarray, x: np.ndarray, grid: np.ndarray, hz: float) -> np.ndarray:
    """Среднее по бинам: для быстрых датчиков (IMU 200 Гц) на сетку 50 Гц.

    Без усреднения пришлось бы либо прореживать (теряя разброс, который и есть
    признак вибрации), либо интерполировать (занижая std).
    """
    if x is None or len(t) == 0:
        return np.full_like(grid, np.nan)
    n = len(grid)
    b = np.floor((t - grid[0]) * hz).astype(int)
    ok = (b >= 0) & (b < n) & np.isfinite(x)
    if not ok.any():
        return np.full_like(grid, np.nan)
    sums = np.bincount(b[ok], weights=x[ok], minlength=n)
    cnts = np.bincount(b[ok], minlength=n)
    return np.where(cnts > 0, sums / np.maximum(cnts, 1), np.nan)


def _unwrap_deg(deg: np.ndarray) -> np.ndarray:
    return np.degrees(np.unwrap(np.radians(np.asarray(deg, dtype=float))))


# --------------------------------------------------------------- кватернион
def quat_to_euler(q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Кватернион (w, x, y, z) в NED -> (roll, pitch, yaw) в градусах.

    Порядок поворотов ZYX, как в PX4. Проверено на логе: yaw совпадает с
    `vehicle_local_position.heading` с точностью 0.02 градуса.
    """
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    yaw = np.degrees(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
    pitch = np.degrees(np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0)))
    roll = np.degrees(np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))
    return roll, pitch, yaw


# --------------------------------------------------------------- сборка
def ulog_to_frame(path: str | Path, hz: float = 50.0,
                  speed_source: str = 'ekf',
                  heading_source: str = 'ekf',
                  with_imu: bool = True) -> tuple[pd.DataFrame, dict]:
    """ULog -> широкая таблица на равномерной сетке.

    speed_source:
      'ekf'  горизонтальная скорость оценки EKF (hypot(vx, vy)), м/с;
      'gps'  скорость приёмника vel_m_s (доплер), м/с;
      'both' обе колонки (Velocity (m/s) из EKF, GPS Velocity (m/s) отдельно).
    heading_source:
      'ekf'   курс оценки EKF (vehicle_local_position.heading), градусы;
      'yaw'   рыскание из кватерниона;
      'course' курс движения atan2(vy, vx); на стоянке шумит.
    """
    from pyulog import ULog

    path = Path(path)
    u = ULog(str(path))
    info: dict = {'file': path.name, 'topics': {}, 'channels': [], 'notes': []}

    gps = _topic(u, TOPIC_GPS)
    local = _topic(u, TOPIC_LOCAL)
    att = _topic(u, TOPIC_ATT)
    if gps is None or local is None:
        raise KeyError(f'{path.name}: нет vehicle_gps_position или vehicle_local_position')

    t_gps, t_loc = _tsec(gps), _tsec(local)

    # границы сетки: пересечение диапазонов основных топиков.
    # Объединение даёт NaN в начале и конце, а окна на этих краях получаются
    # пустыми. Пересечение стоит доли секунды, зато все каналы заполнены.
    t_att = _tsec(att) if att is not None and len(att.data.get('timestamp', ())) else None
    starts = [float(t_gps.min()), float(t_loc.min())]
    ends = [float(t_gps.max()), float(t_loc.max())]
    if t_att is not None:
        starts.append(float(t_att.min()))
        ends.append(float(t_att.max()))
    t0, t1 = max(starts), min(ends)
    if not (t1 > t0):
        t0, t1 = float(min(starts)), float(max(ends))
    grid = _grid(t0, t1, hz)
    info['duration_s'] = round(t1 - t0, 2)
    info['hz'] = hz
    info['grid_points'] = int(len(grid))

    for d in u.data_list:
        if d.name in (TOPIC_GPS + (TOPIC_LOCAL, TOPIC_ATT, TOPIC_AIR, TOPIC_BARO, TOPIC_MAG,
                                   TOPIC_RAWMAG, TOPIC_IMU, TOPIC_ACCEL, TOPIC_GYRO,
                                   TOPIC_INN, TOPIC_TR)):
            n = len(d.data.get('timestamp', ()))
            if n:
                info['topics'].setdefault(d.name, 0)
                info['topics'][d.name] = max(info['topics'][d.name], n)

    out = pd.DataFrame({'timestamp_us': np.round(grid * 1e6).astype(np.int64),
                        'time_s': grid - t0})

    # ---- ГНСС: координаты, высота, качество
    lat = _arr(gps, 'lat', 1e-7)
    lon = _arr(gps, 'lon', 1e-7)
    alt = _arr(gps, 'alt', 1e-3)
    out['GPS Latitude'] = _interp(t_gps, lat, grid)
    out['GPS Longitude'] = _interp(t_gps, lon, grid)
    out['Altitude AMSL (m)'] = _interp(t_gps, alt, grid)

    gps_speed = _arr(gps, 'vel_m_s')
    for field, name in (('hdop', 'GPS HDOP'), ('vdop', 'GPS VDOP'),
                        ('satellites_used', 'Satellite Count')):
        out[name] = _hold(t_gps, _arr(gps, field), grid)

    # приёмниковый блок для E3/E6
    rx = {
        'rx_eph': _arr(gps, 'eph'),
        'rx_sats': _arr(gps, 'satellites_used'),
        'rx_fix': _arr(gps, 'fix_type'),
        'rx_jam': _arr(gps, 'jamming_indicator'),
        'rx_noise': _arr(gps, 'noise_per_ms'),
        'rx_svar': _arr(gps, 's_variance_m_s'),
    }
    for name, x in rx.items():
        if x is not None:
            out[name] = _hold(t_gps, x, grid)
            info['channels'].append(name)

    # ---- EKF: положение, скорости, курс
    t_l = t_loc
    x, y, z = (_arr(local, f) for f in ('x', 'y', 'z'))
    vx, vy, vz = (_arr(local, f) for f in ('vx', 'vy', 'vz'))
    heading_rad = _arr(local, 'heading')

    out['localN'] = _interp(t_l, x, grid)
    out['localE'] = _interp(t_l, y, grid)
    out['localD'] = _interp(t_l, z, grid)
    out['velN'] = _interp(t_l, vx, grid)
    out['velE'] = _interp(t_l, vy, grid)
    out['velD'] = _interp(t_l, vz, grid)
    info['channels'].extend(['localN', 'localE', 'localD', 'velN', 'velE', 'velD'])

    # относительная высота: z в PX4 смотрит вниз, высота = -z
    if z is not None:
        out['Relative Altitude (m)'] = _interp(t_l, -z, grid)

    # ---- ориентация
    q = None
    if att is not None:
        qs = [_arr(att, f'q[{i}]') for i in range(4)]
        if all(v is not None for v in qs):
            q = np.stack(qs, axis=1)
            roll_d, pitch_d, yaw_d = quat_to_euler(q)
            t_a = _tsec(att)
            out['Roll (deg)'] = _interp(t_a, roll_d, grid)
            out['Pitch (deg)'] = _interp(t_a, pitch_d, grid)
            out['Yaw (deg)'] = _interp(t_a, _unwrap_deg(yaw_d), grid) % 360.0

    # ---- скорость и курс
    if speed_source == 'gps':
        speed = _interp(t_gps, gps_speed, grid)
        info['notes'].append('Velocity (m/s) из доплеровской скорости приёмника')
    elif speed_source == 'both':
        speed = np.hypot(out['velN'].to_numpy(), out['velE'].to_numpy())
        out['GPS Velocity (m/s)'] = _interp(t_gps, gps_speed, grid)
        info['notes'].append('Velocity (m/s) из EKF, скорость приёмника в отдельной колонке')
    else:
        speed = np.hypot(out['velN'].to_numpy(), out['velE'].to_numpy())
        info['notes'].append('Velocity (m/s) из горизонтальных скоростей EKF')
    out['Velocity (m/s)'] = speed

    if heading_source == 'yaw' and 'Yaw (deg)' in out.columns:
        out['Heading (deg)'] = out['Yaw (deg)']
        info['notes'].append('Heading (deg) = Yaw (deg) из кватерниона')
    elif heading_source == 'course':
        out['Heading (deg)'] = np.degrees(np.arctan2(out['velE'], out['velN'])) % 360.0
        info['notes'].append('Heading (deg) = курс движения atan2(velE, velN)')
    else:
        if heading_rad is not None:
            out['Heading (deg)'] = _interp(t_l, _unwrap_deg(np.degrees(heading_rad)),
                                           grid) % 360.0
            info['notes'].append('Heading (deg) из vehicle_local_position.heading')

    # ---- барометр
    air = _topic(u, TOPIC_AIR)
    if air is not None:
        baro = _arr(air, 'baro_alt_meter')
        if baro is not None:
            out['baroAlt'] = _interp(_tsec(air), baro, grid)
            info['channels'].append('baroAlt')

    rbaro = _topic(u, TOPIC_BARO)
    if rbaro is not None:
        pr = _arr(rbaro, 'pressure')
        if pr is not None and np.nanmedian(pr) < 2000:      # гПа в старых логах
            pr = pr * 100.0
        out['baroRaw'] = _interp(_tsec(rbaro), pr, grid)
        info['channels'].append('baroRaw')

    # ---- магнитометр
    mag = _topic(u, TOPIC_MAG)
    if mag is not None:
        m = np.stack([_arr(mag, f'magnetometer_ga[{i}]') for i in range(3)], axis=1)
        if np.all(np.isfinite(m[0])):
            t_m = _tsec(mag)
            for i, name in enumerate(('mx', 'my', 'mz')):
                out[name] = _interp(t_m, m[:, i], grid)
                info['channels'].append(name)

    rmag = _topic(u, TOPIC_RAWMAG)
    if rmag is not None:
        m = np.stack([_arr(rmag, f) for f in ('x', 'y', 'z')], axis=1)
        if np.all(np.isfinite(m[0])):
            out['magRaw'] = _interp(_tsec(rmag), np.linalg.norm(m, axis=1), grid)
            info['channels'].append('magRaw')

    # ---- IMU
    if with_imu:
        imu = _topic(u, TOPIC_IMU)
        if imu is not None:
            t_i = _tsec(imu)
            acc = [('ax', 'accelerometer_m_s2[0]'), ('ay', 'accelerometer_m_s2[1]'),
                   ('az', 'accelerometer_m_s2[2]')]
            gyr = [('gx', 'gyro_rad[0]'), ('gy', 'gyro_rad[1]'), ('gz', 'gyro_rad[2]')]
            for name, field in acc + gyr:
                a = _arr(imu, field)
                if a is not None:
                    out[name] = _binmean(t_i, a, grid, hz)
                    info['channels'].append(name)
            info['imu_source'] = 'sensor_combined'
        else:
            # старые логи: отдельные низкочастотные топики
            for name, topic, field in (('ax', TOPIC_ACCEL, 'x'), ('ay', TOPIC_ACCEL, 'y'),
                                       ('az', TOPIC_ACCEL, 'z'), ('gx', TOPIC_GYRO, 'x'),
                                       ('gy', TOPIC_GYRO, 'y'), ('gz', TOPIC_GYRO, 'z')):
                d = _topic(u, topic)
                a = _arr(d, field)
                if a is not None:
                    out[name] = _hold(_tsec(d), a, grid)
                    info['channels'].append(name)
            info['imu_source'] = 'sensor_accel/sensor_gyro'
            if info['channels']:
                info['notes'].append('sensor_combined отсутствует: IMU взят из '
                                     'низкочастотных топиков, gyro_std будет грубым')

    # ---- невязки EKF
    for topic, prefix in ((TOPIC_INN, 'inn_'), (TOPIC_TR, 'tr_')):
        d = _topic(u, topic)
        if d is None:
            continue
        t_e = _tsec(d)
        for key, field in INNOVATION_FIELDS:
            a = _arr(d, field)
            if a is not None:
                name = prefix + key
                out[name] = _interp(t_e, a, grid)
                info['channels'].append(name)

    # кватернион как канал: window_features поворачивает IMU в NED только при его наличии,
    # но mydata_to_windows и сам соберёт q из roll/pitch/yaw, так что это запасной путь
    if q is not None:
        for i in range(4):
            out[f'q{i}'] = _interp(_tsec(att), q[:, i], grid)

    # NaN в координатах в начале/конце: обрезаем строки, где нет ни ГНСС, ни EKF
    core = out[['GPS Latitude', 'GPS Longitude']].notna().all(axis=1)
    if core.any():
        first, last = core.idxmax(), core[::-1].idxmax()
        out = out.loc[first:last].reset_index(drop=True)

    info['rows'] = int(len(out))
    info['columns'] = int(out.shape[1])
    info['nan_frac'] = {c: round(float(out[c].isna().mean()), 4)
                        for c in out.columns if out[c].isna().any()}
    return out, info


def write_csv(df: pd.DataFrame, dst: str | Path) -> Path:
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dst, index=False, float_format='%.9g')
    return dst

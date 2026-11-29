#!/usr/bin/env python3
"""
mydata_uav_readiness.py -- проверка готовности окон к прогону E6 (uav_gnss_triage).

E6 обучается на симуляционных окнах автора (source = sih) и только потом
применяется к реальным логам (source = real). Поэтому одних наших окон мало:
нужен эталонный набор, на котором обучается конвейер. Этот скрипт:

  1) берёт эталонные окна (по умолчанию my_data/ref/t1_windows.csv) и строит из них
     список признаков ровно так, как это делает sih_model.py;
  2) берёт наши окна и считает, сколько признаков отсутствует;
  3) считает missing_frac по каждому полёту той же формулой, что и E6;
  4) говорит, хватает ли эталонных полётов для обучения, и печатает команду.

Примеры:
  python scripts/mydata_uav_readiness.py --real my_data/features --ref my_data/ref/t1_windows.csv
  python scripts/mydata_uav_readiness.py --real my_data/features --ref my_data/features_sih/windows.csv --json my_data/reports/uav_readiness.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

def load_module(repo: Path):
    sys.path.insert(0, str(repo / 'src'))
    import sih_model as M            # noqa: PLC0415
    return M


def feature_list(W: pd.DataFrame, M) -> list[str]:
    return [c for c in W.columns
            if c not in M.META and not c.startswith('rx_') and pd.api.types.is_numeric_dtype(W[c])]


def base_cols(feats: list[str]) -> list[str]:
    return [c for c in feats if not (c.endswith('_d1') or c.endswith('_rmax3') or c.endswith('_rel'))]


HINTS = (
    # (проверка признака, ключи каналов, что это)
    (lambda c: c.startswith('inn_'), 'inn_*',
     'невязки EKF (топик estimator_innovations: gps_hpos, gps_vpos, gps_hvel, baro_vpos, heading, mag_field)'),
    (lambda c: c.startswith('tr_'), 'tr_*',
     'тестовые отношения EKF (топик estimator_innovation_test_ratios)'),
    (lambda c: c == 'mag_raw_std', 'magRaw',
     'сырая норма магнитного поля: в логах PX4 это отдельный топик sensor_mag'),
    (lambda c: c in ('mag_norm_std', 'mag_norm_mean', 'mag_gap_frac'), 'mx, my, mz',
     'три компоненты магнитного поля'),
    (lambda c: c == 'baro_raw_std', 'baroRaw',
     'сырое давление: в логах PX4 это sensor_baro.pressure'),
    (lambda c: c in ('baro_std', 'baro_gap_frac'), 'baroAlt',
     'высота по барометру'),
    (lambda c: c == 'gyro_std_mean', 'gx, gy, gz', 'гироскоп, рад/с'),
    (lambda c: c in ('acc_horiz_rms', 'dv_gps_imu_vecdiff'), 'ax, ay, az',
     'акселерометр, м/с2'),
    (lambda c: c in ('gps_ekf_dpos_rms',), 'eN, eE, eD',
     'положение по EKF в локальных координатах, метры'),
    (lambda c: c.startswith('rx_'), 'rx_eph, rx_sats, rx_fix, rx_jam, rx_noise, rx_svar',
     'самоотчёт приёмника'),
)


def missing_hints(missing_cols: list[str]) -> list[str]:
    """Объясняет, какие колонки лога закрывают отсутствующие признаки.

    Список признаков не помогает пользователю: имена вроде `inn_gpsHpos0_absmean`
    не подсказывают, что именно искать в логе. Здесь признаки сгруппированы по
    источнику данных.
    """
    out, seen = [], set()
    for col in missing_cols:
        for test, keys, what in HINTS:
            if test(col) and keys not in seen:
                seen.add(keys)
                out.append(f'{keys} -> {what}')
                break
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--real', required=True, help='папка с нашими окнами (windows.csv)')
    ap.add_argument('--ref', required=True, help='CSV с эталонными окнами автора (source=sih)')
    ap.add_argument('--json', default=None, help='куда сохранить отчёт')
    ap.add_argument('--min-per-class', type=int, default=4,
                    help='минимум эталонных полётов на класс для 4-фолдового обучения (по умолчанию 4)')
    ap.add_argument('--repo', default='uav_gnss_triage', help='папка клона uav_gnss_triage')
    args = ap.parse_args()

    M = load_module(Path(args.repo).resolve())

    ref_raw = pd.read_csv(args.ref)
    if 'source' in ref_raw.columns:
        ref_raw = ref_raw[ref_raw.source == 'sih'].reset_index(drop=True)
    real_raw = pd.read_csv(Path(args.real) / 'windows.csv')
    if 'source' not in real_raw.columns:
        print('в наших окнах нет колонки source; mydata_to_windows.py её пишет как real',
              file=sys.stderr)
        return 2

    ref = M.engineer(ref_raw)
    feats = feature_list(ref, M)
    base = base_cols(feats)

    missing_cols = [c for c in base if c not in real_raw.columns]
    present_cols = [c for c in base if c in real_raw.columns]

    missing = [c for c in feats if c not in real_raw.columns]
    Wr = pd.concat([real_raw, pd.DataFrame(np.nan, index=real_raw.index, columns=missing)], axis=1)

    miss = (Wr.groupby('flight_id')[base]
              .apply(lambda d: float(d.isna().to_numpy().mean()))
              .rename('missing_frac').reset_index())

    ref_flights = ref_raw.groupby('family')['flight_id'].nunique().to_dict()
    enough = all(v >= args.min_per_class for v in ref_flights.values()) and len(ref_flights) == 4

    print(f'эталон: {len(ref_raw)} окон, {ref_raw.flight_id.nunique()} полётов')
    print(f'  полётов по семействам: {ref_flights}')
    print(f'  признаков всего: {len(feats)}, базовых: {len(base)}')
    print(f'\nнаши окна: {len(real_raw)} окон, {real_raw.flight_id.nunique()} полётов')
    print(f'  базовых признаков на месте: {len(present_cols)} из {len(base)}')
    if missing_cols:
        print(f'  отсутствуют ({len(missing_cols)}): {", ".join(missing_cols[:12])}'
              + (' ...' if len(missing_cols) > 12 else ''))
    print('\nmissing_frac по полётам (доля пустых значений среди базовых признаков):')
    print(miss.to_string(index=False))

    verdict = 'READY' if (enough and not missing_cols) else 'NOT_READY'
    print(f'\nвердикт: {verdict}')
    if not enough:
        print(f'  эталонных полётов не хватает: E6 делает 4-фолдовое обучение и требует '
              f'не меньше {args.min_per_class} полётов на каждое из 4 семейств. '
              f'Полный набор автора (270 полётов) лежит на виртуальной машине в ~/data/features_t1.')
    if missing_cols:
        print('  часть признаков отсутствует: E6 их подставит как NaN, missing_frac вырастет, '
              'а гейт распределения начнёт отклонять полёты. Остальные признаки продолжат работать.')
        hints = missing_hints(missing_cols)
        if hints:
            print('\n  чтобы добрать эти признаки, добавьте в карту колонок (блок channels):')
            for h in hints:
                print(f'    {h}')

    print('\nкоманда для прогона (нужен полный эталонный набор):')
    print('  python uav_gnss_triage/src/sih_model.py --features <папка с эталонными окнами> '
          '--out my_data/reports/uav --only e6 --real_features my_data/features')

    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            'reference': args.ref,
            'real': args.real,
            'reference_flights_by_family': ref_flights,
            'n_features': len(feats), 'n_base_features': len(base),
            'present_base_features': present_cols,
            'missing_base_features': missing_cols,
            'missing_hints': missing_hints(missing_cols),
            'missing_frac': miss.to_dict(orient='records'),
            'reference_enough_for_e6': bool(enough),
            'verdict': verdict,
        }, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'\nотчёт: {out}')

    return 0 if verdict == 'READY' else 1


if __name__ == '__main__':
    raise SystemExit(main())

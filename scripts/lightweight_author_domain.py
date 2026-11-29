#!/usr/bin/env python3
"""
lightweight_author_domain.py -- авторский чекпойнт на авторских же данных.

Зачем. Прежде чем показывать перенос на свои логи, надо убедиться, что модель
работает в своём домене: иначе непонятно, поломка это или честный провал переноса.
Скрипт берёт архив `lightweight_privacy/cpts_539_drone/data.zip` (119 полётных
CSV: 48 нормальных и 71 с атакой), считает ошибку реконструкции авторской моделью
с авторским скалером и сравнивает нормальные окна с атакующими.

Настройки ровно авторские: окно 50 отсчётов на 10 Гц, вектор из 10 признаков,
порог 3.403265 (95-й процентиль на отложенных нормальных окнах), шаг окна 5
отсчётов (0.5 с), как в `scripts/lightweight_mydata.py`.

Файлы, у которых колонка заряда батареи пустая целиком (шесть записей из 125),
пропускаются: в авторском прогоне их тоже нет.

Пример:
  python scripts/lightweight_author_domain.py
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from lightweight_mydata import (  # noqa: E402
    AUTHOR_THRESHOLD, FEATURES, GRUAutoencoder, SEQ_LEN, sequences, window_scores,
)

DEFAULT_ZIP = ROOT / 'lightweight_privacy/cpts_539_drone/data.zip'
DEFAULT_CKPT = ROOT / 'lightweight_privacy/cpts_539_drone/models/gru_autoencoder.pth'
DEFAULT_SCALER = ROOT / 'lightweight_privacy/cpts_539_drone/models/scaler.pkl'
DEFAULT_OUT = ROOT / 'my_data/reports/lightweight_mydata'


def read_frame(z: zipfile.ZipFile, name: str) -> pd.DataFrame | None:
    """Один полёт в авторском векторе признаков, или None если колонок не хватает."""
    d = pd.read_csv(io.BytesIO(z.read(name)))
    need = ['lat_deg', 'lon_deg', 'rel_alt_m', 'accel_x_mps2', 'accel_y_mps2',
            'accel_z_mps2', 'gyro_x_rps', 'gyro_y_rps', 'gyro_z_rps',
            'battery_remaining_pct']
    if any(c not in d.columns for c in need):
        return None
    out = d[need].astype(float).dropna().reset_index(drop=True)
    if len(out) < SEQ_LEN + 1:
        return None
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--zip', default=str(DEFAULT_ZIP))
    ap.add_argument('--checkpoint', default=str(DEFAULT_CKPT))
    ap.add_argument('--scaler', default=str(DEFAULT_SCALER))
    ap.add_argument('--stride', type=int, default=5)
    ap.add_argument('--out', default=str(DEFAULT_OUT))
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = GRUAutoencoder()
    model.load_state_dict(torch.load(args.checkpoint, map_location='cpu'))
    model.eval()
    scaler = joblib.load(args.scaler)

    z = zipfile.ZipFile(args.zip)
    names = sorted(n for n in z.namelist() if n.lower().endswith('.csv'))

    per_file = []
    per_window = []
    normal_scores, attack_scores = [], []
    skipped = []
    for name in names:
        kind = 'attack' if 'attack_flights' in name else 'normal'
        d = read_frame(z, name)
        if d is None:
            skipped.append(name.rsplit('/', 1)[1])
            continue
        X = scaler.transform(d[FEATURES].to_numpy(dtype=float))
        s = window_scores(model, sequences(X.astype(np.float32), args.stride))
        base = name.rsplit('/', 1)[1]
        per_file.append({'file': base, 'kind': kind,
                         'windows': int(len(s)),
                         'mse_median': float(np.median(s)),
                         'mse_max': float(np.max(s)),
                         'alarm_frac': float((s > AUTHOR_THRESHOLD).mean())})
        per_window.append(pd.DataFrame({'file': base, 'kind': kind, 'mse': s}))
        (attack_scores if kind == 'attack' else normal_scores).extend(s.tolist())

    files = pd.DataFrame(per_file)
    files.to_csv(out_dir / 'author_domain_files.csv', index=False)
    # поэлементно, для рисунка 6 в отчёте
    pd.concat(per_window, ignore_index=True).to_csv(
        out_dir / 'author_domain_windows.csv', index=False)

    ns = np.asarray(normal_scores)
    ats = np.asarray(attack_scores)
    y = np.r_[np.zeros(len(ns)), np.ones(len(ats))]
    norm = files[files['kind'] == 'normal']
    att = files[files['kind'] == 'attack']
    summary = {
        'author_dataset': {
            'source': 'lightweight_privacy/cpts_539_drone/data.zip',
            'files': int(len(files)),
            'normal_files': int(len(norm)),
            'attack_files': int(len(att)),
            'skipped_files': len(skipped),
            'windows': int(files['windows'].sum()),
            # по файлам: каждый полёт весит одинаково, как в таблице отчёта
            'mse_median_normal_files': round(float(norm['mse_median'].median()), 4),
            'mse_median_attack_files': round(float(att['mse_median'].median()), 4),
            'alarm_frac_normal_files': round(float(norm['alarm_frac'].mean()), 4),
            'alarm_frac_attack_files': round(float(att['alarm_frac'].mean()), 4),
            # по окнам: для сверки, окна длинных полётов весят больше
            'mse_median_normal_windows': round(float(np.median(ns)), 4),
            'mse_median_attack_windows': round(float(np.median(ats)), 4),
            'alarm_frac_normal_windows': round(float((ns > AUTHOR_THRESHOLD).mean()), 4),
            'alarm_frac_attack_windows': round(float((ats > AUTHOR_THRESHOLD).mean()), 4),
            'auroc_windows': round(float(roc_auc_score(y, np.r_[ns, ats])), 4),
        },
        'note': ('Авторский чекпойнт и авторский скалер на авторских же файлах. '
                 'Пропущенные файлы записаны без заряда батареи. '
                 'Ошибка и доля тревог в таблице отчёта это медиана и среднее по файлам, '
                 'AUROC считается по окнам.'),
    }
    with open(out_dir / 'author_domain_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)

    s = summary['author_dataset']
    print(f"файлов: {s['files']} (норма {s['normal_files']}, атака {s['attack_files']}), "
          f"пропущено {s['skipped_files']}")
    print(f"окон: {s['windows']}")
    print(f"медиана ошибки по файлам: норма {s['mse_median_normal_files']}, "
          f"атака {s['mse_median_attack_files']}")
    print(f"доля тревог по файлам: норма {s['alarm_frac_normal_files']}, "
          f"атака {s['alarm_frac_attack_files']}")
    print(f"по окнам: медиана {s['mse_median_normal_windows']} / "
          f"{s['mse_median_attack_windows']}, тревоги "
          f"{s['alarm_frac_normal_windows']} / {s['alarm_frac_attack_windows']}")
    print(f"AUROC окон: {s['auroc_windows']}")
    if skipped:
        print('пропущены:')
        for n in skipped:
            print(' ', n)
    print(f"\nзаписано: {out_dir}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

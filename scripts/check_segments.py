#!/usr/bin/env python3
"""
check_segments.py -- проверка склейки нескольких полётов в один внешний набор.

HO-LLN получает свои логи как один файл AV-GPS-Dataset-2.csv. Если полётов
несколько, конвейер должен сам разрезать склейку на сегменты по сбросу Hobbs,
смене даты и разрывам во времени. Этот скрипт проверяет ровно это: склеивает
полёты так же, как run_mydata_ho_lln.py, и печатает найденные сегменты. Полный
прогон для такой проверки не нужен.

Примеры:
  python scripts/check_segments.py --our my_data/mapped/*_avgps.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--our', nargs='+', required=True, help='наши CSV в формате AV-GPS')
    ap.add_argument('--repo', default=str(ROOT / 'ho_lln' / 'repo'))
    ap.add_argument('--configs', default=None, help='папка configs (по умолчанию из клона)')
    ap.add_argument('--json', default=str(ROOT / 'my_data' / 'reports' / 'segments_dataset2.json'))
    args = ap.parse_args()

    repo = Path(args.repo).resolve()
    sys.path.insert(0, str(repo))
    from src.utils.config import load_project_config       # noqa: PLC0415
    from src.data.segment_trajectories import (            # noqa: PLC0415
        segment_single_dataset, summarize_segmented_dataset)

    cfg_dir = Path(args.configs) if args.configs else repo / 'configs'
    config = load_project_config(cfg_dir)

    frames = [pd.read_csv(p) for p in args.our]
    merged = pd.concat(frames, ignore_index=True)
    print(f'файлов {len(frames)}, строк {len(merged)}')
    if 'Hobbs' in merged.columns:
        print(f'сбросов Hobbs: {int((merged["Hobbs"].diff() < 0).sum())}')
    if 'Clock Date' in merged.columns:
        print(f'разных дат: {merged["Clock Date"].nunique()}')

    seg = segment_single_dataset(merged, dataset_key='dataset2', role='external', config=config)
    out_json = Path(args.json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    summary = summarize_segmented_dataset(seg, dataset_key='dataset2', role='external',
                                          output_path=out_json, config=config)
    # функция автора только заполняет поле output_path, файл не пишет
    payload = asdict(summary)
    payload['segments'] = [
        {'segment_id': str(k), 'rows': int(v)}
        for k, v in seg.groupby('segment_id').size().items()
    ]
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')

    print(f'\nсегментов: {summary.segment_count}')
    print(f'границы по причинам: {summary.boundary_reason_counts}')
    print(seg.groupby('segment_id').agg(
        rows=('segment_id', 'size'),
        attacks=('Data Type', lambda s: int(pd.to_numeric(s, errors='coerce').fillna(0).sum())),
    ).to_string())
    print(f'\nсводка: {out_json}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

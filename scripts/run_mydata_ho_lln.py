#!/usr/bin/env python3
"""
run_mydata_ho_lln.py -- прогон HO-LLN на своих логах как на внешнем наборе.

Конвейер HO-LLN жёстко привязан к именам файлов AV-GPS и к каталогу проекта,
поэтому клон репозитория не трогаем, а собираем рядом рабочую песочницу:

  ho_lln/mydata_run/
    configs/            копия configs/ из клона
    data/raw/
      AV-GPS-Dataset-1.csv              данные автора (обучение и внутренний тест)
      AV-GPS-Dataset-1-Normal-Data.csv  данные автора (эталон нормы)
      AV-GPS-Dataset-3.csv              данные автора (онлайн-кейс)
      AV-GPS-Dataset-2.csv              НАШИ логи в формате AV-GPS
    results/, data/interim, data/processed

Код запускается из клона (..\\repo\\main.py), но корень проекта определяется по
каталогу configs, поэтому все артефакты пишутся в песочницу.

Примеры:
  # только подготовить песочницу
  python scripts/run_mydata_ho_lln.py --our my_data/mapped/<flight>_avgps.csv --prepare-only
  # полный прогон (обучение на данных автора, оценка на наших)
  python scripts/run_mydata_ho_lln.py --our my_data/mapped/*_avgps.csv
  # переиспользовать готовый чекпойнт (dataset1 в песочнице тот же, что в клоне)
  python scripts/run_mydata_ho_lln.py --our my_data/mapped/*_avgps.csv --reuse-checkpoint
"""
from __future__ import annotations

import argparse
import glob
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

AUTHOR_FILES = ['AV-GPS-Dataset-1.csv', 'AV-GPS-Dataset-1-Normal-Data.csv', 'AV-GPS-Dataset-3.csv']
STEPS = ['step1', 'step2', 'step3', 'step4', 'step5', 'step6', 'step7',
         'step8', 'step9', 'step10', 'step11', 'step12', 'step13']


def expand(paths: list[str]) -> list[Path]:
    """Раскрывает маски вида my_data/mapped/*_avgps.csv в существующие файлы.

    PowerShell не раскрывает маски для внешних программ, поэтому это делает glob.
    Несуществующие пути молча отбрасываются: prepare() сам скажет, что файлов нет.
    """
    out: list[Path] = []
    for p in paths:
        hits = glob.glob(p)
        if hits:
            out.extend(Path(h) for h in hits)
        else:
            out.append(Path(p))
    return [p for p in out if p.exists()]


def prepare(repo: Path, work: Path, ours: list[Path]) -> None:
    cfg_src, cfg_dst = repo / 'configs', work / 'configs'
    raw = work / 'data' / 'raw'
    cfg_dst.mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)
    for f in cfg_src.glob('*.yaml'):
        shutil.copy2(f, cfg_dst / f.name)
    for name in AUTHOR_FILES:
        src = repo / 'data' / 'raw' / name
        if not src.exists():
            raise SystemExit(f'нет файла автора: {src}\n'
                             f'положите четыре CSV AV-GPS в {repo / "data" / "raw"}')
        shutil.copy2(src, raw / name)
    if not ours:
        raise SystemExit('не найдено ни одного нашего CSV; укажите --our')
    frames = [pd.read_csv(p) for p in ours]
    merged = pd.concat(frames, ignore_index=True)
    if 'Data Type' not in merged.columns:
        merged['Data Type'] = 0
        print('в наших данных нет разметки: все строки помечены как норма (Data Type=0), '
              'метрики качества будут пустыми, останется доля строк выше порога')
    merged.to_csv(raw / 'AV-GPS-Dataset-2.csv', index=False)
    print(f'песочница: {work}')
    print(f'  наши строки в Dataset-2: {len(merged)} из {len(ours)} файлов')
    print(f'  доля атаки в наших данных: {float(merged["Data Type"].mean()):.3f}')


def reuse_checkpoint(repo: Path, work: Path) -> bool:
    src = repo / 'results' / 'models' / 'proposed_best.pt'
    if not src.exists():
        print(f'чекпойнт не найден: {src}; шаг 12 обучит модель заново')
        return False
    dst = work / 'results' / 'models'
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst / 'proposed_best.pt')
    print(f'чекпойнт скопирован из {src}')
    return True


def run_steps(repo: Path, work: Path, steps: list[str], device: str) -> int:
    main_py = repo / 'main.py'
    for step in steps:
        print(f'\n===== {step} =====', flush=True)
        proc = subprocess.run([sys.executable, str(main_py), '--mode', step, '--device', device],
                              cwd=str(work))
        if proc.returncode != 0:
            print(f'\nшаг {step} завершился с кодом {proc.returncode}')
            return proc.returncode
    return 0


def report(work: Path) -> None:
    tables = work / 'results' / 'tables'
    print('\n=== итог ===')
    for name in ('dataset1_main_comparison.csv', 'dataset2_external_comparison.csv',
                 'dataset3_online_case_study.csv'):
        p = tables / name
        if p.exists():
            print(f'\n{name}:')
            print(pd.read_csv(p).to_string(index=False))
    summ = tables / 'step13_proposed_experiment_summary.json'
    if summ.exists():
        d = json.loads(summ.read_text(encoding='utf-8'))
        print(f"\nстатус: {d.get('final_status')}, "
              f"порог theta={d.get('selected_threshold')}, "
              f"настойчивость N_p={d.get('selected_persistence')}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--our', nargs='+', required=True,
                    help='наши CSV в формате AV-GPS (один или несколько, можно маску)')
    ap.add_argument('--repo', default=str(ROOT / 'ho_lln' / 'repo'))
    ap.add_argument('--work', default=str(ROOT / 'ho_lln' / 'mydata_run'))
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--steps', default=','.join(STEPS),
                    help='какие шаги выполнять (по умолчанию все)')
    ap.add_argument('--prepare-only', action='store_true')
    ap.add_argument('--reuse-checkpoint', action='store_true',
                    help='взять готовый чекпойнт клона и пропустить обучение')
    args = ap.parse_args()

    repo, work = Path(args.repo).resolve(), Path(args.work).resolve()
    ours = expand(args.our)
    prepare(repo, work, ours)
    if args.prepare_only:
        return 0

    steps = [s.strip() for s in args.steps.split(',') if s.strip()]
    if args.reuse_checkpoint and reuse_checkpoint(repo, work):
        steps = [s for s in steps if s != 'step12']

    code = run_steps(repo, work, steps, args.device)
    report(work)
    return code


if __name__ == '__main__':
    raise SystemExit(main())

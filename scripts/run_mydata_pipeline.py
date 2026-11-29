#!/usr/bin/env python3
"""
run_mydata_pipeline.py -- один вход для всей цепочки прогона на своих логах.

Порядок шагов повторяет my_data/README.md, но запускается одной командой и
останавливается на первой ошибке:

  1. inspect    осмотр CSV: кодировка, разделитель, частота, метки, чего не хватает
  2. map        черновик карты колонок по отчёту инспектора (если карты ещё нет)
  3. avgps      конвертация в формат AV-GPS (вход HO-LLN)
  4. segments   проверка, на сколько сегментов разрежется склейка полётов
  5. windows    окна физической согласованности (вход uav_gnss_triage)
  6. readiness  проверка, сколько признаков uav на месте
  7. ho         прогон HO-LLN в песочнице ho_lln/mydata_run
  8. e6         сокращённый E6 (если нет полного эталонного набора автора)
  9. compare    сводное сравнение в Markdown

Примеры:
  # посмотреть, что внутри файлов, ничего не конвертируя
  python scripts/run_mydata_pipeline.py --map my_data/mapped/avgps_map.json --steps inspect
  # вся цепочка, обучение HO-LLN заново
  python scripts/run_mydata_pipeline.py --map my_data/mapped/avgps_map.json
  # вся цепочка, но с готовым чекпойнтом автора (быстро, без обучения)
  python scripts/run_mydata_pipeline.py --map my_data/mapped/avgps_map.json --reuse-checkpoint
  # без uav (если нужен только HO-LLN)
  python scripts/run_mydata_pipeline.py --map my_data/mapped/avgps_map.json --skip e6,readiness
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

ALL_STEPS = ['inspect', 'map', 'avgps', 'segments', 'windows', 'readiness', 'ho', 'e6', 'compare']


def run(title: str, cmd: list[str], check: bool = True) -> int:
    print(f'\n{"=" * 78}\n== {title}\n{"=" * 78}', flush=True)
    print(' '.join(str(c) for c in cmd), flush=True)
    proc = subprocess.run([sys.executable] + cmd, cwd=str(ROOT))
    if proc.returncode != 0 and check:
        print(f'\nшаг "{title}" завершился с кодом {proc.returncode}', file=sys.stderr)
    return proc.returncode


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--raw', default='my_data/raw', help='папка с исходными CSV')
    ap.add_argument('--map', default='my_data/mapped/avgps_map.json', help='карта колонок')
    ap.add_argument('--mapped', default='my_data/mapped', help='куда писать AV-GPS CSV')
    ap.add_argument('--features', default='my_data/features', help='куда писать окна')
    ap.add_argument('--reports', default='my_data/reports', help='куда писать отчёты')
    ap.add_argument('--ref', default='my_data/ref/t1_windows.csv',
                    help='эталонные окна автора для uav (source=sih)')
    ap.add_argument('--steps', default='all',
                    help=f'через запятую; доступно: {", ".join(ALL_STEPS)}; all = все')
    ap.add_argument('--skip', default='', help='шаги, которые нужно пропустить')
    ap.add_argument('--reuse-checkpoint', action='store_true',
                    help='взять готовый чекпойнт автора и не обучать HO-LLN заново')
    ap.add_argument('--time-column', default=None, help='переопределить колонку времени')
    args = ap.parse_args()

    raw = Path(args.raw)
    if not raw.exists():
        print(f'нет папки с данными: {raw}\nположите CSV туда и повторите запуск', file=sys.stderr)
        return 2
    if raw.is_file():
        raw = raw.parent
    csvs = sorted([p for p in raw.glob('*.csv')])
    if not csvs:
        print(f'в {raw} нет CSV', file=sys.stderr)
        return 2

    steps = ALL_STEPS if args.steps.strip().lower() == 'all' else \
        [s.strip() for s in args.steps.split(',') if s.strip()]
    skip = {s.strip() for s in args.skip.split(',') if s.strip()}
    unknown = [s for s in steps if s not in ALL_STEPS]
    if unknown:
        print(f'неизвестные шаги: {unknown}; доступно: {ALL_STEPS}', file=sys.stderr)
        return 2
    steps = [s for s in steps if s not in skip]

    mapped = Path(args.mapped)
    reports = Path(args.reports)
    features = Path(args.features)
    mapped.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)

    print(f'файлов в {raw}: {len(csvs)}')
    for p in csvs:
        print(f'  {p.name} ({p.stat().st_size / 1e6:.1f} MB)')

    if (any(s in steps for s in ('avgps', 'windows', 'ho'))
            and 'map' not in steps and not Path(args.map).exists()):
        print(f'\nнет карты колонок {args.map}\n'
              f'сделайте черновик по отчёту инспектора и проверьте его:\n'
              f'  python scripts/mydata_make_map.py --inspect {reports / "inspect.json"} '
              f'--out {args.map}\n'
              f'полный шаблон со всеми полями: scripts/avgps_map.example.json\n'
              f'или добавьте шаг map в --steps, чтобы черновик создался сам', file=sys.stderr)
        return 2

    code = 0
    if 'inspect' in steps:
        cmd = ['scripts/mydata_inspect.py', '--in', args.raw,
               '--out', str(reports / 'inspect.json')]
        if len(csvs) == 1:
            # один файл: печатаем диапазоны колонок, по ним проверяется карта
            cmd.append('--columns')
        code = run('inspect', cmd)
        if code != 0:
            return code

    if 'map' in steps:
        if Path(args.map).exists():
            print(f'карта колонок уже есть: {args.map}')
        else:
            # черновик по отчёту инспектора: заполняет только точные совпадения
            run('map', ['scripts/mydata_make_map.py',
                        '--inspect', str(reports / 'inspect.json'),
                        '--out', args.map], check=False)
            if not Path(args.map).exists():
                print(f'черновик карты не создан; заполните {args.map} вручную '
                      f'(образец: scripts/avgps_map.example.json)', file=sys.stderr)
                return 2
            print(f'\nчерновик карты записан: {args.map}')
            print('проверьте его глазами и запустите команду снова. Неверное '
                  'соответствие колонок даёт правдоподобные, но ложные метрики: '
                  'сверяйте диапазоны значений с выводом инспектора.')
            return 2

    if 'avgps' in steps:
        cmd = ['scripts/mydata_to_avgps.py', '--in', args.raw, '--map', args.map,
               '--out', str(mapped), '--layout', 'per-file']
        if args.time_column:
            cmd += ['--time-column', args.time_column]
        code = run('avgps', cmd)
        if code != 0:
            return code

    if 'segments' in steps:
        ours = sorted(str(p) for p in mapped.glob('*_avgps.csv'))
        if ours:
            # проверка склейки: сколько сегментов увидит HO-LLN в наших полётах
            run('segments', ['scripts/check_segments.py', '--our'] + ours
                + ['--json', str(reports / 'segments_dataset2.json')], check=False)
        else:
            print(f'в {mapped} нет *_avgps.csv; шаг segments пропущен', file=sys.stderr)

    if 'windows' in steps:
        cmd = ['scripts/mydata_to_windows.py', '--in', args.raw, '--map', args.map,
               '--out', str(features)]
        if args.time_column:
            cmd += ['--time-column', args.time_column]
        code = run('windows', cmd)
        if code != 0:
            return code

    if 'readiness' in steps:
        # проверка готовности не критична: её падение не должно рвать прогон
        run('readiness', ['scripts/mydata_uav_readiness.py', '--real', str(features),
                          '--ref', args.ref, '--json', str(reports / 'uav_readiness.json')],
            check=False)

    if 'ho' in steps:
        ours = sorted(str(p) for p in mapped.glob('*_avgps.csv'))
        if not ours:
            print(f'в {mapped} нет *_avgps.csv; шаг avgps не выполнялся?', file=sys.stderr)
            return 2
        cmd = ['scripts/run_mydata_ho_lln.py', '--our'] + ours
        if args.reuse_checkpoint:
            cmd.append('--reuse-checkpoint')
        code = run('ho_lln', cmd)
        if code != 0:
            return code

    if 'e6' in steps:
        # --allow-reduced передаём всегда: локально эталонного набора автора нет.
        # Если полный набор подложить в --ref, флаг ни на что не влияет.
        cmd = ['scripts/uav_e6_mini.py', '--ref', args.ref, '--real', str(features),
               '--out', str(reports / 'uav_mini'), '--allow-reduced']
        # сокращённый режим может отказаться работать: это предупреждение, а не сбой цепочки
        run('e6 (сокращённый)', cmd, check=False)

    if 'compare' in steps:
        tables = ROOT / 'ho_lln' / 'mydata_run' / 'results' / 'tables'
        cmd = ['scripts/compare_runs.py', '--out', str(reports / 'compare.md')]
        if tables.exists():
            cmd += ['--ho-lln', str(tables)]
        if (reports / 'uav_mini').exists():
            cmd += ['--uav', str(reports / 'uav_mini')]
        if (reports / 'segments_dataset2.json').exists():
            cmd += ['--segments', str(reports / 'segments_dataset2.json')]
        code = run('compare', cmd)

    print(f'\n{"=" * 78}')
    print(f'готово. отчёты: {reports}')
    for name in ('compare.md', 'uav_readiness.json', 'inspect.json'):
        p = reports / name
        if p.exists():
            print(f'  {p}')
    print('данные HO-LLN: ho_lln/mydata_run/results/tables/dataset2_external_comparison.csv')
    return code


if __name__ == '__main__':
    raise SystemExit(main())

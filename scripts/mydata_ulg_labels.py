#!/usr/bin/env python3
"""
mydata_ulg_labels.py -- пошаговые метки атак из xlsx рядом с логами PX4.

Откуда берутся метки:
  В `dataReal` рядом с каждым `.ulg` лежит папка `<имя>_OPT (0)` с файлом
  `<имя>_OPT (0).xlsx`. В нём по листу на канал (hDOP, numSats, position_ и т.д.),
  а в каждом листе колонки:
    time_usec        время в микросекундах, совпадает с таймстампами .ulg
    Attack_status    NORMAL / GPS_SPOOFING / GPS_JAMMING / WEATHER_ANOMALY
    Response_code    0 норма, 1 глушение, 3 спуфинг, 7 погодная аномалия
    Level_detection  1..4, уровень тревоги
    Entropy_*        внутренние величины детектора, для нас не нужны

  Метки пишутся на каждой проверке детектора (около 10 Гц), поэтому их можно
  приклеить к отсчётам лога по времени без эвристик.

Что делает скрипт:
  * читает xlsx без openpyxl (его нет в окружении) через zipfile и разбор XML;
  * берёт лист, где есть Attack_status;
  * пишет `<имя>_labels.csv` с колонками timestamp_us, attack_status,
    response_code, level_detection, label, is_anomaly;
  * печатает сводку по классам и границы интервалов атаки.

Классы атак по умолчанию: GPS_SPOOFING, GPS_JAMMING и WEATHER_ANOMALY. Все три
считаются аномалией относительно NORMAL, но семейство сохраняется отдельно:
  GPS_SPOOFING   -> spoof
  GPS_JAMMING    -> gps_degrade
  WEATHER_ANOMALY -> gps_degrade
Так метки ложатся на семейства эталонного набора автора (spoof, gps_degrade,
sensor_fault, nominal). Если нужны только атаки на ГНСС, передайте
`--attack-classes GPS_SPOOFING,GPS_JAMMING`.

Примеры:
  python scripts/mydata_ulg_labels.py --in "dataReal/2 асинхронные атаки" --out my_data/ulg/labels
  python scripts/mydata_ulg_labels.py --xlsx "dataReal/1 нормальный полет/02.08.22/log_322_2022-8-2-19-29-10_OPT (0)/log_322_2022-8-2-19-29-10_OPT (0).xlsx" --out my_data/ulg/labels
  python scripts/mydata_ulg_labels.py --in dataReal --out my_data/ulg/labels --attack-classes GPS_SPOOFING
"""
from __future__ import annotations

import argparse
import re
import sys
import zipfile
from pathlib import Path

import pandas as pd

DEFAULT_ATTACK = ('GPS_SPOOFING', 'GPS_JAMMING', 'WEATHER_ANOMALY')
NORMAL = ('NORMAL',)

# Семейства атак в терминах эталонного набора автора (uav_gnss_triage):
# spoof, gps_degrade, sensor_fault, nominal. Погодная аномалия и глушение
# деградируют ГНСС, поэтому обе попадают в gps_degrade.
FAMILY = {
    'NORMAL': 'nominal',
    'GPS_SPOOFING': 'spoof',
    'GPS_JAMMING': 'gps_degrade',
    'WEATHER_ANOMALY': 'gps_degrade',
}


# --------------------------------------------------------------- xlsx без openpyxl
def _sheet_files(z: zipfile.ZipFile) -> list[tuple[str, str]]:
    """[(имя листа, путь внутри архива)] в порядке книги."""
    wb = z.read('xl/workbook.xml').decode('utf-8', errors='replace')
    names = re.findall(r'<sheet[^>]*name="([^"]+)"', wb)
    rels = {}
    if 'xl/_rels/workbook.xml.rels' in z.namelist():
        rx = z.read('xl/_rels/workbook.xml.rels').decode('utf-8', errors='replace')
        for m in re.finditer(r'<Relationship[^>]*Id="([^"]+)"[^>]*Target="([^"]+)"', rx):
            rels[m.group(1)] = m.group(2)
    rid = re.findall(r'<sheet[^>]*r:id="([^"]+)"', wb)
    out = []
    for i, name in enumerate(names):
        target = rels.get(rid[i]) if i < len(rid) else None
        if target:
            path = target.lstrip('/')
            if not path.startswith('xl/'):
                path = 'xl/' + path
        else:
            path = f'xl/worksheets/sheet{i + 1}.xml'
        out.append((name, path))
    return out


def _shared_strings(z: zipfile.ZipFile) -> list[str]:
    if 'xl/sharedStrings.xml' not in z.namelist():
        return []
    x = z.read('xl/sharedStrings.xml').decode('utf-8', errors='replace')
    return [re.sub(r'<[^>]+>', '', m) for m in re.findall(r'<si>(.*?)</si>', x, re.S)]


def _read_sheet(z: zipfile.ZipFile, path: str, ss: list[str]) -> pd.DataFrame:
    """Лист -> DataFrame. Значения только через <v>; строки через sharedStrings."""
    if path not in z.namelist():
        return pd.DataFrame()
    xml = z.read(path).decode('utf-8', errors='replace')
    rows = []
    for r in re.findall(r'<row[^>]*>(.*?)</row>', xml, re.S):
        cells = {}
        for m in re.finditer(r'<c r="([A-Z]+)\d+"([^>]*)>(.*?)</c>', r, re.S):
            col, attrs, body = m.group(1), m.group(2), m.group(3)
            v = re.search(r'<v>(.*?)</v>', body, re.S)
            val = v.group(1) if v else ''
            if 't="s"' in attrs and val != '':
                try:
                    val = ss[int(val)]
                except (ValueError, IndexError):
                    pass
            cells[col] = val
        rows.append(cells)
    if not rows:
        return pd.DataFrame()

    def col_index(name: str) -> int:
        n = 0
        for ch in name:
            n = n * 26 + (ord(ch) - ord('A') + 1)
        return n - 1

    header = rows[0]
    cols = sorted(header, key=col_index)
    names = [header[c] or f'col{c}' for c in cols]
    data = [[row.get(c, '') for c in cols] for row in rows[1:]]
    return pd.DataFrame(data, columns=names)


def read_xlsx_labels(path: str | Path) -> pd.DataFrame:
    """Читает первый лист, где есть Attack_status, и возвращает таблицу меток."""
    path = Path(path)
    with zipfile.ZipFile(path) as z:
        ss = _shared_strings(z)
        for name, sp in _sheet_files(z):
            df = _read_sheet(z, sp, ss)
            if df.empty or 'Attack_status' not in df.columns:
                continue
            out = pd.DataFrame()
            if 'time_usec' not in df.columns:
                raise KeyError(f'{path.name}, лист {name}: нет колонки time_usec')
            out['timestamp_us'] = pd.to_numeric(df['time_usec'], errors='coerce')
            out['attack_status'] = df['Attack_status'].astype(str).str.strip()
            for src, dst in (('Response_code', 'response_code'),
                             ('Level_detection', 'level_detection')):
                if src in df.columns:
                    out[dst] = pd.to_numeric(df[src], errors='coerce')
            out = out.dropna(subset=['timestamp_us'])
            out = out[out['attack_status'] != ''].reset_index(drop=True)
            out.attrs['sheet'] = name
            return out
    raise KeyError(f'{path.name}: ни на одном листе нет Attack_status')


# --------------------------------------------------------------- метки
def make_labels(df: pd.DataFrame, attack_classes: tuple[str, ...]) -> pd.DataFrame:
    out = df.copy()
    status = out['attack_status'].str.upper().str.strip()
    attack = set(c.upper() for c in attack_classes)
    out['label'] = status.isin(attack).astype(int)
    out['is_anomaly'] = (~status.isin(NORMAL)).astype(int)
    out['family'] = [FAMILY.get(s, 'unknown') for s in status]
    return out


def summarize(lab: pd.DataFrame) -> dict:
    info = {'rows': int(len(lab)),
            'classes': {str(k): int(v) for k, v in lab['attack_status'].value_counts().items()},
            'families': {str(k): int(v) for k, v in lab['family'].value_counts().items()},
            'attack_rows': int(lab['label'].sum()),
            'attack_frac': round(float(lab['label'].mean()), 4) if len(lab) else 0.0,
            'duration_s': round(float((lab['timestamp_us'].max() -
                                       lab['timestamp_us'].min()) / 1e6), 2) if len(lab) > 1 else 0.0}
    if lab['label'].any():
        first = lab.loc[lab['label'] == 1, 'timestamp_us'].min()
        last = lab.loc[lab['label'] == 1, 'timestamp_us'].max()
        t0 = lab['timestamp_us'].min()
        info['attack_window_s'] = [round(float((first - t0) / 1e6), 2),
                                   round(float((last - t0) / 1e6), 2)]
    return info


def collect(path: Path) -> list[Path]:
    """xlsx с метками: файлы `*_OPT (0).xlsx`, а не сводные `Анализ срабатываний`."""
    if path.is_file():
        return [path]
    files = [p for p in sorted(path.rglob('*.xlsx'))
             if 'OPT' in p.stem and 'Анализ' not in p.name]
    return files


def label_stem(path: Path) -> str:
    """Имя лога без суффикса `_OPT (0)`."""
    stem = path.stem
    return re.sub(r'_OPT \(\d+\)$', '', stem)


def normalize_name(name: str) -> str:
    """Имя без регистра и пунктуации: `log_393-...` и `log_393_...` совпадут.

    В `dataReal` часть xlsx лежит в отдельной папке анализа и названа с
    подчёркиваниями вместо дефисов и пробелов, поэтому точного имени мало.
    """
    s = name.lower()
    s = re.sub(r'_opt \(\d+\)$', '', s)
    s = re.sub(r'_labels$', '', s)
    return re.sub(r'[^0-9a-zа-яё]+', '', s)


def match_label_file(labels_dir: Path, ulg_stem: str, suffix: str) -> Path | None:
    """Ищет `<ulg_stem><suffix>`: точное имя, затем нормализованное.

    Нормализованное совпадение требует общего префикса не короче 12 символов,
    иначе короткие имена вроде `log_1` склеятся с `log_10`.
    """
    exact = labels_dir / f'{ulg_stem}{suffix}'
    if exact.exists():
        return exact
    target = normalize_name(ulg_stem)
    if not target:
        return None
    best, best_score = None, -1
    for p in labels_dir.glob(f'*{suffix}'):
        n = normalize_name(p.stem)
        if not n:
            continue
        if n == target:
            return p
        common = 0
        for a, b in zip(n, target):
            if a != b:
                break
            common += 1
        if common >= 12 and (n.startswith(target) or target.startswith(n)):
            if common > best_score:
                best, best_score = p, common
    return best


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--in', dest='inp', help='папка с логами (ищет *OPT (0).xlsx)')
    src.add_argument('--xlsx', help='один файл xlsx')
    ap.add_argument('--out', required=True, help='папка для CSV с метками')
    ap.add_argument('--attack-classes', default=','.join(DEFAULT_ATTACK),
                    help='какие статусы считать аномалией (по умолчанию '
                         'GPS_SPOOFING,GPS_JAMMING,WEATHER_ANOMALY)')
    args = ap.parse_args()

    attack = tuple(c.strip() for c in args.attack_classes.split(',') if c.strip())
    files = collect(Path(args.inp or args.xlsx))
    if not files:
        print('не найдено xlsx с метками', file=sys.stderr)
        return 1

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    ok = 0
    for f in files:
        try:
            raw = read_xlsx_labels(f)
        except Exception as e:                              # noqa: BLE001
            print(f'[{f.name}] ОШИБКА: {type(e).__name__}: {e}')
            continue
        lab = make_labels(raw, attack)
        dst = outdir / f'{label_stem(f)}_labels.csv'
        lab.to_csv(dst, index=False)
        info = summarize(lab)
        ok += 1
        print(f'[{f.name}]')
        print(f'  лист {raw.attrs.get("sheet")}, строк {info["rows"]}, '
              f'длительность {info["duration_s"]} с')
        print(f'  классы: {info["classes"]}')
        print(f'  семейства: {info["families"]}')
        print(f'  атака: {info["attack_rows"]} строк ({info["attack_frac"]:.1%})'
              + (f', интервал {info["attack_window_s"][0]}..{info["attack_window_s"][1]} с'
                 if 'attack_window_s' in info else ''))
        print(f'  записано: {dst}')

    print(f'\nготово {ok} из {len(files)}')
    return 0 if ok else 2


if __name__ == '__main__':
    raise SystemExit(main())

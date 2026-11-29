#!/usr/bin/env python3
"""
make_report_pdf.py - собрать PDF отчёта из Markdown.

Отчёт сначала превращается в самодостаточный HTML (картинки в base64), затем
печатается headless-браузером (Chrome или Edge) в PDF. По умолчанию вёрстка
делается по ГОСТ 7.32-2017: Times New Roman 14 пт, интервал 1.5, поля
30/15/20/20 мм, абзацный отступ 1.25 см, выравнивание по ширине, номера страниц
внизу по центру, каждый раздел с новой страницы, подписи таблиц слева над
таблицей, подписи рисунков по центру под рисунком.

Примеры:
  python scripts/make_report_pdf.py
  python scripts/make_report_pdf.py --md my_data/reports/report_mydata_vs_author.md
  python scripts/make_report_pdf.py --all
  python scripts/make_report_pdf.py --no-gost
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pymupdf

from make_report_html import DEFAULT_MD, render

CHROME_CANDIDATES = (
    r'C:\Program Files\Google\Chrome\Application\chrome.exe',
    r'C:\Program Files (x86)\Google\Chrome\Application\chrome.exe',
    r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe',
    r'C:\Program Files\Microsoft\Edge\Application\msedge.exe',
    '/usr/bin/google-chrome',
    '/usr/bin/chromium',
    '/usr/bin/chromium-browser',
)

# Шесть отчётов: исходник -> готовый PDF.
REPORTS = (
    ('reports/src/01_ho_lln_spoofing.md', 'reports/01_ho_lln_spoofing.pdf'),
    ('reports/src/02_uav_gnss_triage.md', 'reports/02_uav_gnss_triage.pdf'),
    ('reports/src/03_rnn_anomaly_detection.md', 'reports/03_rnn_anomaly_detection.pdf'),
    ('reports/src/04_lightweight_privacy.md', 'reports/04_lightweight_privacy.pdf'),
    ('reports/src/05_carla_gnss_spoofing.md', 'reports/05_carla_gnss_spoofing.pdf'),
    ('my_data/reports/report_mydata_vs_author.md', 'reports/06_mydata_vs_author.pdf'),
)

# Вёрстка по ГОСТ 7.32-2017.
GOST_CSS = """
@page { size: A4; margin: 20mm 15mm 20mm 30mm; }
html { background: #fff; }
body { margin: 0; padding: 0; background: #fff; color: #000;
       font-family: "Times New Roman", Times, serif;
       font-size: 14pt; line-height: 1.5; text-align: justify;
       hyphens: auto; -webkit-hyphens: auto; }
h1 { font-size: 16pt; font-weight: bold; text-align: center;
     margin: 0 0 18pt; line-height: 1.5; page-break-after: avoid; }
h2 { font-size: 14pt; font-weight: bold; text-align: left;
     margin: 0 0 12pt; line-height: 1.5; text-indent: 1.25cm;
     page-break-before: always; page-break-after: avoid; }
h2.first-h2 { page-break-before: auto; }
h3 { font-size: 14pt; font-weight: bold; margin: 12pt 0 6pt;
     text-indent: 1.25cm; line-height: 1.5; page-break-after: avoid; }
p { margin: 0; text-indent: 1.25cm; orphans: 2; widows: 2; }
p.cap-tab { text-indent: 0; text-align: left; margin: 12pt 0 4pt;
            page-break-after: avoid; }
/* подпись продолжения приклеена к остатку таблицы обёрткой tbl-keep:
   Chrome переносит их вместе и не оставляет подпись в низу листа */
p.cap-tab.cont { margin-top: 0; }
/* остаток таблицы всегда начинает новую страницу - иначе после разреза
   вёрстка сдвигается и следующий проход режет таблицу ещё раз */
div.tbl-next { page-break-before: always; }
p.cap-tab.cont-start { page-break-before: always; margin-top: 0; }
p.cap-fig { text-indent: 0; text-align: center; margin: 6pt 0 12pt; }
ul, ol { margin: 0 0 6pt 1.25cm; padding-left: 1.25cm; }
li { text-indent: 0; margin: 0; }
table { width: 100%; border-collapse: collapse; margin: 4pt 0 12pt;
        font-size: 12pt; line-height: 1.15; page-break-inside: auto; }
/* широкие таблицы (6+ колонок) иначе не влезают в поля и Chrome печатает
   весь документ в уменьшенном масштабе */
table.wide { font-size: 10pt; }
table.wide td.brk, table.wide th.brk { overflow-wrap: anywhere; }
/* короткая таблица целиком на одной странице: не оставлять одну строку
   на следующем листе без подписи */
table.keep { page-break-inside: avoid; }
div.tbl-keep { page-break-inside: avoid; }
th, td { border: 1px solid #000; padding: 2pt 4pt; text-align: left;
         vertical-align: top; text-indent: 0; }
th { font-weight: bold; background: none; }
tr { page-break-inside: avoid; }
img { max-width: 100%; display: block; margin: 10pt auto 4pt;
      page-break-inside: avoid; }
pre { font-family: "Courier New", monospace; font-size: 12pt; line-height: 1.0;
      border: 1px solid #000; padding: 6pt; margin: 6pt 0 10pt;
      white-space: pre-wrap; word-wrap: break-word; page-break-inside: avoid; }
code { font-family: "Courier New", monospace; font-size: 12pt; }
blockquote { margin: 6pt 0 6pt 1.25cm; padding: 0; border: none; }
hr { border: none; border-top: 1px solid #000; margin: 6pt 0; }
a { color: #000; text-decoration: none; }
/* overflow-wrap:break-word не сжимает колонки (в отличие от anywhere),
   но не даёт длинному токену вылезти за страницу и включить масштабирование.
   Ячейкам с длинными токенами (пути, имена пакетов) разрешаем рвать слово:
   иначе колонка распирает таблицу и Chrome печатает всё в уменьшенном виде. */
p, li, dt, dd, td, th { overflow-wrap: break-word; }
td.brk, th.brk { overflow-wrap: anywhere; }
pre, code { overflow-wrap: anywhere; }
"""

# Прежняя вёрстка: убираем серый фон страницы и внешние отступы карточки,
# оставляем поля @page. Иначе браузер печатает «лист на листе».
PRINT_CSS = """
html { background: #fff; }
body { max-width: none; margin: 0; padding: 0; background: #fff; }
a { color: inherit; text-decoration: none; }
"""


def find_browser() -> str:
    for p in CHROME_CANDIDATES:
        if Path(p).exists():
            return p
    for name in ('chrome', 'chromium', 'msedge'):
        found = shutil.which(name)
        if found:
            return found
    raise SystemExit('не найден Chrome или Edge для печати PDF')


def toc_entries(text: str):
    """Строки содержания: (номер строки, чистый заголовок).

    Строка может быть обычным текстом или markdown-ссылкой [Название](#якорь).
    """
    lines = text.split('\n')
    start = None
    for i, l in enumerate(lines):
        if re.match(r'^##\s+СОДЕРЖАНИЕ\s*$', l.strip(), re.I):
            start = i + 1
            break
    if start is None:
        return []
    out = []
    for i in range(start, len(lines)):
        l = lines[i]
        if l.startswith('#'):
            break
        s = l.strip()
        if not s or s.startswith('-') or set(s) <= set('-—–_ '):
            continue
        if s.endswith('\\'):
            s = s[:-1].rstrip()
        m = re.match(r'^\[(.+)\]\(#[^)]*\)$', s)
        if m:
            s = m.group(1)
        title = s.strip().rstrip('.').strip()
        if len(title) < 3:
            continue
        out.append((i, title))
    return out


def normalize(s: str) -> str:
    s = s.replace('\u00ad', '').replace('\u2011', '-').replace('\u2013', '-')
    s = s.replace('\u2014', '-').replace('\u00a0', ' ')
    return re.sub(r'\s+', ' ', s).strip().lower()


def heading_lines(pdf_path: Path):
    """Для каждой страницы - строки, целиком набранные полужирным (заголовки)."""
    doc = pymupdf.open(pdf_path)
    out = []
    for page in doc:
        lines = []
        for block in page.get_text('dict')['blocks']:
            for line in block.get('lines', []):
                spans = [s for s in line['spans'] if s['text'].strip()]
                if not spans:
                    continue
                bold = all('bold' in s['font'].lower() or (s['flags'] & 16)
                           for s in spans)
                mono = any('courier' in s['font'].lower() for s in spans)
                if bold and not mono:
                    txt = ''.join(s['text'] for s in spans)
                    lines.append(normalize(txt))
        out.append([l for l in lines if len(l) > 3])
    doc.close()
    return out


def squash(s: str) -> str:
    """Убрать пробелы и мягкие переносы, чтобы сравнивать заголовки без вёрстки."""
    return re.sub(r'[\s\u00ad]+', '', s).replace('-', '')


def find_pages(pdf_path: Path, titles) -> dict:
    """Для каждого заголовка - номер страницы (1-based), где он напечатан.

    Ищем только среди строк, набранных как заголовки: в тексте параграфов те же
    слова встречаются как ссылки на раздел и дают ложные попадания.
    Заголовок, перенесённый на две строки, склеивается из двух строк.
    """
    pages = heading_lines(pdf_path)

    found = {}
    from_page = 0
    for title in titles:
        key = squash(normalize(title))
        if not key:
            continue
        keys = [key]
        bare = squash(re.sub(r'^\d+(?:\.\d+)*\.?\s+', '', normalize(title)))
        if bare and bare != key and len(bare) >= 12:
            keys.append(bare)
        for n in range(from_page, len(pages)):
            lines = pages[n]
            hit = False
            for i, l in enumerate(lines):
                cands = [l]
                if i + 1 < len(lines):
                    cands.append(l + ' ' + lines[i + 1])
                for c in cands:
                    c2 = squash(c)
                    if not c2:
                        continue
                    for k in keys:
                        if c2.startswith(k) or (k.startswith(c2) and len(c2) >= 12):
                            hit = True
                            break
                    if hit:
                        break
                if hit:
                    break
            if hit:
                found[title] = n + 1
                from_page = n
                break
    return found


def add_toc_pages(text: str, pages: dict) -> tuple[str, int]:
    """Дописать номера страниц в строки содержания (точечный заполнитель)."""
    lines = text.split('\n')
    done = 0
    for i, title in toc_entries(text):
        n = pages.get(title)
        if not n:
            continue
        l = lines[i]
        lead = len(l) - len(l.lstrip())
        body = l.strip()
        tail = '\\' if body.endswith('\\') else ''
        if tail:
            body = body[:-1].rstrip()
        if re.search(r'\.{2,}\s*\d{1,3}$', body):
            continue
        width = max(6, 92 - len(body))
        lines[i] = ' ' * lead + body + ' ' + '.' * width + ' ' + str(n) + tail
        done += 1
    return '\n'.join(lines), done



def mark_break_cells(doc: str, limit: int = 14) -> str:
    """Пометить ячейки таблиц с длинными токенами (пути, имена пакетов).

    Только им разрешено рвать слово: иначе такая колонка распирает таблицу,
    страница становится шире листа и Chrome печатает документ в уменьшенном
    масштабе (14 пт превращаются в 10).
    """
    def cell(m):
        tag, attrs, body = m.group(1), m.group(2), m.group(3)
        if 'class=' in attrs:
            return m.group(0)
        text = re.sub(r'<[^>]+>', '', body)
        if any(len(w) > limit for w in text.split()):
            return '<%s class="brk"%s>%s</%s>' % (tag, attrs, body, tag)
        return m.group(0)
    return re.sub(r'<(td|th)([^>]*)>(.*?)</\1>', cell, doc, flags=re.S)


def tag_wide_tables(doc: str) -> str:
    """Пометить таблицы: широкие (6+ колонок) и те, что стоит держать целиком."""
    def repl(m):
        table = m.group(0)
        rows = len(re.findall(r'<tr>', table))
        cols = 0
        first = re.search(r'<tr>(.*?)</tr>', table, re.S)
        if first:
            cols = len(re.findall(r'<t[hd][ >]', first.group(1)))
        cls = []
        if cols >= 6:
            cls.append('wide')
        if rows <= 12:
            cls.append('keep')
        if not cls:
            return table
        return table.replace('<table>', '<table class="%s">' % ' '.join(cls), 1)
    return re.sub(r'<table>.*?</table>', repl, doc, flags=re.S)


def wrap_kept_tables(doc: str) -> str:
    """Держать короткую таблицу вместе с подписью на одной странице.

    `page-break-after: avoid` у подписи Chrome соблюдает не всегда: тогда
    подпись остаётся в низу листа, а таблица уезжает на следующий без подписи.
    Обёртка с `page-break-inside: avoid` переносит их вместе.
    """
    def repl(m):
        cap, table = m.group(1), m.group(2)
        if 'keep' not in table[:80]:
            return m.group(0)
        return '<div class="tbl-keep">%s%s</div>' % (cap, table)
    return re.sub(r'(<p class="cap-tab[^"]*">.*?</p>\s*)(<table[^>]*>.*?</table>)',
                  repl, doc, flags=re.S)


def apply_gost(doc: str) -> str:
    """Заменить вёрстку на ГОСТ и разметить подписи таблиц и рисунков."""
    doc = re.sub(r'<style>.*?</style>', '<style>' + GOST_CSS + '</style>',
                 doc, count=1, flags=re.S)
    # подпись таблицы: слева, без отступа
    doc = re.sub(r'<p>(\s*Таблица\s+\d+\s*[-–—])', r'<p class="cap-tab">\1', doc)
    # продолжение таблицы: тоже слева, без отступа
    doc = re.sub(r'<p>(\s*Продолжение таблицы\s+\d+)', r'<p class="cap-tab">\1', doc)
    # подпись рисунка: по центру, без отступа
    doc = re.sub(r'<p>(\s*Рисунок\s+\d+\s*[-–—])', r'<p class="cap-fig">\1', doc)
    # первый раздел остаётся на первой странице, остальные - с новой
    doc = re.sub(r'<h2(\s|>)', r'<h2 class="first-h2"\1', doc, count=1)
    doc = doc.replace('</style>', TOC_CSS + '</style>', 1)
    doc = tag_wide_tables(doc)
    doc = mark_break_cells(doc)
    doc = wrap_kept_tables(doc)
    doc = rebuild_toc(doc)
    return doc


TOC_CSS = """
div.toc { margin: 0 0 12pt; }
p.toc-line { display: flex; align-items: flex-end; text-align: left;
             text-indent: 0; margin: 0; font-size: 12pt; line-height: 1.28; }
p.toc-line.l1 { padding-left: 1.25cm; }
p.toc-line .toc-t { flex: 0 1 auto; }
p.toc-line .toc-d { flex: 1 1 auto; border-bottom: 1px dotted #000;
                    margin: 0 4pt 0.32em; min-width: 12pt; }
p.toc-line .toc-n { flex: 0 0 auto; }
"""


def split_toc_line(s: str):
    """'4.1. Название ...... 6' -> ('4.1. Название', '6')."""
    m = re.search(r'^(.*?)[\s.]*\.{2,}\s*(\d{1,3})\s*$', s)
    if m:
        return m.group(1).strip(), m.group(2)
    return s.strip(), ''


def rebuild_toc(doc: str) -> str:
    """Пересобрать содержание в ровные строки с отточием и номером справа.

    В исходном Markdown содержание - это один абзац с переносами строк, и при
    выравнивании по ширине подпункты разъезжаются. Здесь каждая строка
    становится отдельной строкой с отточием.
    """
    m = re.search(r'<h2[^>]*>\s*(?:СОДЕРЖАНИЕ|Содержание)\s*</h2>', doc)
    if not m:
        return doc
    end = doc.find('<h2', m.end())
    if end < 0:
        return doc
    block = doc[m.end():end]
    block = re.sub(r'<hr\s*/?>', '', block)
    if not block.strip():
        return doc

    items = []
    if '<ol>' in block:
        body = re.sub(r'^\s*<ol>\s*', '', block.strip())
        body = re.sub(r'\s*</ol>\s*$', '', body)
        for i, li in enumerate(re.findall(r'<li>(.*?)</li>', body, re.S), 1):
            parts = [' '.join(p.split()) for p in re.split(r'<br\s*/?>|\n', li)]
            parts = [p for p in parts if p]
            if not parts:
                continue
            items.append((0, f'{i}. {parts[0]}'))
            items.extend((1, p) for p in parts[1:])
    else:
        body = re.sub(r'^\s*<p>\s*', '', block.strip())
        body = re.sub(r'\s*</p>\s*$', '', body)
        for p in re.split(r'<br\s*/?>|\n', body):
            p = ' '.join(p.split())
            if not p:
                continue
            level = 1 if re.match(r'^\d+\.\d+', p) else 0
            items.append((level, p))

    if not items:
        return doc

    out = ['<div class="toc">']
    for level, text in items:
        title, page = split_toc_line(text)
        if not title:
            continue
        cls = 'toc-line l1' if level else 'toc-line'
        out.append(f'<p class="{cls}"><span class="toc-t">{title}</span>'
                   f'<span class="toc-d"></span>'
                   f'<span class="toc-n">{page}</span></p>')
    out.append('</div>\n')
    return doc[:m.end()] + '\n'.join(out) + doc[end:]



def _table_rows(table_html: str):
    """Разобрать таблицу: (атрибуты, шапка, список строк тела)."""
    m = re.match(r'<table([^>]*)>(.*?)</table>', table_html, re.S)
    if not m:
        return None
    attrs, inner = m.group(1), m.group(2)
    thead = re.search(r'<thead>.*?</thead>', inner, re.S)
    tbody = re.search(r'<tbody>(.*?)</tbody>', inner, re.S)
    if not tbody:
        return None
    rows = re.findall(r'<tr[^>]*>.*?</tr>', tbody.group(1), re.S)
    return attrs, (thead.group(0) if thead else ''), rows


def _cell_key(s) -> str:
    """Ключ ячейки для сравнения: только буквы и цифры, нижний регистр."""
    if s is None:
        return ''
    return re.sub(r'[^0-9a-zа-яё]', '', str(s).lower())


def _first_table_on_page(page, top_y: float):
    """Таблица, с которой начинается страница (над ней нет текста), или None."""
    try:
        found = page.find_tables().tables
    except Exception:
        return None
    if not found:
        return None
    table = min(found, key=lambda t: t.bbox[1])
    if table.bbox[1] > top_y + 10:
        return None
    above = [b for b in page.get_text('dict')['blocks']
             if b['bbox'][3] < table.bbox[1] - 2 and b.get('lines')]
    if above:
        return None
    return table


def _row_first_cell(row_html: str) -> str:
    """Текст первой ячейки строки таблицы (без разметки)."""
    m = re.search(r'<t[hd][^>]*>(.*?)</t[hd]>', row_html, re.S)
    return m.group(1) if m else ''


def _last_row_cut(page, bottom: float) -> bool:
    """Последняя строка таблицы на странице обрезана её нижним полем."""
    try:
        found = page.find_tables().tables
    except Exception:
        return False
    if not found:
        return False
    table = max(found, key=lambda t: t.bbox[3])
    rows = table.rows
    if not rows:
        return False
    return rows[-1].bbox[3] >= bottom - 6


def split_one_table(doc: str, pdf_path: Path) -> tuple[str, int]:
    """Разделить таблицу, перенесённую на новую страницу, подписью продолжения.

    Возвращает новый HTML и число разрезов (0 - резать нечего). За один вызов
    обрабатывается первая найденная перенесённая таблица: после разреза вёрстка
    меняется, поэтому вызывающий делает ещё один проход печати.
    """
    tables = list(re.finditer(r'<table[^>]*>.*?</table>', doc, re.S))
    if not tables:
        return doc, 0
    top_y = 20 * 72 / 25.4
    bottom = 841.89 - top_y
    pdf = pymupdf.open(pdf_path)
    try:
        pages = list(pdf)
        for idx, page in enumerate(pages):
            found = _first_table_on_page(page, top_y)
            if found is None:
                continue
            # первые ячейки строк, попавших в начало страницы; пустые
            # полосы (обрезанная высокая ячейка) не считаем
            page_cells = [k for k in (_cell_key(r[0] if r else '')
                                      for r in found.extract()[1:]) if k]
            if not page_cells:
                continue
            # если на предыдущем листе строка разрезана полем, она должна
            # уехать на новую страницу целиком
            shift = 1 if idx and _last_row_cut(pages[idx - 1], bottom) else 0
            for m in tables:
                parsed = _table_rows(m.group(0))
                if not parsed:
                    continue
                attrs, thead, rows = parsed
                cells = [_cell_key(_row_first_cell(r)) for r in rows]
                k = len(page_cells)
                j = None
                for start in range(len(cells) - k + 1):
                    if cells[start:start + k] == page_cells:
                        j = start
                        break
                if j is None:
                    # запасной путь: страница начинается с обрывка ячейки,
                    # разрезанной переносом строки через границу листа
                    page_text = ''.join(page_cells)
                    pos = ''.join(cells).find(page_text) if len(page_text) >= 6 else -1
                    if pos >= 0:
                        acc = 0
                        for i, c in enumerate(cells):
                            if acc >= pos:
                                j = i
                                break
                            acc += len(c)
                        else:
                            j = len(cells)
                if j is None:
                    continue
                j -= shift
                if j <= 0:
                    # таблица начинается с первой строки: подпись уже выше
                    continue
                head = doc[:m.start()]
                cap = None
                for cm in re.finditer(r'(?:Продолжение таблицы|Таблица)\s+(\d+)', head):
                    cap = cm.group(1)
                if not cap:
                    continue
                part_a = ('<table%s>%s<tbody>%s</tbody></table>'
                          % (attrs, thead, ''.join(rows[:j])))
                part_b = ('<table%s>%s<tbody>%s</tbody></table>'
                          % (attrs, thead, ''.join(rows[j:])))
                cont = ('\n<p class="cap-tab cont">Продолжение таблицы %s</p>\n'
                        % cap)
                tail = ('<div class="tbl-keep tbl-next">%s%s</div>'
                        % (cont, part_b))
                return doc[:m.start()] + part_a + tail + doc[m.end():], 1
    finally:
        pdf.close()
    return doc, 0


def stamp_page_numbers(pdf_path: Path) -> int:
    """Проставить номера страниц внизу по центру, Times New Roman 12 пт."""
    doc = pymupdf.open(pdf_path)
    size = 12
    for i, page in enumerate(doc, start=1):
        text = str(i)
        width = pymupdf.get_text_length(text, fontname='tiro', fontsize=size)
        x = (page.rect.width - width) / 2
        y = page.rect.height - 40
        page.insert_text((x, y), text, fontname='tiro', fontsize=size,
                         color=(0, 0, 0))
    doc.saveIncr()
    n = doc.page_count
    doc.close()
    return n


def build(md_path: Path, pdf_path: Path, gost: bool = True) -> int:
    if not md_path.exists():
        print(f'нет файла: {md_path}', file=sys.stderr)
        return 1

    text = md_path.read_text(encoding='utf-8-sig')
    entries = toc_entries(text) if gost else []
    tmp_md = md_path.parent / (md_path.stem + '.toc_tmp.md')

    # Первый проход: без номеров страниц, только чтобы узнать, где разделы.
    if entries:
        rc = _render_pdf(md_path, pdf_path, gost)
        if rc != 0:
            return rc
        pages = find_pages(pdf_path, [t for _, t in entries])
        new_text, done = add_toc_pages(text, pages)
        if done:
            tmp_md.write_text(new_text, encoding='utf-8', newline='\n')
            rc = _render_pdf(tmp_md, pdf_path, gost)
            tmp_md.unlink(missing_ok=True)
            if rc != 0:
                return rc
            print(f'номеров страниц в содержании: {done} из {len(entries)}')
            return 0
        tmp_md.unlink(missing_ok=True)
        print('номера страниц в содержании не проставлены', file=sys.stderr)
        return 0

    return _render_pdf(md_path, pdf_path, gost)


def _print_html(doc: str, out_pdf: Path, browser: str) -> int:
    """Напечатать HTML в PDF тем же headless-браузером."""
    with tempfile.TemporaryDirectory(prefix='report_pdf_') as tmp:
        tmp_html = Path(tmp) / 'report.html'
        tmp_html.write_text(doc, encoding='utf-8', newline='\n')
        out = Path(tmp) / 'report.pdf'
        cmd = [browser, '--headless', '--disable-gpu', '--no-sandbox',
               '--no-pdf-header-footer',
               f'--print-to-pdf={out}', tmp_html.as_uri()]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        if res.returncode != 0 or not out.exists():
            print(res.stdout[-2000:], file=sys.stderr)
            print(res.stderr[-2000:], file=sys.stderr)
            print('Chrome не собрал PDF', file=sys.stderr)
            return 1
        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(out), str(out_pdf))
    return 0


def fit_tables(doc: str, browser: str) -> str:
    """Разрезать таблицы, уехавшие на новую страницу, подписями продолжения.

    Один разрез меняет вёрстку ниже, поэтому после каждой правки документ
    печатается заново и проверяется ещё раз (не больше 12 проходов).
    """
    tmp = Path(tempfile.gettempdir()) / 'fit_tables.pdf'
    for _ in range(12):
        if _print_html(doc, tmp, browser) != 0:
            break
        doc2, n = split_one_table(doc, tmp)
        if not n:
            break
        doc = doc2
    tmp.unlink(missing_ok=True)
    return doc


def _render_pdf(md_path: Path, pdf_path: Path, gost: bool) -> int:
    doc, stats = render(md_path)
    if gost:
        doc = apply_gost(doc)
    else:
        doc = doc.replace('</style>', f'{PRINT_CSS}</style>', 1)
    if stats['broken']:
        print(f'ВНИМАНИЕ: ссылки без якоря: {stats["broken"]}', file=sys.stderr)

    browser = find_browser()
    if gost:
        doc = fit_tables(doc, browser)
    rc = _print_html(doc, pdf_path, browser)
    if rc != 0:
        return rc

    size = pdf_path.stat().st_size
    if size < 10_000:
        print(f'ВНИМАНИЕ: подозрительно маленький PDF ({size} байт)', file=sys.stderr)
        return 1

    pages = stamp_page_numbers(pdf_path) if gost else 0
    print(f'картинок встроено: {stats["images"]}')
    print(f'заголовков с якорем: {stats["anchors"]}, ссылок содержания: '
          f'{stats["refs"]}')
    suffix = f', страниц: {pages}' if gost else ''
    print(f'pdf: {pdf_path} ({size / 1e6:.2f} МБ{suffix})')
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--md', default=str(DEFAULT_MD), help='входной Markdown')
    ap.add_argument('--pdf', default=None, help='выходной PDF (по умолчанию рядом с md)')
    ap.add_argument('--all', action='store_true', help='собрать все шесть отчётов')
    ap.add_argument('--no-gost', action='store_true', help='вёрстка без ГОСТ')
    args = ap.parse_args()

    gost = not args.no_gost

    if args.all:
        bad = 0
        for md, pdf in REPORTS:
            print('=== ' + Path(md).name)
            if build(Path(md), Path(pdf), gost) != 0:
                bad += 1
        return 1 if bad else 0

    md_path = Path(args.md)
    pdf_path = Path(args.pdf) if args.pdf else md_path.with_suffix('.pdf')
    return build(md_path, pdf_path, gost)


if __name__ == '__main__':
    raise SystemExit(main())

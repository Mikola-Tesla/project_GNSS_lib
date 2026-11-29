#!/usr/bin/env python3
"""
make_report_docx.py -- собрать отчёт `report_mydata_vs_author.md` в Word (.docx).

Зачем. HTML и PDF удобны для чтения, но для сдачи нужен редактируемый Word.
Pandoc не требуется: Markdown разбирается здесь же, а таблицы, рисунки и код
переносятся в настоящие объекты Word, поэтому ничего не «плывёт» при открытии
на другой машине.

Что делает:
  1. читает Markdown отчёта и разбирает его на блоки: заголовки, абзацы, списки,
     таблицы, блоки кода, рисунки;
  2. собирает документ A4 с полями, колонтитулом и нумерацией страниц;
  3. таблицы делает фиксированной ширины под полосу набора, с повтором шапки на
     новой странице, поэтому широкие таблицы не вылезают за поля. Ширина колонок
     считается по тексту, но не уже самого длинного слова в шапке: иначе Word
     переносит заголовок посреди слова. Шрифт таблицы подбирается автоматически,
     чтобы минимальные ширины колонок уложились в полосу;
  4. содержание вставляет полем TOC и сразу собирает его через Word COM, поэтому
     в готовом файле уже стоят номера страниц; F9 обновляет вручную;
  5. блоки команд переносит в таблицу-рамку, каждая строка отдельным абзацем:
     перенос длинной команды виден по отступу продолжения;
  6. рисунки вставляет из `my_data/figs` в масштабе под полосу набора.

Пример:
  python scripts/make_report_docx.py
  python scripts/make_report_docx.py --md my_data/reports/report_mydata_vs_author.md
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MD = ROOT / 'my_data' / 'reports' / 'report_mydata_vs_author.md'

BODY_FONT = 'Segoe UI'
MONO_FONT = 'Consolas'
BODY_SIZE = Pt(10.5)
TABLE_SIZE = Pt(9)
TABLE_SIZE_WIDE = Pt(8)
CODE_SIZE = Pt(8)
ACCENT = RGBColor(0x1F, 0x3B, 0x73)

USABLE_CM = 17.2          # A4 21 см минус поля 2.0 слева и 1.8 справа
IMG_MAX_CM = 16.4


# --------------------------------------------------------------- inline-разметка
TOKEN = re.compile(r'(`[^`]+`|\*\*[^*]+\*\*|\[[^\]]+\]\([^)]*\))')


def add_runs(par, text: str, size: Pt | None = None, bold: bool = False,
             color: RGBColor | None = None, keep_numbers: bool = False) -> None:
    """Раскладывает строку на run-ы: `код`, **жирный**, [текст](ссылка).

    keep_numbers=True склеивает пробелы внутри чисел неразрывными: нужно в
    таблицах, где узкая колонка иначе рвёт «180 485» на две строки. В обычном
    тексте пробелы остаются обычными, чтобы поиск по числу работал.
    """
    source = nb(text) if keep_numbers else text
    for part in TOKEN.split(source):
        if not part:
            continue
        run = None
        if part.startswith('`') and part.endswith('`') and len(part) > 2:
            run = par.add_run(part[1:-1])
            run.font.name = MONO_FONT
            run.font.size = Pt((size or BODY_SIZE).pt - 1)
        elif part.startswith('**') and part.endswith('**') and len(part) > 4:
            run = par.add_run(part[2:-2])
            run.bold = True
            run.font.size = size or BODY_SIZE
        elif part.startswith('['):
            label = re.match(r'\[([^\]]+)\]', part).group(1)
            run = par.add_run(label)
            run.font.size = size or BODY_SIZE
            run.font.color.rgb = ACCENT
        else:
            run = par.add_run(part)
            run.font.size = size or BODY_SIZE
        if bold:
            run.bold = True
        if color is not None:
            run.font.color.rgb = color


def plain(text: str) -> str:
    """Текст без разметки: нужен для оценки ширины колонки."""
    text = re.sub(r'`([^`]*)`', r'\1', text)
    text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)
    text = re.sub(r'\[([^\]]+)\]\([^)]*\)', r'\1', text)
    return text.strip()


NBSP = '\u00a0'


def nb(text: str) -> str:
    """Неразрывные пробелы там, где перенос портит число или знак.

    «180 485» и «8.7 %» иначе рвутся по пробелу, и в узкой колонке число
    разъезжается на две строки. Внутри `кода` пробелы не трогаем: там это
    часть строки, которую переносить нельзя.
    """
    out = []
    for part in re.split(r'(`[^`]+`)', text):
        if part.startswith('`') and part.endswith('`') and len(part) > 2:
            out.append(part)
            continue
        s = re.sub(r'(?<=\d)[ \u00a0](?=\d)', NBSP, part)
        s = re.sub(r'(?<=\d)[ \u00a0](?=%)', NBSP, s)
        s = re.sub(r'(?<=\d)[ \u00a0](?=(м|см|кг|Гц|с|ч|МБ|ГБ)\b)', NBSP, s)
        s = re.sub(r'(?<=\d)[ \u00a0](?=[–-][ ]?\d)', NBSP, s)
        out.append(s)
    return ''.join(out)


def tokens(text: str) -> list[str]:
    """Слова для оценки минимальной ширины: NBSP не считается разделителем."""
    return [t for t in re.split(r'[ \t]+', plain(text)) if t]


# --------------------------------------------------------------- разбор Markdown
def split_row(line: str) -> list[str]:
    cells = line.strip().strip('|').split('|')
    return [c.strip() for c in cells]


def is_sep_row(line: str) -> bool:
    return bool(re.fullmatch(r'\|[\s:|-]+\|', line.strip())) and '-' in line


def parse_blocks(lines: list[str]) -> list[dict]:
    blocks: list[dict] = []
    i = 0
    n = len(lines)
    while i < n:
        raw = lines[i]
        s = raw.strip()
        if not s:
            i += 1
            continue
        if s.startswith('```'):
            lang = s[3:].strip()
            i += 1
            code: list[str] = []
            while i < n and not lines[i].strip().startswith('```'):
                code.append(lines[i].rstrip())
                i += 1
            i += 1
            blocks.append({'t': 'code', 'lang': lang, 'lines': code})
            continue
        if s.startswith('### '):
            blocks.append({'t': 'h3', 'text': s[4:].strip()})
            i += 1
            continue
        if s.startswith('## '):
            blocks.append({'t': 'h2', 'text': s[3:].strip()})
            i += 1
            continue
        if s.startswith('# '):
            blocks.append({'t': 'h1', 'text': s[2:].strip()})
            i += 1
            continue
        img = re.fullmatch(r'!\[([^\]]*)\]\(([^)]+)\)', s)
        if img:
            blocks.append({'t': 'img', 'alt': img.group(1), 'src': img.group(2)})
            i += 1
            continue
        if s.startswith('|'):
            rows: list[list[str]] = []
            while i < n and lines[i].strip().startswith('|'):
                if not is_sep_row(lines[i]):
                    rows.append(split_row(lines[i]))
                i += 1
            blocks.append({'t': 'table', 'rows': rows})
            continue
        m_ul = re.match(r'[-*]\s+(.*)$', s)
        m_ol = re.match(r'(\d+)\.\s+(.*)$', s)
        if m_ul or m_ol:
            items: list[dict] = []
            while i < n:
                cur = lines[i]
                cs = cur.strip()
                if not cs:
                    break
                mu = re.match(r'[-*]\s+(.*)$', cs)
                mo = re.match(r'(\d+)\.\s+(.*)$', cs)
                if mu:
                    items.append({'num': None, 'text': mu.group(1)})
                    i += 1
                elif mo:
                    items.append({'num': int(mo.group(1)), 'text': mo.group(2)})
                    i += 1
                elif cur.startswith('  ') and items:
                    items[-1]['text'] += ' ' + cs
                    i += 1
                else:
                    break
            ordered = any(it['num'] is not None for it in items)
            blocks.append({'t': 'list', 'ordered': ordered, 'items': items})
            continue
        # абзац: строки до пустой или до начала другого блока
        buf = [s]
        i += 1
        while i < n:
            if buf[-1].endswith('\\'):
                break                      # жёсткий перенос Markdown
            nxt = lines[i]
            ns = nxt.strip()
            if not ns:
                break
            if (ns.startswith(('#', '|', '![', '```'))
                    or re.match(r'[-*]\s', ns) or re.match(r'\d+\.\s', ns)):
                break
            buf.append(ns)
            i += 1
        blocks.append({'t': 'p', 'text': ' '.join(x[:-1] if x.endswith('\\') else x
                                                  for x in buf)})
    return blocks


# --------------------------------------------------------------- низкоуровневый XML
def shade(cell_or_par, hex_fill: str) -> None:
    el = cell_or_par._tc if hasattr(cell_or_par, '_tc') else cell_or_par._p
    pr = el.get_or_add_tcPr() if hasattr(el, 'get_or_add_tcPr') else el.get_or_add_pPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), hex_fill)
    pr.append(shd)


def repeat_header(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    hdr = OxmlElement('w:tblHeader')
    trPr.append(hdr)
    cant = OxmlElement('w:cantSplit')
    trPr.append(cant)


def fixed_layout(table, widths_cm: list[float]) -> None:
    tbl = table._tbl
    tblPr = tbl.tblPr
    layout = OxmlElement('w:tblLayout')
    layout.set(qn('w:type'), 'fixed')
    tblPr.append(layout)
    tblW = OxmlElement('w:tblW')
    tblW.set(qn('w:w'), str(int(sum(widths_cm) * 567)))
    tblW.set(qn('w:type'), 'dxa')
    tblPr.append(tblW)
    mar = OxmlElement('w:tblCellMar')
    for edge, val in (('top', 30), ('left', 70), ('bottom', 30), ('right', 70)):
        e = OxmlElement(f'w:{edge}')
        e.set(qn('w:w'), str(val))
        e.set(qn('w:type'), 'dxa')
        mar.append(e)
    tblPr.append(mar)
    for j, w in enumerate(widths_cm):
        for cell in table.columns[j].cells:
            cell.width = Cm(w)
    table.autofit = False


def word_width_cm(word: str, size_pt: float, bold: bool = True) -> float:
    """Оценка ширины слова в сантиметрах для Segoe UI.

    Коэффициент 0.62 для жирного набора с запасом: без него Word переносит
    слово посреди заголовка («Спутнико / в»).
    """
    k = 0.62 if bold else 0.55
    return len(word) * k * size_pt / 28.35 + 0.30


def min_col_cm(rows: list[list[str]], size_pt: float) -> list[float]:
    """Минимум по колонке: самое длинное слово в шапке и в теле."""
    ncol = max(len(r) for r in rows)
    out = []
    for j in range(ncol):
        words = []
        for ri, r in enumerate(rows):
            if j >= len(r):
                continue
            cell = plain(nb(r[j]))
            if not cell:
                continue
            if ri == 0:
                words.extend(tokens(cell))
            else:
                # в теле слово может быть длинным идентификатором, но их можно
                # переносить по дефису, поэтому берём только короткие
                words.extend(w for w in tokens(cell) if len(w) <= 14)
        longest = max(words, key=len) if words else 'xxxx'
        out.append(max(1.35, word_width_cm(longest, size_pt)))
    return out


def col_widths(rows: list[list[str]], usable: float, size_pt: float) -> list[float]:
    """Ширина колонок: пропорционально тексту, но не уже минимума по словам."""
    ncol = max(len(r) for r in rows)
    weights = []
    for j in range(ncol):
        body = [len(plain(nb(r[j]))) if j < len(r) else 0 for r in rows[1:]] or [4]
        body.sort()
        typical = body[int(len(body) * 0.75)] if body else 4
        # заголовок задаёт вес по самому длинному слову: иначе короткая колонка
        # с длинной подписью («Доля верных вердиктов») растягивается впустую
        head_words = tokens(plain(nb(rows[0][j]))) if j < len(rows[0]) else []
        head = max((len(w) for w in head_words), default=4)
        weights.append(max(4, min(typical, 34), head * 1.05))
    total = sum(weights)
    widths = [usable * w / total for w in weights]
    floors = min_col_cm(rows, size_pt)
    for _ in range(8):
        deficit = sum(max(0.0, floors[k] - widths[k]) for k in range(ncol))
        if deficit <= 0.01:
            break
        donors = [k for k in range(ncol) if widths[k] > floors[k] + 0.01]
        excess = sum(widths[k] - floors[k] for k in donors)
        if not donors or excess <= 0:
            break
        widths = [floors[k] if widths[k] < floors[k] else
                  widths[k] - deficit * (widths[k] - floors[k]) / excess
                  for k in range(ncol)]
    return widths


def add_toc_field(par) -> None:
    """Поле TOC: Word сам соберёт содержание с номерами страниц и точками.

    Сразу после сборки файла поле обновляется через Word COM (refresh_fields),
    поэтому в готовом файле лежит уже собранное содержание, а не заготовка.
    """
    begin = OxmlElement('w:r')
    fc = OxmlElement('w:fldChar')
    fc.set(qn('w:fldCharType'), 'begin')
    begin.append(fc)
    par._p.append(begin)

    instr_run = OxmlElement('w:r')
    instr = OxmlElement('w:instrText')
    instr.set(qn('xml:space'), 'preserve')
    instr.text = ' TOC \\o "2-3" \\h \\z \\u '
    instr_run.append(instr)
    par._p.append(instr_run)

    sep = OxmlElement('w:r')
    fc2 = OxmlElement('w:fldChar')
    fc2.set(qn('w:fldCharType'), 'separate')
    sep.append(fc2)
    par._p.append(sep)

    placeholder = OxmlElement('w:r')
    t = OxmlElement('w:t')
    t.text = 'Содержание обновится при открытии файла (F9)'
    placeholder.append(t)
    par._p.append(placeholder)

    end = OxmlElement('w:r')
    fc3 = OxmlElement('w:fldChar')
    fc3.set(qn('w:fldCharType'), 'end')
    end.append(fc3)
    par._p.append(end)


def code_borders(table) -> None:
    """Тонкая рамка вокруг блока команд и узкие поля ячейки."""
    tblPr = table._tbl.tblPr
    borders = OxmlElement('w:tblBorders')
    for edge in ('top', 'left', 'bottom', 'right'):
        e = OxmlElement(f'w:{edge}')
        e.set(qn('w:val'), 'single')
        e.set(qn('w:sz'), '4')
        e.set(qn('w:space'), '0')
        e.set(qn('w:color'), 'DDE1E6')
        borders.append(e)
    tblPr.append(borders)
    mar = OxmlElement('w:tblCellMar')
    for edge, val in (('top', 0), ('left', 130), ('bottom', 0), ('right', 90)):
        e = OxmlElement(f'w:{edge}')
        e.set(qn('w:w'), str(val))
        e.set(qn('w:type'), 'dxa')
        mar.append(e)
    tblPr.append(mar)
    tblW = OxmlElement('w:tblW')
    tblW.set(qn('w:w'), str(int(USABLE_CM * 567)))
    tblW.set(qn('w:type'), 'dxa')
    tblPr.append(tblW)


def add_page_footer(section) -> None:
    par = section.footer.paragraphs[0]
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = par.add_run()
    run.font.size = Pt(8.5)
    run.font.color.rgb = RGBColor(0x60, 0x60, 0x60)
    for code in ('PAGE', 'NUMPAGES'):
        fld = OxmlElement('w:fldSimple')
        fld.set(qn('w:instr'), code)
        r = OxmlElement('w:r')
        t = OxmlElement('w:t')
        t.text = '1'
        r.append(t)
        fld.append(r)
        par._p.append(fld)
        if code == 'PAGE':
            sep = par.add_run(' из ')
            sep.font.size = Pt(8.5)
            sep.font.color.rgb = RGBColor(0x60, 0x60, 0x60)


def setup_styles(doc: Document) -> None:
    normal = doc.styles['Normal']
    normal.font.name = BODY_FONT
    normal.font.size = BODY_SIZE
    normal.element.rPr.rFonts.set(qn('w:eastAsia'), BODY_FONT)
    pf = normal.paragraph_format
    pf.space_after = Pt(4)
    pf.space_before = Pt(0)
    pf.line_spacing = 1.12
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for name, size, before, after in (('Heading 1', 18, 0, 10),
                                      ('Heading 2', 13.5, 14, 6),
                                      ('Heading 3', 11.5, 10, 4)):
        st = doc.styles[name]
        st.font.name = BODY_FONT
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = RGBColor(0x11, 0x11, 0x11)
        st.paragraph_format.space_before = Pt(before)
        st.paragraph_format.space_after = Pt(after)
        st.paragraph_format.keep_with_next = True
        st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT


# --------------------------------------------------------------- сборка документа
def build(md_path: Path, out_path: Path) -> dict:
    text = md_path.read_text(encoding='utf-8')
    lines = text.split('\n')
    blocks = parse_blocks(lines)

    doc = Document()
    setup_styles(doc)
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.PORTRAIT
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.left_margin = Cm(2.0)
    sec.right_margin = Cm(1.8)
    sec.top_margin = Cm(1.8)
    sec.bottom_margin = Cm(1.7)
    add_page_footer(sec)

    stats = {'tables': 0, 'images': 0, 'code': 0, 'missing_img': []}
    in_toc = False
    toc_anchor_seen = False

    for b in blocks:
        kind = b['t']

        if kind == 'h1':
            par = doc.add_paragraph(style='Heading 1')
            add_runs(par, b['text'], size=Pt(18), bold=True)
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER
            in_toc = False
            continue

        if kind in ('h2', 'h3'):
            if b['text'].strip().upper() == 'СОДЕРЖАНИЕ':
                # не заголовок, иначе поле TOC перечисляет само себя
                par = doc.add_paragraph()
                par.paragraph_format.space_before = Pt(4)
                par.paragraph_format.space_after = Pt(8)
                par.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
                run = par.add_run(b['text'])
                run.bold = True
                run.font.size = Pt(13.5)
                in_toc = True
                toc_anchor_seen = True
                add_toc_field(doc.add_paragraph())
                continue
            par = doc.add_paragraph(style='Heading 2' if kind == 'h2' else 'Heading 3')
            size = Pt(13.5 if kind == 'h2' else 11.5)
            add_runs(par, b['text'], size=size, bold=True)
            in_toc = False
            continue

        # пункты содержания из Markdown заменены полем TOC выше
        if in_toc:
            continue

        if kind == 'p':
            if in_toc:
                continue
            par = doc.add_paragraph()
            # подпись таблицы держится со своей таблицей
            if re.match(r'^Таблица \d+ - ', b['text']):
                par.paragraph_format.keep_with_next = True
                par.paragraph_format.space_before = Pt(8)
            if re.match(r'^Рисунок \d+ - ', b['text']):
                par.paragraph_format.space_after = Pt(10)
                par.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
            add_runs(par, b['text'])
            continue

        if kind == 'list':
            for it in b['items']:
                par = doc.add_paragraph()
                par.paragraph_format.left_indent = Cm(0.75)
                par.paragraph_format.first_line_indent = Cm(-0.45)
                par.paragraph_format.space_after = Pt(2)
                par.paragraph_format.tab_stops.add_tab_stop(Cm(0.75))
                marker = f'{it["num"]}.\t' if it['num'] is not None else '•\t'
                mk = par.add_run(marker)
                mk.font.size = BODY_SIZE
                add_runs(par, it['text'])
            continue

        if kind == 'code':
            # Команды кладутся в ячейку таблицы: так вся группа строк лежит на
            # одном сером фоне, а каждая строка команды начинается с нового
            # абзаца. Перенос длинной команды виден по отступу продолжения,
            # иначе перенос не отличить от следующей команды.
            box = doc.add_table(rows=1, cols=1)
            box.autofit = False
            code_borders(box)
            cell = box.cell(0, 0)
            cell.width = Cm(USABLE_CM)
            shade(cell, 'F5F6F8')
            first = True
            for ln in b['lines']:
                par = cell.paragraphs[0] if first else cell.add_paragraph()
                first = False
                pf = par.paragraph_format
                pf.left_indent = Cm(0.55)
                pf.first_line_indent = Cm(-0.55)
                pf.space_before = Pt(0)
                pf.space_after = Pt(0)
                pf.line_spacing = 1.0
                par.alignment = WD_ALIGN_PARAGRAPH.LEFT
                run = par.add_run(ln)
                run.font.name = MONO_FONT
                run.font.size = CODE_SIZE
            cell.paragraphs[0].paragraph_format.space_before = Pt(3)
            cell.paragraphs[-1].paragraph_format.space_after = Pt(3)
            doc.add_paragraph().paragraph_format.space_after = Pt(4)
            stats['code'] += 1
            continue

        if kind == 'img':
            src = (md_path.parent / b['src']).resolve()
            if not src.exists():
                stats['missing_img'].append(b['src'])
                continue
            par = doc.add_paragraph()
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER
            par.paragraph_format.space_before = Pt(8)
            par.paragraph_format.space_after = Pt(2)
            par.paragraph_format.keep_with_next = True
            par.add_run().add_picture(str(src), width=Cm(IMG_MAX_CM))
            stats['images'] += 1
            continue

        if kind == 'table':
            rows = b['rows']
            if not rows:
                continue
            ncol = max(len(r) for r in rows)
            rows = [r + [''] * (ncol - len(r)) for r in rows]
            # размер шрифта: наибольший, при котором минимальные ширины колонок
            # ещё помещаются в полосу набора
            size = TABLE_SIZE
            widths = col_widths(rows, USABLE_CM, size.pt)
            for cand in (TABLE_SIZE, Pt(8.5), TABLE_SIZE_WIDE, Pt(7.5), Pt(7)):
                w = col_widths(rows, USABLE_CM, cand.pt)
                if sum(min_col_cm(rows, cand.pt)) <= USABLE_CM:
                    size, widths = cand, w
                    break
                size, widths = cand, w
            table = doc.add_table(rows=len(rows), cols=ncol)
            table.style = 'Table Grid'
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            fixed_layout(table, widths)
            for ri, row in enumerate(rows):
                for ci, val in enumerate(row):
                    cell = table.cell(ri, ci)
                    cell.text = ''
                    par = cell.paragraphs[0]
                    par.paragraph_format.space_after = Pt(1)
                    par.paragraph_format.space_before = Pt(1)
                    par.paragraph_format.line_spacing = 1.0
                    numeric = bool(re.fullmatch(r'[\d\s.,%+-]+', plain(val) or 'x'))
                    par.alignment = (WD_ALIGN_PARAGRAPH.CENTER if numeric and ci > 0
                                     else WD_ALIGN_PARAGRAPH.LEFT)
                    add_runs(par, val, size=size, bold=(ri == 0),
                             keep_numbers=True)
                    if ri == 0:
                        shade(cell, 'EDEFF2')
                    if len(rows) <= 12 and ri < len(rows) - 1:
                        par.paragraph_format.keep_with_next = True
            repeat_header(table.rows[0])
            for row in table.rows:
                trPr = row._tr.get_or_add_trPr()
                trPr.append(OxmlElement('w:cantSplit'))
            doc.add_paragraph().paragraph_format.space_after = Pt(4)
            stats['tables'] += 1
            continue

    # свойства документа
    doc.core_properties.title = blocks[0]['text'] if blocks and blocks[0]['t'] == 'h1' else md_path.stem
    doc.core_properties.language = 'ru-RU'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    stats['toc'] = toc_anchor_seen
    return stats


def refresh_fields(path: Path) -> str:
    """Открывает файл в Word и обновляет поля: содержание получает номера страниц.

    Без этого шага поле TOC остаётся заготовкой, и при открытии на машине без
    Word номера страниц не появятся. Если Word нет, файл всё равно валиден:
    поле обновится при открытии.
    """
    try:
        import win32com.client as win32
    except Exception:
        return 'нет pywin32, поле TOC обновится при открытии'
    app = None
    try:
        app = win32.DispatchEx('Word.Application')
        app.Visible = False
        app.DisplayAlerts = 0
        doc = app.Documents.Open(str(path))
        doc.Fields.Update()
        for toc in doc.TablesOfContents:
            toc.Update()
        doc.Repaginate()
        pages = doc.ComputeStatistics(2)
        doc.Save()
        doc.Close(False)
        return f'поля обновлены в Word, страниц: {pages}'
    except Exception as exc:                      # noqa: BLE001
        return f'Word не обновил поля: {exc}'
    finally:
        if app is not None:
            try:
                app.Quit()
            except Exception:                     # noqa: BLE001
                pass


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--md', default=str(DEFAULT_MD), help='входной Markdown')
    ap.add_argument('--docx', default=None, help='выходной .docx (по умолчанию рядом с md)')
    args = ap.parse_args()

    md_path = Path(args.md)
    if not md_path.exists():
        print(f'нет файла: {md_path}', file=sys.stderr)
        return 1
    out_path = Path(args.docx) if args.docx else md_path.with_suffix('.docx')

    stats = build(md_path, out_path)
    if stats['missing_img']:
        print(f'ВНИМАНИЕ: нет картинок {stats["missing_img"]}', file=sys.stderr)
    word = refresh_fields(out_path)
    print(f'таблиц: {stats["tables"]}, рисунков: {stats["images"]}, '
          f'блоков кода: {stats["code"]}')
    print(f'содержание найдено: {stats["toc"]}')
    print(word)
    print(f'docx: {out_path} ({out_path.stat().st_size / 1e6:.2f} МБ)')
    return 0 if not stats['missing_img'] else 2


if __name__ == '__main__':
    raise SystemExit(main())

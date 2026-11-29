#!/usr/bin/env python3
"""
make_report_html.py -- собрать отчёт `report_mydata_vs_author.md` в один HTML.

Зачем. Markdown-ссылки на рисунки относительные (`../figs/...`), и любой
просмотрщик, который открывает файл не из папки `my_data/reports`, показывает
битые картинки. Здесь изображения встраиваются в HTML как base64, поэтому файл
открывается откуда угодно и печатается без потерь.

Что делает:
  1. читает Markdown рядом со скриптом-вызовом;
  2. рендерит его через mistune (таблицы, зачёркивание, ссылки);
  3. встраивает все PNG в base64;
  4. проставляет заголовкам якоря в стиле GitHub, чтобы работало содержание;
  5. проверяет, что все ссылки содержания нашли заголовок.

Пример:
  python scripts/make_report_html.py
  python scripts/make_report_html.py --md my_data/reports/report_mydata_vs_author.md
"""
from __future__ import annotations

import argparse
import base64
import re
import sys
import unicodedata
from pathlib import Path
from urllib.parse import unquote

import mistune

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MD = ROOT / 'my_data' / 'reports' / 'report_mydata_vs_author.md'

CSS = """
@page { size: A4; margin: 18mm 16mm; }
html { background: #f3f4f6; }
body { max-width: 210mm; margin: 24px auto; padding: 28px 34px;
       background: #fff; color: #1a1a1a;
       font: 11pt/1.55 "Segoe UI", "DejaVu Sans", Arial, sans-serif; }
h1 { font-size: 20pt; margin: 0 0 14px; }
h2 { font-size: 14.5pt; margin: 28px 0 10px; padding-bottom: 4px;
     border-bottom: 1px solid #d0d7de; page-break-after: avoid; }
h3 { font-size: 12pt; margin: 18px 0 8px; page-break-after: avoid; }
p { margin: 8px 0; text-align: justify; }
code { font: 9.5pt "Consolas", "DejaVu Sans Mono", monospace;
       background: #f3f4f6; padding: 1px 4px; border-radius: 3px; }
pre { background: #f6f8fa; padding: 10px 12px; border-radius: 4px;
      overflow-x: auto; border: 1px solid #e1e4e8; }
pre code { background: none; padding: 0; font-size: 9pt; }
table { border-collapse: collapse; width: 100%; margin: 10px 0;
        font-size: 9pt; page-break-inside: avoid; }
th, td { border: 1px solid #d0d7de; padding: 4px 7px; vertical-align: top; }
th { background: #f3f4f6; text-align: left; }
img { max-width: 100%; display: block; margin: 14px auto 6px; }
hr { border: none; border-top: 1px solid #d0d7de; margin: 22px 0; }
ul, ol { margin: 8px 0 8px 22px; }
blockquote { margin: 10px 0; padding: 6px 12px; border-left: 3px solid #d0d7de;
             background: #fafbfc; color: #333; }
a { color: #1f3b73; }
"""


def slugify(text: str) -> str:
    """Якорь в стиле GitHub: нижний регистр, пунктуация убрана, пробелы в дефисы."""
    text = unicodedata.normalize('NFC', text).lower()
    out = []
    for ch in text:
        if ch.isalnum() or ch in ('-', '_'):
            out.append(ch)
        elif ch.isspace():
            out.append('-')
    return re.sub(r'-{2,}', '-', ''.join(out)).strip('-')


def heading_text(raw: str) -> str:
    """Заголовок без inline-разметки: `код`, *курсив*, [ссылка](...)."""
    s = re.sub(r'`([^`]*)`', r'\1', raw)
    s = re.sub(r'\[([^\]]+)\]\([^)]*\)', r'\1', s)
    s = s.replace('**', '').replace('*', '')
    return s.strip()


def render(md_path: Path) -> tuple[str, dict]:
    """Markdown -> один самодостаточный HTML. Возвращает (документ, статистику).

    Вынесено из main, чтобы этим же кодом собирался PDF (make_report_pdf.py).
    """
    text = md_path.read_text(encoding='utf-8')

    md = mistune.create_markdown(plugins=['table', 'strikethrough', 'url'], escape=False)
    body = md(text)

    # --- изображения: base64, чтобы файл не зависел от папки
    embedded = [0]

    def embed(match: re.Match) -> str:
        src = match.group(1)
        if src.startswith(('data:', 'http://', 'https://')):
            return match.group(0)
        rel = unquote(src)
        path = (md_path.parent / rel.replace('/', '\\')).resolve()
        if not path.exists():
            print(f'ВНИМАНИЕ: нет картинки {src} ({path})', file=sys.stderr)
            return match.group(0)
        mime = 'image/png' if path.suffix.lower() == '.png' else 'image/jpeg'
        data = base64.b64encode(path.read_bytes()).decode('ascii')
        embedded[0] += 1
        return match.group(0).replace(f'src="{src}"', f'src="data:{mime};base64,{data}"')

    body = re.sub(r'<img src="([^"]+)"', embed, body)

    # --- якоря заголовков: порядок h2/h3 в HTML совпадает с порядком в Markdown
    heads = [heading_text(m.group(2))
             for m in re.finditer(r'^(#{2,3}) (.+)$', text, re.M)]
    anchors = [slugify(h) for h in heads]
    seen: dict[str, int] = {}
    unique = []
    for a in anchors:
        if a in seen:
            seen[a] += 1
            unique.append(f'{a}-{seen[a]}')
        else:
            seen[a] = 0
            unique.append(a)

    idx = [0]

    def add_id(match: re.Match) -> str:
        tag, inner = match.group(1), match.group(2)
        i = idx[0]
        idx[0] += 1
        if i >= len(unique):
            return match.group(0)
        return f'<{tag} id="{unique[i]}">{inner}</{tag}>'

    body = re.sub(r'<(h[23])>(.*?)</\1>', add_id, body, flags=re.S)

    # --- проверка содержания: mistune кодирует кириллицу в href, поэтому сверка
    # идёт по раскодированному якорю
    hrefs = [unquote(h) for h in re.findall(r'href="#([^"]+)"', body)]
    have = set(unique)
    broken = [h for h in hrefs if h not in have]
    if broken:
        print(f'ВНИМАНИЕ: ссылки без якоря: {broken}', file=sys.stderr)

    title = re.search(r'^# (.+)$', text, re.M)
    title = heading_text(title.group(1)) if title else md_path.stem
    doc = ('<!doctype html><html lang="ru"><head><meta charset="utf-8">'
           f'<title>{title}</title><style>{CSS}</style></head><body>\n'
           f'{body}</body></html>')
    return doc, {'images': embedded[0], 'anchors': idx[0],
                 'refs': len(hrefs), 'broken': broken}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--md', default=str(DEFAULT_MD), help='входной Markdown')
    ap.add_argument('--html', default=None, help='выходной HTML (по умолчанию рядом с md)')
    args = ap.parse_args()

    md_path = Path(args.md)
    if not md_path.exists():
        print(f'нет файла: {md_path}', file=sys.stderr)
        return 1
    html_path = Path(args.html) if args.html else md_path.with_suffix('.html')

    doc, stats = render(md_path)
    broken = stats['broken']
    if broken:
        print(f'ВНИМАНИЕ: ссылки без якоря: {broken}', file=sys.stderr)
    html_path.write_text(doc, encoding='utf-8', newline='\n')

    print(f'картинок встроено: {stats["images"]}')
    print(f'заголовков с якорем: {stats["anchors"]}, ссылок содержания: {stats["refs"]}, '
          f'битых: {len(broken)}')
    print(f'html: {html_path} ({len(doc) / 1e6:.2f} МБ)')
    return 0 if not broken else 2


if __name__ == '__main__':
    raise SystemExit(main())

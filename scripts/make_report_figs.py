"""Рисунки для отчёта my_data/reports/report_mydata_vs_author.md.

Собирает девять картинок в my_data/figs:
  label_vs_folder.png         метки xlsx внутри каждой папки (рисунок 1)
  ho_lln_subtypes.png         HO-LLN: сеть против невязки по подтипам (рисунок 2)
  e6_reference_and_real.png   E6 на своём эталоне и на своих логах (рисунок 3)
  e6_window_confusion.png     E6: матрица ошибок по окнам (рисунок 4)
  rnn_channels.png            RNN: AUROC по каналам и бейзлайн (рисунок 5)
  lw_mse_distributions.png    lightweight: ошибка реконструкции (рисунок 6)
  lw_auroc_and_alarms.png     lightweight: AUROC по папкам и тревоги (рисунок 7)
  domain_gap_features.png     медианы признаков автор против своих (рисунок 8)
  summary_auroc_by_folder.png сводка трёх детекторов (рисунок 9)

Запуск: python scripts/make_report_figs.py
"""
from pathlib import Path

import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'my_data/reports'
REP = ROOT / 'my_data/reports/lightweight_mydata'
ULG = ROOT / 'my_data/ulg/reports'
FIGS = ROOT / 'my_data/figs'
FIGS.mkdir(parents=True, exist_ok=True)


def rnn_table() -> tuple[pd.DataFrame, str]:
    """AUROC RNN и имя колонки: среднее по зёрнам, если сводка уже собрана.

    Обучение LSTM на CPU не воспроизводится бит-в-бит, поэтому в отчёт идут
    средние по трём зёрнам (`rnn_channels_seeds.csv`). Если сводки ещё нет,
    берётся один прогон из `rnn_channels.csv`.
    """
    seeds = REPORTS / 'rnn_mydata/rnn_channels_seeds.csv'
    if seeds.exists():
        return pd.read_csv(seeds), 'auroc_mean'
    return pd.read_csv(REPORTS / 'rnn_mydata/rnn_channels.csv'), 'auroc'

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.dpi': 160,
})

AUTHOR_THRESHOLD = 3.403265


def fig_label_vs_folder() -> None:
    """Что говорит xlsx внутри каждой папки (рисунок 1)."""
    cats = pd.read_csv(ROOT / 'my_data/ulg/file_categories.csv').set_index('log')['cat']
    order = ['1 нормальный полет', '2 асинхронные атаки', '3 синхронные атаки',
             '4 аномалия гпс', '5. Глушение GPS']
    short = ['норма', 'асинхронные', 'синхронные', 'аномалия\nГПС', 'глушение']
    fams = ['nominal', 'gps_degrade', 'spoof', 'NO_LABELS']
    names = {'nominal': 'nominal', 'gps_degrade': 'gps_degrade',
             'spoof': 'spoof', 'NO_LABELS': 'без метки'}
    colors = {'nominal': '#4a7fa5', 'gps_degrade': '#e59866',
              'spoof': '#c0392b', 'NO_LABELS': '#bdbdbd'}

    rows = []
    for p in sorted((ROOT / 'my_data/ulg/all').glob('*.csv')):
        folder = cats.get(p.stem)
        head = pd.read_csv(p, nrows=0).columns
        if 'family' not in head:
            rows.append({'folder': folder, 'family': 'NO_LABELS', 'n': 1})
            continue
        d = pd.read_csv(p, usecols=['family'])['family'].fillna('NO_LABELS')
        for k, v in d.value_counts().items():
            rows.append({'folder': folder, 'family': k, 'n': int(v)})
    t = (pd.DataFrame(rows).groupby(['folder', 'family'])['n'].sum()
         .unstack(fill_value=0).reindex(index=order, columns=fams, fill_value=0))
    share = t.div(t.sum(axis=1), axis=0) * 100

    fig, ax = plt.subplots(figsize=(8.2, 3.4))
    bottom = np.zeros(len(order))
    x = np.arange(len(order))
    for fam in fams:
        v = share[fam].to_numpy()
        ax.bar(x, v, 0.62, bottom=bottom, color=colors[fam], label=names[fam])
        for xi, vi, bi in zip(x, v, bottom):
            if vi >= 4:
                ax.text(xi, bi + vi / 2, f'{vi:.0f}', ha='center', va='center',
                        fontsize=7.5, color='white' if fam in ('nominal', 'spoof') else '#222222')
        bottom += v
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.5)
    ax.set_ylim(0, 100)
    ax.set_ylabel('доля строк, %')
    ax.set_title('Метки бортового детектора внутри каждой папки', fontsize=9.5)
    ax.legend(fontsize=8, frameon=False, ncol=4, loc='upper center',
              bbox_to_anchor=(0.5, -0.12))
    ax.grid(axis='x', visible=False)
    fig.tight_layout()
    fig.savefig(FIGS / 'label_vs_folder.png', bbox_inches='tight')
    plt.close(fig)


def fig_ho_lln_subtypes() -> None:
    """HO-LLN: AUROC сети против AUROC невязки по подтипам (рисунок 2)."""
    d = pd.read_csv(ULG / 'attack_subtypes/attack_subtypes.csv')
    d = d[d['subtype'].isin(['GPS_JAMMING', 'GPS_SPOOFING', 'WEATHER_ANOMALY'])]
    names = {'GPS_JAMMING': 'глушение', 'GPS_SPOOFING': 'спуфинг',
             'WEATHER_ANOMALY': 'аномалия\nпогоды'}
    d = d.set_index('subtype').loc[['GPS_JAMMING', 'GPS_SPOOFING',
                                    'WEATHER_ANOMALY']]
    labels = [names[s] for s in d.index]
    model = d['auroc_model'].to_numpy()
    resid = d['auroc_residual'].to_numpy()

    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    x = np.arange(len(labels))
    ax.bar(x - 0.19, model, 0.36, color='#c0392b', label='HO-LLN')
    ax.bar(x + 0.19, resid, 0.36, color='#2a7fbf', label='невязка без обучения')
    for xi, v in zip(x - 0.19, model):
        ax.text(xi, v + 0.02, f'{v:.2f}', ha='center', fontsize=8)
    for xi, v in zip(x + 0.19, resid):
        ax.text(xi, v + 0.02, f'{v:.2f}', ha='center', fontsize=8)
    ax.axhline(0.5, color='k', ls='--', lw=1.1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 0.9)
    ax.set_ylabel('AUROC, подтип против нормы')
    ax.set_title('Свои логи: сеть HO-LLN теряет сигнал невязки', fontsize=9.5)
    ax.legend(fontsize=8, frameon=False, ncol=2, loc='upper center',
              bbox_to_anchor=(0.5, -0.16))
    fig.tight_layout()
    fig.savefig(FIGS / 'ho_lln_subtypes.png', bbox_inches='tight')
    plt.close(fig)


def fig_domain_gap() -> None:
    """Медианы признаков: автор против своих логов (рисунок 8)."""
    d = pd.read_csv(ROOT / 'my_data/reports/domain_gap.csv').set_index('feature')
    feats = [('gps_speed_mean', 'скорость, м/с'),
             ('posvel_rms', 'posvel_rms, м'),
             ('gps_ekf_dpos_rms', 'ГНСС минус EKF, м'),
             ('cog_yaw_absdiff_deg', 'курс минус движение, град'),
             ('gyro_std_mean', 'гироскоп, рад/с'),
             ('step_speed_max', 'шаг по скорости, м/с')]
    cols = [('author_nominal', '#2a7fbf', 'автор, норма'),
            ('author_spoof', '#7fb3d5', 'автор, спуфинг'),
            ('ours_nominal', '#c0392b', 'свои, норма'),
            ('ours_spoof', '#e59866', 'свои, спуфинг')]

    fig, axes = plt.subplots(2, 3, figsize=(9.4, 4.6))
    for ax, (feat, title) in zip(axes.ravel(), feats):
        x = np.arange(len(cols))
        vals = [max(float(d.loc[feat, c]), 1e-4) for c, _, _ in cols]
        ax.bar(x, vals, color=[c for _, c, _ in cols], width=0.66)
        for xi, v in zip(x, vals):
            ax.text(xi, v * 1.15, f'{v:.3g}', ha='center', fontsize=7)
        ax.set_yscale('log')
        ax.set_ylim(min(vals) * 0.3, max(vals) * 6)
        ax.set_xticks(x)
        ax.set_xticklabels(['ан\nнорма', 'ан\nспуф', 'мы\nнорма', 'мы\nспуф'],
                           fontsize=7)
        ax.set_title(title, fontsize=8.5)
        ax.grid(axis='x', visible=False)
    fig.suptitle('Медианы признаков по окнам: авторский набор и свои логи',
                 fontsize=9.5, y=0.99)
    fig.tight_layout()
    fig.savefig(FIGS / 'domain_gap_features.png', bbox_inches='tight')
    plt.close(fig)


def fig_summary_auroc() -> None:
    """Сводка AUROC трёх детекторов по папкам dataReal (рисунок 9).

    Все числа читаются из артефактов прогонов, чтобы рисунок не расходился
    с таблицами отчёта.
    """
    short = ['асинхронные\nатаки', 'синхронные\nатаки', 'аномалия\nГПС', 'глушение\nГПС']
    cats = ['2 асинхронные атаки', '3 синхронные атаки', '4 аномалия гпс', '5. Глушение GPS']

    e6s = json.loads((ROOT / 'my_data/ulg/reports/uav_crossfit_ref94/'
                      'e6_crossfit_summary.json').read_text(encoding='utf-8'))
    e6 = [e6s['real']['folder_auroc'][c]['auroc_attack'] for c in cats]

    rnn_csv, rnn_col = rnn_table()
    rnn = []
    for c in cats:
        row = rnn_csv[(rnn_csv['test'] == f'{c} против нормы (xlsx)')
                      & (rnn_csv['channel'] == 'fix')]
        rnn.append(float(row[rnn_col].iloc[0]))

    lw_s = json.loads((REPORTS / 'lightweight_mydata/ep120/train_summary.json')
                      .read_text(encoding='utf-8'))
    lw = [lw_s['auroc'][c]['auroc'] for c in cats]

    fig, ax = plt.subplots(figsize=(9.6, 4.0))
    x = np.arange(len(short))
    w = 0.26
    for i, (vals, color, label) in enumerate((
            (e6, '#2a7fbf', 'E6, 112 логов'),
            (rnn, '#27ae60', 'RNN по фиксу, 110 логов'),
            (lw, '#c0392b', 'lightweight, 112 логов'))):
        ax.bar(x + (i - 1) * w, vals, w, color=color, label=label)
        for xi, v in zip(x, vals):
            ax.text(xi + (i - 1) * w, v + 0.015, f'{v:.2f}', ha='center', fontsize=7.5)
    ax.axhline(0.5, color='k', ls='--', lw=1.1, label='случайный уровень 0.5')
    ax.set_xticks(x)
    ax.set_xticklabels(short)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel('AUROC, атака против нормы')
    ax.set_title('Окна своих логов: что видит каждый детектор', fontsize=9.5)
    ax.legend(fontsize=8, frameon=False, ncol=4, loc='upper center',
              bbox_to_anchor=(0.5, -0.15))
    fig.tight_layout()
    fig.savefig(FIGS / 'summary_auroc_by_folder.png', bbox_inches='tight')
    plt.close(fig)


def fig_e6() -> None:
    """E6 на своём эталоне и те же логи как внешний набор (рисунок 3)."""
    fam = ['nominal', 'spoof', 'gps_degrade', 'sensor_fault']
    rec = [0.889, 0.708, 0.958, 0.958]
    cnt = [30, 24, 24, 16]

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5),
                             gridspec_kw={'width_ratios': [1, 1.15]})

    ax = axes[0]
    colors = ['#7f8c8d', '#c0392b', '#2a7fbf', '#8e44ad']
    ax.bar(range(len(fam)), rec, color=colors, width=0.62)
    for i, (v, n) in enumerate(zip(rec, cnt)):
        ax.text(i, v + 0.02, f'{v:.3f}', ha='center', fontsize=8)
        ax.text(i, 0.03, f'{n} пол.', ha='center', fontsize=7.5, color='white')
    ax.set_xticks(range(len(fam)))
    ax.set_xticklabels(['норма', 'спуфинг', 'сбой\nГНСС', 'сбой\nдатчика'], fontsize=8.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel('recall по полётам')
    ax.set_title('E6 на своём эталоне PX4 SIH\n94 полёта, кросс-валидация', fontsize=9)

    ax = axes[1]
    folders = ['норма', 'асинхронные', 'синхронные', 'аномалия ГПС', 'глушение']
    nom = [32, 12, 29, 25, 8]
    deg = [0, 0, 0, 2, 2]
    sf = [0, 0, 0, 2, 0]
    y = np.arange(len(folders))
    ax.barh(y, nom, color='#7f8c8d', label='nominal')
    ax.barh(y, deg, left=nom, color='#2a7fbf', label='gps_degrade')
    ax.barh(y, sf, left=np.array(nom) + np.array(deg), color='#8e44ad',
            label='sensor_fault')
    for yi, v in zip(y, nom):
        ax.text(v - 1.2, yi, str(v), va='center', ha='right', fontsize=8, color='white')
    ax.set_yticks(y)
    ax.set_yticklabels(folders, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 34)
    ax.set_xlabel('полётов')
    ax.set_title('Те же логи как внешний набор\n106 из 112 названы нормой', fontsize=9)
    ax.legend(fontsize=8, frameon=False, ncol=3, loc='upper center',
              bbox_to_anchor=(0.5, -0.2))
    ax.grid(axis='y', visible=False)

    fig.tight_layout()
    fig.savefig(FIGS / 'e6_reference_and_real.png', bbox_inches='tight')
    plt.close(fig)


def fig_e6_confusion() -> None:
    """E6 на своих логах: матрица ошибок по окнам (рисунок 4)."""
    w = pd.read_csv(ULG / 'uav_crossfit_ref94/e6_window_predictions.csv')
    w = w[w['family'] != 'unlabelled']
    cols = ['nominal', 'spoof', 'gps_degrade', 'sensor_fault']
    rows = ['nominal', 'spoof', 'gps_degrade']
    cm = (pd.crosstab(w['family'], w['pred'])
          .reindex(index=rows, columns=cols, fill_value=0))
    share = cm.div(cm.sum(axis=1), axis=0)

    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    im = ax.imshow(share.to_numpy(), cmap='Blues', vmin=0, vmax=0.65)
    for i in range(len(rows)):
        for j in range(len(cols)):
            v = share.iloc[i, j]
            n = cm.iloc[i, j]
            ax.text(j, i, f'{v:.2f}\n{n}', ha='center', va='center', fontsize=7.5,
                    color='white' if v > 0.35 else '#222222')
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=18, ha='right', fontsize=8)
    ax.set_yticks(range(3))
    ax.set_yticklabels(rows, fontsize=8)
    ax.set_xlabel('вердикт E6')
    ax.set_ylabel('истина по меткам детектора')
    ax.set_title('Окна своих логов: доля и число окон\nточность 0.330', fontsize=9)
    ax.grid(visible=False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.tight_layout()
    fig.savefig(FIGS / 'e6_window_confusion.png', bbox_inches='tight')
    plt.close(fig)


def fig_lw_distributions() -> None:
    """Распределения ошибки реконструкции lightweight (рисунок 6)."""
    wa = pd.read_csv(REP / 'author_domain_windows.csv')
    w = pd.read_csv(REP / 'ep120/train_windows.csv')
    au_author = json.loads((REP / 'author_domain_summary.json')
                           .read_text(encoding='utf-8'))['author_dataset']['auroc_windows']
    au_ours = json.loads((REP / 'ep120/train_summary.json')
                         .read_text(encoding='utf-8'))['auroc']['by_xlsx_labels']['auroc']

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))
    bins = np.linspace(-3, 5, 60)

    ax = axes[0]
    for kind, color, label in (('normal', '#2a7fbf', 'норма, 48 файлов'),
                               ('attack', '#c0392b', 'атака, 71 файл')):
        v = np.log10(np.clip(wa.loc[wa.kind == kind, 'mse'].to_numpy(), 1e-3, None))
        ax.hist(v, bins=bins, density=True, alpha=0.55, color=color, label=label)
    ax.axvline(np.log10(AUTHOR_THRESHOLD), color='k', ls='--', lw=1.2)
    ax.annotate('порог 3.40', xy=(np.log10(AUTHOR_THRESHOLD), ax.get_ylim()[1] * 0.92),
                xytext=(-46, 0), textcoords='offset points', fontsize=8)
    ax.set_title(f'Авторский набор: атака это сдвиг координат\nAUROC {au_author:.3f}',
                 fontsize=9)
    ax.set_xlabel('log10 ошибки реконструкции')
    ax.set_ylabel('плотность')
    ax.legend(fontsize=8, frameon=False)
    ax.set_xlim(-3, 5)

    ax = axes[1]
    norm = w[w['non_nominal_frac'] <= 0.02]
    att = w[w['non_nominal_frac'] >= 0.5]
    for v, color, label in ((norm['mse'], '#2a7fbf', f'норма, {len(norm)} окон'),
                            (att['mse'], '#c0392b', f'атаки, {len(att)} окон')):
        ax.hist(np.log10(np.clip(v.to_numpy(), 1e-3, None)), bins=bins, density=True,
                alpha=0.55, color=color, label=label)
    ax.set_title(f'Наши логи: распределения почти совпадают\nAUROC {au_ours:.3f} по меткам детектора',
                 fontsize=9)
    ax.set_xlabel('log10 ошибки реконструкции')
    ax.legend(fontsize=8, frameon=False)
    ax.set_xlim(-3, 5)

    fig.tight_layout()
    fig.savefig(FIGS / 'lw_mse_distributions.png', bbox_inches='tight')
    plt.close(fig)


def fig_lw_auroc() -> None:
    """AUROC по папкам и тревоги по полётам lightweight (рисунок 7)."""
    s_ep = pd.read_json(REP / 'ep120/train_summary.json', typ='series')
    s_rel = pd.read_json(REP / 'relative_ep120/train_summary.json', typ='series')

    folders = ['2 асинхронные атаки', '3 синхронные атаки',
               '4 аномалия гпс', '5. Глушение GPS']
    short = ['асинхронные', 'синхронные', 'аномалия ГПС', 'глушение']
    a1 = [s_ep['auroc'][f]['auroc'] for f in folders]
    a2 = [s_rel['auroc'][f]['auroc'] for f in folders]

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4),
                             gridspec_kw={'width_ratios': [1.15, 1]})
    ax = axes[0]
    x = np.arange(len(folders))
    ax.bar(x - 0.19, a1, 0.36, color='#4a7fa5', label='признаки автора')
    ax.bar(x + 0.19, a2, 0.36, color='#7fb3d5', label='смещение от старта')
    ax.axhline(0.5, color='#c0392b', ls='--', lw=1.2, label='случайный уровень 0.5')
    for xi, v in zip(x, a1):
        ax.text(xi - 0.19, v + 0.012, f'{v:.2f}', ha='center', fontsize=7.5)
    for xi, v in zip(x, a2):
        ax.text(xi + 0.19, v + 0.012, f'{v:.2f}', ha='center', fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.5)
    ax.set_ylim(0, 0.9)
    ax.set_ylabel('AUROC, атака против нормы')
    ax.set_title('Переобучение на наших нормах, окна 10 Гц', fontsize=9)
    ax.legend(fontsize=8, frameon=False, ncol=3, loc='upper center',
              bbox_to_anchor=(0.5, -0.16))

    ax = axes[1]
    flights = pd.read_csv(REP / 'ep120/train_by_flight.csv')
    order = ['1 нормальный полет'] + folders
    labels = ['норма'] + short
    for i, (f, lab) in enumerate(zip(order, labels)):
        v = flights.loc[flights['cat'] == f, 'alarm_q99'].to_numpy()
        jitter = np.random.RandomState(0).uniform(-0.09, 0.09, len(v))
        ax.scatter(np.full(len(v), i) + jitter, v, s=14, alpha=0.7,
                   color='#2a7fbf' if i == 0 else '#c0392b')
        ax.plot([i - 0.25, i + 0.25], [np.median(v)] * 2, color='k', lw=1.6)
    ax.axhline(0.5, color='#7f8c8d', ls=':', lw=1)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(labels, rotation=20, ha='right', fontsize=8.5)
    ax.set_ylabel('доля окон с тревогой')
    ax.set_ylim(-0.03, 0.58)
    ax.set_title('Каждый полёт отдельно, порог q99\nмедианы по папкам 0.00-0.03', fontsize=9)

    fig.tight_layout()
    fig.savefig(FIGS / 'lw_auroc_and_alarms.png', bbox_inches='tight')
    plt.close(fig)


def fig_rnn_channels() -> None:
    """RNN: AUROC по каналам и невязка как бейзлайн (рисунок 5).

    Значения читаются из `rnn_channels.csv` и `residual_baseline.csv`, чтобы
    рисунок не расходился с таблицами 13 и 15.
    """
    d, acol = rnn_table()
    base = pd.read_csv(REPORTS / 'rnn_mydata/residual_baseline.csv')
    tests = [('5. Глушение GPS', 'глушение'),
             ('3 синхронные атаки', 'синхронные\nатаки'),
             ('2 асинхронные атаки', 'асинхронные\nатаки'),
             ('4 аномалия гпс', 'аномалия\nГПС'),
             ('атаки против отложенных норм', 'все атаки')]
    chans = [('residual', 'невязка', '#4a7fa5', 'o'),
             ('sats', 'спутники', '#27ae60', 's'),
             ('hdop', 'HDOP', '#8e44ad', '^'),
             ('fix', 'фикс', '#c0392b', 'D')]

    series = []
    for key, label, color, marker in chans:
        vals = []
        for prefix, _ in tests:
            if prefix == 'атаки против отложенных норм':
                name = 'атаки против отложенных норм (folder)'
            else:
                name = f'{prefix} против нормы (xlsx)'
            row = d[(d['test'] == name) & (d['channel'] == key)]
            vals.append(float(row[acol].iloc[0]))
        series.append((label, vals, color, marker))

    bvals = []
    for prefix, _ in tests:
        if prefix == 'атаки против отложенных норм':
            name = 'атаки против отложенных норм (folder)'
        else:
            name = f'{prefix} против нормы (xlsx)'
        row = base[base['test'] == name]
        bvals.append(float(row['auroc'].iloc[0]))

    fig, ax = plt.subplots(figsize=(9.0, 3.4))
    x = np.arange(len(tests))
    offsets = [-0.24, -0.08, 0.08, 0.24]
    for (name, vals, color, marker), off in zip(series, offsets):
        ax.plot(x + off, vals, marker, color=color, ms=6, lw=1.2, label=name)
    ax.plot(x, bvals, 'X', color='k', ms=7, lw=1.0, label='невязка без обучения')
    ax.axhline(0.5, color='#7f8c8d', ls='--', lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([t for _, t in tests], fontsize=8.5)
    ax.set_ylim(0.4, 0.95)
    ax.set_ylabel('AUROC, атака против нормы')
    ax.set_title('RNN на своих логах: какой канал несёт сигнал', fontsize=9.5)
    ax.legend(fontsize=8, frameon=False, ncol=5, loc='upper center',
              bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout()
    fig.savefig(FIGS / 'rnn_channels.png', bbox_inches='tight')
    plt.close(fig)


def main() -> None:
    fig_label_vs_folder()
    fig_ho_lln_subtypes()
    fig_e6()
    fig_e6_confusion()
    fig_lw_distributions()
    fig_lw_auroc()
    fig_rnn_channels()
    fig_domain_gap()
    fig_summary_auroc()
    for p in sorted(FIGS.glob('*.png')):
        print(f'  {p.name}  {p.stat().st_size / 1024:.1f} КБ')


if __name__ == '__main__':
    main()

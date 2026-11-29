# Проверка детекторов GNSS-спуфинга для БПЛА

Проверка пяти чужих проектов, которые обещают ловить подмену GPS у беспилотника.
Код авторов запущен на реальных логах БПЛА (112 полётов), результаты сравнены с тем,
что заявляют авторы.

## Отчёты

Все в папке `reports/`:

| Файл | Проект | Стр. |
|---|---|---:|
| `01_ho_lln_spoofing.pdf` | HO-LLN-Spoofing + AV-GPS | 52 |
| `02_uav_gnss_triage.pdf` | uav-gnss-triage | 23 |
| `03_rnn_anomaly_detection.pdf` | RNN-Time-series-Anomaly-Detection | 11 |
| `04_lightweight_privacy.pdf` | lightweight-privacy-preserving-ai-uav-attack-detection | 45 |
| `05_carla_gnss_spoofing.pdf` | carla-gnss-spoofing | 21 |
| `06_mydata_vs_author.pdf` | все пять на наших логах | 53 |

## Данные

Датасеты лежат на Яндекс.Диске: 6 архивов, 2.44 ГБ.
<https://disk.360.yandex.ru/d/BOVcwc0hyw5wcQ>

Распаковать по таблице:

| Архив | Что это | Размер | Куда распаковать | Реальное или синтетика |
|---|---|---:|---|---|
| `ours_real_logs_112.zip` | наши 112 полётов: `.ulg`, телеметрия `.csv`, метки `.xlsx` | 313 МБ | `dataReal/` | реальные |
| `carla-gnss-spoofing-benchmark.zip` | датасет CARLA с Kaggle, 3281 файл | 1.39 ГБ | `carla_gnss/` | синтетика (автора) |
| `UAVAttackData.zip` | Whelan: 3 живых лога (норма, глушение, подмена) и симуляция OTU Survey, 6 платформ PX4 по 3 режима | 717 МБ | `uav_gnss_triage/data/uav_attack/` | реальные + синтетика |
| `av_gps.zip` | AV-GPS Dataset 1, 1-Normal, 2, 3 | 5.9 МБ | `ho_lln/repo/data/raw/` | реальные (автора) |
| `rnn_ucr.zip` | ряды UCR (ЭКГ, жесты, шаттл, дыхание, энергопотребление) и `nyc_taxi.csv` | 1.3 МБ | `RNN-Time-series-Anomaly-Detection/dataset/` | реальные (публичные) |
| `lightweight_data.zip` | `data.zip` автора и его обученные модели | 6.7 МБ | `lightweight_privacy/cpts_539_drone/` | синтетика (автора) |

Архив CARLA это снимок репозитория автора целиком: внутри есть свой `README.md`
и `code/`. Код там тот же, что в `carla_gnss/code/`, а `README.md` затрёт наш.
Поэтому распакуйте архив в пустую папку и перенесите оттуда только `data/`,
`dataset/` и `models/`.

Архив Whelan нужен только для E3 в отчёте 02. Живые логи лежат в нём в трёх
папках (`Benign Flight`, `GPS Jamming`, `GPS Spoofing`), код автора берёт оттуда
три `.ulg`. В отчёте E3 и E6 проверены по коммитнутым CSV и коду автора; полный
пересчёт на наборе SIH не делался, потому что 270 полётов автора в его
репозитории нет. Архив приложен, чтобы проверку можно было повторить.

Эталон PX4 SIH (94 полёта, 8986 окон) отдельно качать не нужно: он лежит
в репозитории, в `my_data/ref/`.

Публичные ссылки на те же данные и на код авторов:

| Проект | Код автора | Данные |
|---|---|---|
| HO-LLN-Spoofing | <https://github.com/pangjunbiao/HO-LLN-Spoofing> | <https://github.com/mehrab-abrar/AV-GPS-Dataset> |
| uav-gnss-triage | <https://github.com/anasbiswas1/uav-gnss-triage> | генерируются скриптом автора в PX4 SITL; Whelan: DOI `10.21227/00dg-0d12`, <https://ieee-dataport.org/open-access/uav-attack-dataset> |
| RNN-Time-series-Anomaly-Detection | <https://github.com/chickenbestlover/RNN-Time-series-Anomaly-Detection> | <http://www.cs.ucr.edu/~eamonn/discords/> и `nyc_taxi.csv` в репозитории автора |
| lightweight-privacy-preserving-ai-uav-attack-detection | <https://github.com/BABABUSOLA/lightweight-privacy-preserving-ai-uav-attack-detection> | `cpts_539_drone/data.zip` в репозитории автора |
| carla-gnss-spoofing | <https://github.com/hussain-azmat/carla-gnss-spoofing> | <https://www.kaggle.com/datasets/hussainazmat/carla-gnss-spoofing-benchmark> |

Данные HO-LLN в репозитории автора не хранятся, там только скрипт подготовки.
В RNN хранится один ряд (`nyc_taxi.csv`), остальные качает `0_download_dataset.py`
с сайта UCR. CARLA выложен отдельно на Kaggle под лицензией CC BY 4.0.

### Что реальное, а что синтетическое

Готовых полётных данных авторы двух проектов не выкладывают: в репозитории только
скрипты, которые создают данные в симуляторе. Поэтому эти наборы пришлось
сгенерировать самим, как того требуют авторы:

- **uav-gnss-triage** - автор генерирует полёты в PX4 SIH. Наш эталон (94 полёта)
  собран так же: PX4 SITL на виртуальной машине, тот же патч инжектора GPS.
- **carla-gnss-spoofing** - датасет собран в симуляторе CARLA, синтетика по определению.

Полётные данные **lightweight** опубликованы автором (`data.zip`, полёты в PX4 SITL),
поэтому здесь они не генерировались, а взяты как есть. Это синтетика автора.

Реальные данные четырёх видов: AV-GPS (запись с наземного ровера), наши 112 полётов
с реальным оборудованием, живые логи Whelan (подмена и глушение GPS на реальном
стенде) и публичные ряды UCR с `nyc_taxi.csv` для проекта RNN (это не полёты,
а записи ЭКГ, датчиков и пассажиропотока).

## Как повторить прогон

Нужен Python 3.10+ и пакеты `numpy pandas scikit-learn matplotlib pyulog openpyxl torch`.

Сначала клонировать репозитории авторов (они не входят в этот репозиторий):

```
git clone https://github.com/pangjunbiao/HO-LLN-Spoofing ho_lln/repo
git clone https://github.com/anasbiswas1/uav-gnss-triage uav_gnss_triage
git clone https://github.com/BABABUSOLA/lightweight-privacy-preserving-ai-uav-attack-detection lightweight_privacy
git clone https://github.com/chickenbestlover/RNN-Time-series-Anomaly-Detection RNN-Time-series-Anomaly-Detection
```

Потом распаковать архивы по таблице выше и запустить общий конвейер:

```
python scripts/run_mydata_pipeline.py
```

Порядок шагов - в `my_data/README.md` и в разделе 11.1 отчёта 06.

Отдельные прогоны:

| Проект | Чем запускать |
|---|---|
| наши логи | `scripts/run_mydata_pipeline.py` |
| HO-LLN | `scripts/run_mydata_ho_lln.py`, `scripts/analyze_ho_lln_mydata.py` |
| uav-gnss-triage | `scripts/uav_e6_crossfit.py`, `scripts/uav_e6_mini.py`, `scripts/uav_e6_length_ablation.py` |
| RNN | `scripts/rnn_mydata.py`, `scripts/rnn_baseline.py`, `scripts/rnn_seed_aggregate.py` |
| lightweight | `scripts/lightweight_mydata.py`, `scripts/lightweight_author_domain.py`, `scripts/lightweight_site_gap.py` |
| CARLA | `carla_gnss/code/`, порядок в `carla_gnss/README.md` |
| генерация полётов в PX4 SIH | `scripts/uav_triage/run_t1.sh`, `run_t3.sh`, `run_mini.sh`, `run_model_t3.sh` |

Скрипты в `scripts/uav_triage/` работают на виртуальной машине Ubuntu: в них пути
`~/uav-gnss-triage`, `~/PX4-Autopilot`, `~/data/...`. На Windows они не запустятся.

## Что в репозитории

```
reports/       шесть готовых отчётов в PDF
scripts/       код прогона на наших логах и на данных авторов
my_data/       результаты прогона: окна, метрики, предсказания, инвентарь
ho_lln/        HO-LLN: код прогона и результаты в mydata_run/results/
carla_gnss/    CARLA: код, журналы прогонов и результаты в results_mine/
protocols/     протоколы проверок
mini_results/  итоги мини-прогона uav-gnss-triage (E0, E2, E5)
```

Данные и клоны репозиториев авторов в репозиторий не входят, они качаются по
таблице выше.

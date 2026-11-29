# Данные

Датасеты лежат на Яндекс.Диске: 6 архивов, 2.44 ГБ.
<https://disk.360.yandex.ru/d/BOVcwc0hyw5wcQ>

Распаковать по таблице:

| Архив | Что это | Размер | Куда распаковать | Реальное или синтетика |
|---|---|---:|---|---|
| `ours_real_logs_112.zip` | 112 полётов: `.ulg`, телеметрия `.csv`, метки `.xlsx` | 313 МБ | `dataReal/` | реальные |
| `carla-gnss-spoofing-benchmark.zip` | датасет CARLA с Kaggle, 3281 файл | 1.39 ГБ | `carla_gnss/` | синтетика (автора) |
| `UAVAttackData.zip` | Whelan: 3 живых лога (норма, глушение, подмена) и симуляция OTU Survey, 6 платформ PX4 по 3 режима | 717 МБ | `uav_gnss_triage/data/uav_attack/` | реальные + синтетика |
| `av_gps.zip` | AV-GPS Dataset 1, 1-Normal, 2, 3 | 5.9 МБ | `ho_lln/repo/data/raw/` | реальные (автора) |
| `rnn_ucr.zip` | ряды UCR (ЭКГ, жесты, шаттл, дыхание, энергопотребление) и `nyc_taxi.csv` | 1.3 МБ | `RNN-Time-series-Anomaly-Detection/dataset/` | реальные (публичные) |
| `lightweight_data.zip` | `data.zip` автора и его обученные модели | 6.7 МБ | `lightweight_privacy/cpts_539_drone/` | синтетика (автора) |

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

## Как повторить прогон

Нужен Python 3.10+ и пакеты `numpy pandas scikit-learn matplotlib pyulog openpyxl torch`.

Сначала клонировать репозитории авторов:

```
git clone https://github.com/pangjunbiao/HO-LLN-Spoofing ho_lln/repo
git clone https://github.com/anasbiswas1/uav-gnss-triage uav_gnss_triage
git clone https://github.com/BABABUSOLA/lightweight-privacy-preserving-ai-uav-attack-detection lightweight_privacy
git clone https://github.com/chickenbestlover/RNN-Time-series-Anomaly-Detection RNN-Time-series-Anomaly-Detection
```

Распаковать архивы и запустить общий конвейер:

```
python scripts/run_mydata_pipeline.py
```

Порядок шагов - в разделе 11.1 отчёта 06.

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
`~/uav-gnss-triage`, `~/PX4-Autopilot`, `~/data/...`.

## Что в репозитории

```
reports/       шесть готовых отчётов в PDF
scripts/       код прогона на логах и на данных авторов
my_data/       результаты прогона: окна, метрики, предсказания
ho_lln/        HO-LLN: код прогона и результаты в mydata_run/results/
carla_gnss/    CARLA: код, журналы прогонов и результаты в results_mine/
mini_results/  итоги мини-прогона uav-gnss-triage (E0, E2, E5)
```

Где чей код: четыре проекта запускаются из `scripts/`, свой код автора в
репозиторий не входит.

| Проект | Код прогона здесь | Результаты здесь | Код автора |
|---|---|---|---|
| HO-LLN | `ho_lln/*.py`, `scripts/run_mydata_ho_lln.py` | `ho_lln/mydata_run/results/` | клон `ho_lln/repo/`, в репозиторий не входит |
| uav-gnss-triage | `scripts/uav_e6_*.py`, `scripts/uav_triage/` | `mini_results/`, `my_data/ulg/reports/uav_*` | клон `uav_gnss_triage/`, в репозиторий не входит |
| RNN | `scripts/rnn_*.py` | `my_data/reports/rnn_mydata/` | клон `RNN-Time-series-Anomaly-Detection/`, в репозиторий не входит |
| lightweight | `scripts/lightweight_*.py` | `my_data/reports/lightweight_mydata/` | клон `lightweight_privacy/`, в репозиторий не входит |
| CARLA | `carla_gnss/scripts/` - наши обвязки, `carla_gnss/code/` - код автора | `carla_gnss/results_mine/` | `carla_gnss/code/`, MIT, см. `carla_gnss/LICENSE` |

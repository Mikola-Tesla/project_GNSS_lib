# Чек-лист воспроизведения `uav-gnss-triage` в Ubuntu (ручной режим)

Объект: `anasbiswas1/uav-gnss-triage` @ `c7a04d5`. Данные автора сгенерированы на PX4 **`e53ff6b3ff`** (пин закоммичен в `notebooks/01_generate_flights.ipynb`).

Режим: команды выполняются в Ubuntu (VirtualBox), вывод сохраняется в общую папку. Три уровня: **T1** (смоук, ~1 ч), **T2** (главные числа, ~4-8 ч), **T3** (полный, ~сутки).

**Важно:** Gazebo и QGroundControl для этого репозитория НЕ нужны - генератор сам запускает бинарник PX4 SITL headless и управляет им через MAVSDK. Нужен только собранный PX4 и Python.

---

## Шаг 0. Репозиторий в Ubuntu

Репозиторий клонируется в Ubuntu одной командой:

```bash
cd ~
git clone https://github.com/anasbiswas1/uav-gnss-triage
cd uav-gnss-triage
git checkout c7a04d5
```

## Шаг 1. Окружение Python (без requirements.txt - собираем по импортам)

```bash
sudo apt-get update
sudo apt-get install -y python3-pip python3-venv git build-essential cmake ninja-build
python3 -m venv ~/ugn_env
source ~/ugn_env/bin/activate
pip install --upgrade pip
pip install numpy pandas scipy scikit-learn xgboost matplotlib pyulog
pip install torch --index-url https://download.pytorch.org/whl/cpu   # E7: LSTM/GRU, CPU достаточно
pip install "mavsdk==3.15.3"    # важно: 4.x сломал gRPC-API; этот репозиторий использует mavsdk.System/mission/failure из 3.x
```

Контроль импортов:
```bash
python -c "import numpy,pandas,scipy,sklearn,xgboost,matplotlib,pyulog,torch,mavsdk; print('OK')"
```

> Если `import mavsdk` падает на `mavsdk.failure` - поднимите версию в пределах 3.x (`pip install mavsdk==3.16.0`), это точка совместимости C16.

## Шаг 2. PX4 на пине `e53ff6b3ff` + патч инжектора

Отдельное дерево (не затрагивает рабочую сборку v1.18):

```bash
cd ~
git clone --recursive https://github.com/PX4/PX4-Autopilot
cd PX4-Autopilot
git checkout e53ff6b3ffc38354973a9879ff87dda58c40c9e7
git submodule update --init --recursive
# системные зависимости PX4 (если ещё не стояли):
bash ./Tools/setup/ubuntu.sh --no-nuttx --no-sim-tools
```

Применить патч (якорный, при расхождении версии честно падает - это проверяемая точка C15):

```bash
cd ~/uav-gnss-triage
source ~/ugn_env/bin/activate
python src/sih_spoof_patch.py ~/PX4-Autopilot
# ожидается: header patched / source patched / parameters patched / noise scale / realism model / OK
# повторный запуск = no-op (идемпотентность)
python src/sih_spoof_patch.py ~/PX4-Autopilot
```

Сборка (headless SITL, без Gazebo):

```bash
cd ~/PX4-Autopilot
make px4_sitl_default -j$(nproc)
# признак успеха: бинарник build/px4_sitl_default/bin/px4 существует
```

> Если патч упал на «anchor not found» - зафиксируйте, какой именно файл/якорь, и НЕ продолжайте: это результат проверки (патч непереносим на другой коммит), а не ошибка.

## Шаг 3. T1: смоук-генерация полётов

```bash
cd ~/uav-gnss-triage
source ~/ugn_env/bin/activate
mkdir -p ~/data/sih_run_t1
python src/sih_generate_flights.py \
  --px4 ~/PX4-Autopilot \
  --out ~/data/sih_run_t1 \
  --n_per_family 1 \
  --families nominal,spoof,gps_degrade,sensor_fault \
  --seed 20260909
```

**Ожидание:** 8 полётов (1 на семейство; подтипы внутри семейств - случайные), на каждый `.ulg` + `.json` + запись в `manifest.jsonl`.

Контрольные точки (сохранить вывод в общую папку):

```bash
cat ~/data/sih_run_t1/manifest.jsonl                       # onset_s_requested, onset_wall_s, subtype, params
python - <<'EOF'
import json, pyulog
from pyulog import ULog
m = [json.loads(l) for l in open('/root/data/sih_run_t1/manifest.jsonl')][0]
# если путь другой - поправьте
EOF
```

**Проверка C01 (главная):** для каждого полёта `onset_s_requested` из manifest ≈ момент смены параметра `SIM_GPS_SPF_EN`/`SYS_FAILURE_EN` внутри `.ulg` (скрипт сам пишет это в `.json` как `onset_sim_s`). Ожидается расхождение «запрошено/фактически» в пределах секунд (инжектор ждёт sim-времени). Провал: onset в `.ulg` отсутствует или расходится с запрошенным на десятки секунд.

**Проверка C03:** в `.json` каждого атакованного полёта есть `div_post_onset_max_m` (расхождение GPS<->истина после onset); для nominal - его нет/≈0.

## Шаг 4. Признаки (onset-ware метки)

```bash
python src/sih_features.py --sih ~/data/sih_run_t1 --out ~/data/features_t1
```

**Ожидание:** `windows.csv` (окна с `window_label` и `onset_s/restore_s`) + `flights.csv`.

**Проверка C17:** в `windows.csv` метки окна до `onset_s` = `nominal`/пре-атака, после = семейство; `onset_s` берётся из лога, а не из manifest.

## Шаг 5. Модель: e0 (утечка) и e1 (детектор)

```bash
mkdir -p ~/data/reports_t1
python src/sih_model.py --features ~/data/features_t1 --out ~/data/reports_t1 --reps 5 --only e0,e1
```

**Ожидание:** `e0_leakage_audit.csv`, `e1_window_metrics.csv`, `e1_flight_metrics.csv`.

**Проверка C05 (тренд):** случайный сплит по окнам даёт accuracy выше полётного на ~+0,05…0,09 п.п. На 8 полётах абсолютные числа не обязаны совпасть с Table 2 (0,799/0,888) - совпасть должен **знак и порядок разрыва**. Провал: случайный сплит НЕ лучше полётного -> либо утечки нет (противоречит Table 2), либо пайплайн собран неверно.

**Проверка C06/C07 (порядок величин):** оконный XGBoost acc ~0,7-0,85; полётный stacked acc ≥ 0,85 (на малой выборке ниже, чем 0,912, допустимо).

## Шаг 6. Сбор результатов

Скопируйте в общую папку:
- `~/data/sih_run_t1/manifest.jsonl` и 2-3 `.json` (полные, включая `verify`)
- `~/data/features_t1/windows.csv` (первые 20 строк + уникальные значения `window_label`)
- `~/data/reports_t1/e0_leakage_audit.csv`, `e1_window_metrics.csv`, `e1_flight_metrics.csv`
- вывод консоли шагов 3-5

---

## T2 (опционально, главные числа e2/e5/e7)

Нужно больше полётов - по 5-10 на подтип. Самый дешёвый способ покрыть все 8 подтипов - серия форсированных прогонов:

```bash
mkdir -p ~/data/sih_run_t2
for st in jump drift_incoherent drift_coherent \
         off_then_ok stuck_then_ok no_fix_then_ok \
         baro_stuck mag_stuck; do
  python src/sih_generate_flights.py --px4 ~/PX4-Autopilot \
    --out ~/data/sih_run_t2 --n_per_family 8 \
    --families spoof --only_subtype $st --seed 20260909
done
# + 40 nominal
python src/sih_generate_flights.py --px4 ~/PX4-Autopilot \
  --out ~/data/sih_run_t2 --n_per_family 40 --families nominal --seed 20260909
```

Дальше:

```bash
python src/sih_features.py --sih ~/data/sih_run_t2 --out ~/data/features_t2
mkdir -p ~/data/reports_t2
python src/sih_model.py --features ~/data/features_t2 --out ~/data/reports_t2 \
  --reps 5 --only e0,e1,e2,e5,e7 --e2_reps 3 --e7_epochs 6
```

**Что сверяем с коммитнутым (`reports/v4/`):**

| CSV | Заявление автора | Критерий «получено» |
|---|---|---|
| `e2_leave_one_subtype_out.csv` | fine-acc на невиданном: coherent ~0,157, incoherent ~0,076, jump ~0,111; уверенность НЕ падает (≥0,6) | тот же порядок; коллапс fine-acc на всех 3 спуфинг-подтипах |
| `e5_onset_summary.csv` | CUSUM coherent drift: медиана 11,44 с, detection в 60 с 0,75; правило: 3,64 с / 0,875 | CUSUM заметно хуже правила на coherent; на остальных ~2-4 с |
| `e7_baselines_loso.csv` | LSTM/GRU LOSO 0,353 / 0,591 / 0,429 | порядок значений, направление |
| `e0_leakage_audit.csv` | разрыв 0,090 ± 0,009 | разрыв > 0,03 при парном сравнении |

**Провал (системный):** если на T2 fine-acc на невиданном спуфинг-подтипе НЕ коллапсирует (≥0,6) - либо протокол автора не воспроизводится, либо есть утечка через признаки/сплит.

## T3 (опционально, полный)

`--n_per_family` до полных составов Table 1 (spoof 17/22/21, gps_degrade 30/32/28, sensor_fault 29/31, nominal 60; всего 270) и полный `--only e0,e1,e2,e3,e5,e6,e7` (e3/e6 требуют Whelan `UAVAttackData.zip` с IEEE DataPort, DOI 10.21227/00dg-0d12). Ориентир - сутки машинного времени.

---

## Известные риски и их признаки

1. **mavsdk 4.x** установится по умолчанию -> `import mavsdk.failure`/`mavsdk.mission` падает. Лечение: `mavsdk==3.15.x` (как на стенде, см. отчёт `reports/04_lightweight_privacy.pdf`).
2. **Патч не применится** к другому коммиту PX4 -> честный FAIL C15, останавливаемся, фиксируем якорь.
3. **torch на CPU** медленный на E7 (6 эпох, окна×флайты) - но CPU достаточно; GPU не обязателен.
4. **SIH в VirtualBox**: рендер не нужен (headless), но физика идёт в реальном времени - поэтому T3 долгий.
5. **E3/E6 без Whelan-датасета** не пересчитываются - оставляем только код-аудит.

---

## Как прогнать полный E6 на своих логах из этой папки

Штатный E6 обучен на эталоне из 270 полётов и без него на реальные логи не
переносится: сокращённый режим (9 полётов) называет спуфингом 92 % записей, в том
числе все нормальные. Чтобы получить сравнимые числа, нужно сгенерировать эталон
в PX4 SIH на виртуальной машине, а затем прогнать `scripts/uav_e6_mini.py` уже без
`--allow-reduced`.

Виртуальная машина `Drone-Simulation` в VirtualBox есть, но из хоста до неё сейчас
не добраться: общих папок нет, SSH не проброшен, открыты только порты 14550 и 14551
под QGroundControl. Минимальный набор действий на стороне VM:

```bash
# 1. SSH, чтобы хост мог запускать команды
sudo apt install -y openssh-server
sudo systemctl enable --now ssh
hostname -I        # записать адрес

# 2. Общая папка с проектом (в VirtualBox: Настройки -> Общие папки -> project_gnss)
sudo usermod -aG vboxsf $USER
# перелогиниться, затем проверить: ls /media/sf_project_gnss
```

Проброс SSH на хосте (машина должна быть выключена):

```powershell
& 'C:\Program Files\Oracle\VirtualBox\VBoxManage.exe' modifyvm 'Drone-Simulation' `
  --natpf1 "ssh,tcp,,2222,,22"
& 'C:\Program Files\Oracle\VirtualBox\VBoxManage.exe' startvm 'Drone-Simulation' --type headless
```

Дальше на VM генерация эталона и признаки:

```bash
cd /media/sf_project_gnss/uav_gnss_triage
python src/sih_spoof_patch.py ~/PX4-Autopilot     # ждёт коммит e53ff6b3ff
make -C ~/PX4-Autopilot px4_sitl_default -j$(nproc)
python src/sih_generate_flights.py --px4 ~/PX4-Autopilot \
  --out ~/data/sih_t3 --n_per_family 1 --families spoof --only_subtype drift_coherent
# затем полные составы по T3: spoof 17/22/21, gps_degrade 30/32/28,
# sensor_fault 29/31, nominal 60
python src/sih_features.py --sih ~/data/sih_t3 --out ~/data/features_t3
```

Файл `features_t3/windows.csv` копируется на хост, и там:

```powershell
python scripts/uav_e6_mini.py --ref /path/to/features_t3/windows.csv `
    --real my_data/ulg/features_all/windows.csv --out my_data/ulg/reports/uav_full
```

Без `--allow-reduced` скрипт сам откажется работать, если в эталоне меньше
4 полётов на каждое семейство, поэтому молчаливого перехода в сокращённый режим
не будет.

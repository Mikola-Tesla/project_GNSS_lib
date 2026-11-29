# CARLA GNSS-Spoofing Detection Benchmark

A multi-sensor autonomous-driving dataset for **learned detection of GNSS spoofing**
and attack-resilient localization, collected in CARLA 0.9.15.

## What this is

57 clean driving sessions (~540 minutes of simulated driving) across 7 CARLA towns,
each with a full synchronized sensor suite. Six families of GNSS **spoofing attacks**
are injected offline onto the clean runs with per-timestep labels, producing
**2,793 labelled sequences** (v1.1; v1.0 had 1,083). An **un-spoofable LiDAR-odometry reference** (KISS-ICP,
0.0–0.6 % drift) is included as an independent motion signal that a GNSS spoofer
cannot corrupt.

The task: given the streaming multi-sensor residuals, decide at each instant whether
the GNSS solution is being spoofed — and generalize to attack families and towns/weather
never seen in training.

## Raw sessions — `data/<session>/`

Session id: `<Town>__<weather>__s<seed>__<UTC timestamp>`. Each folder:

| file | rate | contents |
|------|------|----------|
| `imu.parquet` | 100 Hz | accel (x,y,z), gyro (x,y,z), compass |
| `gnss_clean.parquet` | 10 Hz | lat/lon/alt + local x,y,z; nominal ~0.4 m, canyon +2.5 m multipath, tunnel outage windows |
| `wheel.parquet` | 50 Hz | per-wheel speed with a per-session scale error (odometry realism) |
| `gt_pose.parquet` | 100 Hz | ground-truth position + orientation (held in a physically separate file — no leakage into inputs) |
| `lidar_frames.parquet` | 10 Hz | per-sweep metadata (timestamps, point counts, sensor->world transform) |
| `lidar_odom.parquet` | 10 Hz | KISS-ICP LiDAR-odometry pose estimate — the spoof-independent reference |
| `events.json` | — | town, weather, gnss condition, wave, seed, junction-onset events, counts, `ended_early` |
| `manifest.json` | — | file list + integrity flag |

Raw LiDAR point clouds are pruned after odometry (kept only for the 2 pilot sessions,
on request). The de-skewed full-360° sweeps are ~115k points at 10 Hz.

## Labelled attack dataset — `dataset/`

- `dataset_index.parquet` — one row per labelled sequence: source session, attack family,
  variant params, town split, onset time(s), file path.
- `variants/<session>/<family>__v<k>.parquet` — the clean GNSS stream with the attack
  applied, plus a per-timestep `attacked` label and the true injected bias.

### Attack families

| family | idea |
|--------|------|
| `gradual_pulloff` | slow ramp away from truth — stays physically plausible, defeats single-epoch RAIM |
| `jump_and_hold` | step offset then hold |
| `replay` | meaconing — replay an earlier genuine track |
| `random_walk` | random-walk overlay on the position solution |
| `zv_freeze` | freeze the position (zero-velocity spoof) |
| `target_bias` | steer the estimate toward an attacker-chosen lateral/longitudinal goal |

Onsets: 50 % adversarially timed (approaching junctions / lane changes), 50 % uniform
random; always constrained to moving instants (GT speed > 3 m/s).

## Versions

- **v1.1 (current)** — 8 variants per attack family per session (was 3): **2,793 labelled
  sequences** = 57 clean + 2,736 attacked (train towns: 39 clean + 312 per family; unseen
  towns: 18 clean + 144 per family). Raw sessions unchanged. Includes the full analysis code
  (feature extraction, baselines, GRU/TCN/Transformer monitor, fusion, detectability, KITTI
  transfer). Model-ready features are not shipped (~2 GB); rebuild them with
  `code/build_features.py`.
- v1.0 — 1,083 labelled sequences (3 variants per family).

## Splits

| axis | train | test (unseen) |
|------|-------|---------------|
| town | Town03, Town05, Town10HD | Town02, Town04, Town06, Town07 |
| weather | clear/cloudy/wet noon, clear sunset | hard-rain noon, clear night |
| attack family | gradual_pulloff, jump_and_hold, random_walk, zv_freeze | replay, target_bias |

**Hard negatives:** canyon / tunnel sessions with *natural* GNSS degradation and **no
attack** — a detector must not fire on these.

## Collection waves

pilot (2) · core-train 1a/1b (20) · hard-negatives (8) · unseen-town (12) · stress
(11, incl. 3× 20-min long-horizon, highway high-speed, heavy-rain, night) ·
camera-validation (4).

## QA gates (every session passed)

sensor rates within ±2 % · GNSS-vs-GT median within the per-condition band ·
LiDAR-odometry drift < 3 % and path-length error < 5 % · junction events 2–70 / 8 min ·
stationary fraction < 40 %.

## Provenance

CARLA 0.9.15 (UE4 4.26), synchronous mode, 100 Hz world tick, Epic quality, Tesla T4.
LiDAR odometry: KISS-ICP. The full collection and labelling pipeline, the threat model
and the metric definitions are in the author's repository:
<https://github.com/hussain-azmat/carla-gnss-spoofing> (MIT). It is not shipped here.

## Code and trained monitor

Only the wrappers in `scripts/` and our run in `results_mine/` are local. `models/` holds
the author's trained GRU monitor (`gru_monitor_v11.pt`) with its train-only feature
normalization. Result tables for the paper are in the author's repository.

## Our run

Everything below was executed on this dataset; results are in `results_mine/`, run logs in `logs_*.txt`.
The commands below refer to the author's scripts, which are cloned separately.

| step | command | result |
|---|---|---|
| unpack the dataset | from the Yandex.Disk archive `carla-gnss-spoofing-benchmark.zip` into `dataset/` and `data/` | `sha256_dataset.txt` |
| rebuild features | `code/build_features.py` (author's clone) | `features/` (not shipped, ~2 GB) |
| evaluate the shipped checkpoint | `python scripts/run_with_shim.py scripts/eval_shipped.py` | `results_mine/metrics_gru_shipped.csv`, `logs_eval_shipped.txt` |
| baselines | `code/baselines_detect.py` (author's clone) | `results_mine/baselines/`, `logs_baselines.txt` |
| detectability limits | `code/detectability.py` (author's clone) | `results_mine/detectability/` |
| attack-resilient fusion | `code/adaptive_fusion.py` (author's clone) | `results_mine/fusion/`, `logs_fusion.txt` |
| deployability | `python scripts/run_with_shim.py scripts/eff_check.py` | `results_mine/efficiency/`, `logs_efficiency.txt` |
| ramp-rate definition check | `python scripts/run_with_shim.py scripts/ramp_check.py` | `results_mine/ramp_check.parquet` |
| time-to-detect | `python scripts/run_with_shim.py scripts/tte_analysis.py` | `results_mine/error_evolution.parquet` |

`scripts/run_with_shim.py` only substitutes `np.trapz` with `np.trapezoid`: the code was written
for NumPy 1.x, and in NumPy 2.x `np.trapz` no longer exists. The numbers are otherwise produced
by the author's own functions.


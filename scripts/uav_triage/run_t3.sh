#!/bin/bash
# Full reproduction of uav-gnss-triage v4 data generation, matching the author's committed invocations:
#   main  : SEED=20260909, SCHEME=legacy, 60/family (nominal, spoof, gps_degrade, sensor_fault), speed=8
#   top-up: SEED=20260915, SCHEME=hashed, 30 x no_fix_then_ok (gps_degrade), speed=8
# Disk-safe: generate one family chunk -> extract features -> delete .ulg/.px4.txt.
set -x
cd ~/uav-gnss-triage
source ~/ugn_env/bin/activate
mkdir -p ~/data/sih_t3/nominal ~/data/sih_t3/spoof ~/data/sih_t3/gps_degrade ~/data/sih_t3/sensor_fault ~/data/sih_t3_nofix
mkdir -p ~/data/features_t3

python src/sih_generate_flights.py --px4 ~/PX4-Autopilot --out ~/data/sih_t3/nominal --n_per_family 60 --families nominal --seed 20260909 --seed_scheme legacy --speed 8
python src/sih_features.py --sih ~/data/sih_t3/nominal --out ~/data/features_t3/chunk_nominal
rm -f ~/data/sih_t3/nominal/*.ulg ~/data/sih_t3/nominal/*.px4.txt

python src/sih_generate_flights.py --px4 ~/PX4-Autopilot --out ~/data/sih_t3/spoof --n_per_family 60 --families spoof --seed 20260909 --seed_scheme legacy --speed 8
python src/sih_features.py --sih ~/data/sih_t3/spoof --out ~/data/features_t3/chunk_spoof
rm -f ~/data/sih_t3/spoof/*.ulg ~/data/sih_t3/spoof/*.px4.txt

python src/sih_generate_flights.py --px4 ~/PX4-Autopilot --out ~/data/sih_t3/gps_degrade --n_per_family 60 --families gps_degrade --seed 20260909 --seed_scheme legacy --speed 8
python src/sih_features.py --sih ~/data/sih_t3/gps_degrade --out ~/data/features_t3/chunk_gps_degrade
rm -f ~/data/sih_t3/gps_degrade/*.ulg ~/data/sih_t3/gps_degrade/*.px4.txt

python src/sih_generate_flights.py --px4 ~/PX4-Autopilot --out ~/data/sih_t3/sensor_fault --n_per_family 60 --families sensor_fault --seed 20260909 --seed_scheme legacy --speed 8
python src/sih_features.py --sih ~/data/sih_t3/sensor_fault --out ~/data/features_t3/chunk_sensor_fault
rm -f ~/data/sih_t3/sensor_fault/*.ulg ~/data/sih_t3/sensor_fault/*.px4.txt

python src/sih_generate_flights.py --px4 ~/PX4-Autopilot --out ~/data/sih_t3_nofix --n_per_family 30 --families gps_degrade --only_subtype no_fix_then_ok --seed 20260915 --seed_scheme hashed --speed 8
python src/sih_features.py --sih ~/data/sih_t3_nofix --out ~/data/features_t3/chunk_nofix
rm -f ~/data/sih_t3_nofix/*.ulg ~/data/sih_t3_nofix/*.px4.txt

echo T3_GEN_FEATURES_DONE

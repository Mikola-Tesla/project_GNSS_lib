#!/bin/bash
# Mini reproduction: 18 new flights complementing the 9 T1 flights + 8 nominal from T3
# Target composition (with T1 + T3 nominal): nominal 9, spoof 9 (3/subtype), gps_degrade 9 (3/subtype), sensor_fault 8 (4/4) = 35
set -x
cd ~/uav-gnss-triage
source ~/ugn_env/bin/activate
mkdir -p ~/data/sih_mini

for st in drift_coherent drift_incoherent jump; do
  python src/sih_generate_flights.py --px4 ~/PX4-Autopilot --out ~/data/sih_mini --n_per_family 2 --families spoof --only_subtype "$st" --seed 20261030 --seed_scheme hashed --speed 8
done
for st in no_fix_then_ok off_then_ok stuck_then_ok; do
  python src/sih_generate_flights.py --px4 ~/PX4-Autopilot --out ~/data/sih_mini --n_per_family 2 --families gps_degrade --only_subtype "$st" --seed 20261030 --seed_scheme hashed --speed 8
done
for st in baro_stuck mag_stuck; do
  python src/sih_generate_flights.py --px4 ~/PX4-Autopilot --out ~/data/sih_mini --n_per_family 3 --families sensor_fault --only_subtype "$st" --seed 20261030 --seed_scheme hashed --speed 8
done

echo MINI_GEN_DONE

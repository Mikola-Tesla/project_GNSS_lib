#!/bin/bash
# T1 smoke: 1 nominal flight + 1 flight per attack subtype (8) = 9 flights
set -x
cd ~/uav-gnss-triage
source ~/ugn_env/bin/activate
mkdir -p ~/data/sih_run_t1

python src/sih_generate_flights.py --px4 ~/PX4-Autopilot --out ~/data/sih_run_t1 --n_per_family 1 --families nominal --seed 20260909

for st in drift_coherent drift_incoherent jump no_fix_then_ok off_then_ok stuck_then_ok baro_stuck mag_stuck; do
  fam=spoof
  case "$st" in
    no_fix_then_ok|off_then_ok|stuck_then_ok) fam=gps_degrade ;;
    baro_stuck|mag_stuck) fam=sensor_fault ;;
  esac
  python src/sih_generate_flights.py --px4 ~/PX4-Autopilot --out ~/data/sih_run_t1 --n_per_family 1 --families "$fam" --only_subtype "$st" --seed 20260909
done

echo T1_GEN_DONE

#!/bin/bash
# Concatenate per-chunk features and run the headline experiments on the full reproduced dataset.
set -x
cd ~/uav-gnss-triage
source ~/ugn_env/bin/activate

python - <<'EOF'
import pandas as pd, pathlib
base = pathlib.Path('/home/user/data/features_t3')
chunks = sorted(base.glob('chunk_*'))
Ws, Fs = [], []
for c in chunks:
    if (c / 'windows.csv').exists():
        Ws.append(pd.read_csv(c / 'windows.csv'))
    if (c / 'flights.csv').exists():
        Fs.append(pd.read_csv(c / 'flights.csv'))
if not Ws:
    raise SystemExit('no feature chunks found')
W = pd.concat(Ws, ignore_index=True)
F = pd.concat(Fs, ignore_index=True)
out = pathlib.Path('/home/user/data/features_t3_final'); out.mkdir(exist_ok=True)
W.to_csv(out / 'windows.csv', index=False)
F.to_csv(out / 'flights.csv', index=False)
print('windows:', len(W), '| flights:', W.flight_id.nunique())
print('per-family/subtype:')
print(W.groupby(['family', 'subtype'])['flight_id'].nunique().to_string())
EOF

mkdir -p ~/data/reports_t3
python src/sih_model.py --features ~/data/features_t3_final --out ~/data/reports_t3 --reps 5 --e2_reps 3 --e7_epochs 6 --only e0,e1,e2,e5,e7
echo MODEL_RUN_DONE

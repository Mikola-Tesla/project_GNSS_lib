import random, hashlib, sys
from collections import Counter

FAMILIES = ['nominal', 'spoof', 'gps_degrade', 'sensor_fault']
HOMES = [(25.3463, 55.4209, 5.0), (24.4539, 54.3773, 5.0), (24.2075, 55.7447, 260.0),
         (25.1288, 56.3265, 10.0), (25.7895, 55.9432, 5.0), (50.7962, -1.0803, 20.0)]

def draw_config(rng, family, only_subtype=None):
    # nuisance: 4 draws
    rng.uniform(20.0, 120.0); rng.uniform(0.8, 2.5); rng.uniform(0.02, 0.08); rng.uniform(1.5, 4.0)
    if family == 'nominal':
        return 'none'
    rng.uniform(20.0, 70.0)  # onset
    if family == 'spoof':
        rng.uniform(0, 2 * 3.141592653589793)  # heading
        sub = only_subtype or rng.choice(['jump', 'drift_incoherent', 'drift_coherent'])
        if sub == 'jump':
            rng.uniform(20.0, 150.0)
        else:
            rng.uniform(0.5, 5.0)
            rng.choice([0.0, rng.uniform(-0.5, 0.5)])
        return sub
    if family == 'gps_degrade':
        sub = only_subtype or rng.choice(['off_then_ok', 'stuck_then_ok', 'no_fix_then_ok'])
        if sub == 'no_fix_then_ok':
            rng.choice([2, 3])
        else:
            rng.uniform(15.0, 60.0)
        return sub
    if family == 'sensor_fault':
        sub = only_subtype or rng.choice(['baro_stuck', 'mag_stuck'])
        rng.uniform(15.0, 60.0)
        return sub
    return '?'

def replay(seed, family, only_subtype=None):
    rng = random.Random(seed)
    rng.choice(HOMES)  # home
    return draw_config(rng, family, only_subtype)

def main_counts():
    out = {}
    for fam in FAMILIES:
        c = Counter()
        for i in range(60):
            seed = 20260909 * 1000 + FAMILIES.index(fam) * 100 + i
            c[replay(seed, fam)] += 1
        out[fam] = dict(c)
    return out

def topup_counts():
    c = Counter()
    for i in range(30):
        tag = f'{20260915}:gps_degrade:no_fix_then_ok:{i}'
        seed = int(hashlib.sha256(tag.encode()).hexdigest()[:12], 16)
        c[replay(seed, 'gps_degrade', 'no_fix_then_ok')] += 1
    return dict(c)

if __name__ == '__main__':
    mc = main_counts()
    total = 0
    print('=== expected main run composition (SEED 20260909, legacy, 60/family) ===')
    for fam in FAMILIES:
        print(f'{fam:14s}', mc[fam], 'total', sum(mc[fam].values()))
        total += sum(mc[fam].values())
    print('main total:', total)
    tc = topup_counts()
    print('=== expected top-up (SEED 20260915, hashed, 30 no_fix_then_ok) ===', tc)
    gd = Counter(mc['gps_degrade'])
    for k, v in tc.items():
        gd[k] += v
    print('=== combined gps_degrade ===', dict(gd))
    print('=== Table 1 (committed) ===')
    print('nominal 60 | spoof {17 drift_coherent, 22 drift_incoherent, 21 jump} | gps_degrade {30 no_fix, 32 off, 28 stuck} | sensor_fault {29 baro, 31 mag}')

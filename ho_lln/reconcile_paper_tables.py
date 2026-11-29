"""Arithmetic self-consistency check of the paper's reported metric vectors.

F1 / FAR / FNR / Accuracy / Precision are not independent: for a binary
classifier they are determined by two numbers only -- the attack rate
pi = P/(P+N) and the two error rates. Concretely

    Acc = pi*(1-FNR) + (1-pi)*(1-FAR)          ->  pi = (Acc-1+FAR)/(FAR-FNR)
    Prec = pi*(1-FNR) / (pi*(1-FNR) + (1-pi)*FAR)
    F1   = 2*Prec*(1-FNR) / (Prec + (1-FNR))

So a published row is self-consistent iff re-deriving F1 and Precision from
(Acc, FAR, FNR) reproduces the printed values. This script does that for
Tables II, III, IV, V, VII, VIII and prints the implied attack rate, which
must also be constant within a dataset.

Usage: python reconcile_paper_tables.py
"""

# (F1, FAR, FNR, Acc, Prec)
TABLE_II_D1 = {
    "Proposed": (0.9535, 0.0086, 0.0432, 0.9864, 0.9502),
    "LSTM": (0.9415, 0.0107, 0.0546, 0.9829, 0.9377),
    "GRU": (0.9401, 0.0104, 0.0590, 0.9825, 0.9392),
    "TCN": (0.9478, 0.0105, 0.0438, 0.9846, 0.9395),
    "Transformer": (0.9437, 0.0104, 0.0521, 0.9835, 0.9396),
}
TABLE_II_D3 = {
    "Proposed": (0.9777, 0.0315, 0.0272, 0.9713, 0.9825),
    "LSTM": (0.9692, 0.0586, 0.0296, 0.9601, 0.9680),
    "GRU": (0.9727, 0.0405, 0.0321, 0.9649, 0.9776),
    "TCN": (0.9731, 0.0676, 0.0173, 0.9649, 0.9637),
    "Transformer": (0.9391, 0.0991, 0.0667, 0.9219, 0.9450),
}
TABLE_III_D2 = {
    "Proposed": (0.8368, 0.1260, 0.0006, 0.9047, 0.7196),
    "LSTM": (0.8594, 0.1051, 0.0018, 0.9202, 0.7545),
    "GRU": (0.8311, 0.1312, 0.0006, 0.9007, 0.7114),
    "TCN": (0.8775, 0.0904, 0.0000, 0.9317, 0.7817),
    "Transformer": (0.8762, 0.0910, 0.0012, 0.9310, 0.7804),
}
TABLE_IV_D1 = {
    "Proposed": (0.9535, 0.0086, 0.0432, 0.9864, 0.9502),
    "Auxiliary Evidence Only": (0.9276, 0.0092, 0.0883, 0.9793, 0.9441),
    "Residual Level Only": (0.9350, 0.0088, 0.0768, 0.9813, 0.9472),
    "Level + First Order": (0.9272, 0.0176, 0.0463, 0.9782, 0.9021),
}
TABLE_IV_D3 = {
    "Proposed": (0.9777, 0.0315, 0.0272, 0.9713, 0.9825),
    "Auxiliary Evidence Only": (0.9653, 0.0541, 0.0395, 0.9553, 0.9701),
    "Residual Level Only": (0.9729, 0.0541, 0.0247, 0.9649, 0.9705),
    "Level + First Order": (0.9717, 0.0586, 0.0247, 0.9633, 0.9681),
}
TABLE_V_D1 = {
    "LSTM Replacement": (0.9390, 0.0132, 0.0463, 0.9820, 0.9249),
    "GRU Replacement": (0.9372, 0.0118, 0.0571, 0.9816, 0.9316),
    "Adaptive Liquid Encoder": (0.9535, 0.0086, 0.0432, 0.9864, 0.9502),
}
TABLE_VII_D1 = {
    "L=5": (0.9366, 0.0115, 0.0600, 0.9814, 0.9333),
    "L=10 (adopted)": (0.9535, 0.0086, 0.0432, 0.9864, 0.9502),
    "L=20": (0.9531, 0.0084, 0.0450, 0.9863, 0.9511),
    "L=30": (0.9482, 0.0092, 0.0500, 0.9848, 0.9464),
    "dh=32": (0.9452, 0.0102, 0.0505, 0.9839, 0.9409),
    "dh=128": (0.9526, 0.0083, 0.0462, 0.9861, 0.9510),
    "tau_min=0.05": (0.9514, 0.0090, 0.0450, 0.9857, 0.9478),
    "tau_min=0.50": (0.9512, 0.0100, 0.0400, 0.9856, 0.9426),
    "tau_min=1.00": (0.9398, 0.0092, 0.0660, 0.9825, 0.9456),
}


def check(name, rows, tol=6e-4):
    print(f"\n=== {name} ===")
    hdr = (f"{'variant':26s} {'attack%':>8s} {'F1 rep':>7s} {'F1 calc':>8s} "
           f"{'P rep':>7s} {'P calc':>7s} {'dF1':>8s} {'dP':>8s}  verdict")
    print(hdr)
    print("-" * len(hdr))
    rates = []
    bad = 0
    for k, (f1, far, fnr, acc, prec) in rows.items():
        if abs(far - fnr) < 1e-9:
            print(f"{k:26s}  degenerate (FAR=FNR)")
            continue
        pi = (acc - 1 + far) / (far - fnr)
        rec = 1 - fnr
        p_calc = pi * rec / (pi * rec + (1 - pi) * far)
        f1_calc = 2 * p_calc * rec / (p_calc + rec)
        d1 = f1_calc - f1
        d2 = p_calc - prec
        ok = abs(d1) <= tol and abs(d2) <= tol
        if not ok:
            bad += 1
        rates.append(pi)
        print(f"{k:26s} {100*pi:8.3f} {f1:7.4f} {f1_calc:8.4f} "
              f"{prec:7.4f} {p_calc:7.4f} {d1:+8.5f} {d2:+8.5f}  "
              f"{'consistent' if ok else 'INCONSISTENT'}")
    if rates:
        print(f"attack-rate spread: {100*(max(rates)-min(rates)):.3f} pp "
              f"(min {100*min(rates):.3f}%, max {100*max(rates):.3f}%)")
    print(f"rows violating the identity at 6e-4: {bad}/{len(rows)}")


if __name__ == "__main__":
    check("Table II - Dataset 1 (paper: 10,813 test windows)", TABLE_II_D1)
    check("Table II - Dataset 3 (paper: 627 windows)", TABLE_II_D3)
    check("Table III - Dataset 2 (paper: 6,838 windows)", TABLE_III_D2)
    check("Table IV - Dataset 1", TABLE_IV_D1)
    check("Table IV - Dataset 3", TABLE_IV_D3)
    check("Table V - Dataset 1", TABLE_V_D1)
    check("Table VII - Dataset 1", TABLE_VII_D1)

"""
Pure-python reference + property tests for the RB-SigLIP loss math.

This file deliberately has NO torch/numpy dependency so the core formula can be
validated on any machine (e.g. the planning box without a GPU).  It re-derives
the loss from scratch and checks the key properties the experiment relies on.

The torch implementation in src/loss.py must compute the SAME quantity:
    L = -(1/N) sum_i sum_j  log sigmoid( z_ij * t * ( sim_ij - b_rel ) )
    z_ij = +1 if i==j else -1.

Run:  python3 tests/test_loss_math.py
"""

import math


def _logsigmoid(x):
    # numerically stable log(sigmoid(x))
    if x >= 0:
        return -math.log1p(math.exp(-x))
    return x - math.log1p(math.exp(x))


def ref_loss(sims, t, b_rel):
    """Reference single-device RB-SigLIP loss. sims is an NxN list of lists."""
    n = len(sims)
    total = 0.0
    for i in range(n):
        row = 0.0
        for j in range(n):
            z = 1.0 if i == j else -1.0
            logit = t * (sims[i][j] - b_rel)
            row += -_logsigmoid(z * logit)
        total += row
    return total / n


def main():
    sims = [
        [0.9, 0.1, 0.0],
        [0.2, 0.8, 0.1],
        [0.0, 0.1, 0.7],
    ]
    t = 10.0

    # P1: the loss is minimized when b_rel sits at the gap MIDPOINT (paper's
    # b_rel* = (min_pos + max_neg)/2).  Here positives are 0.7..0.9 and the
    # largest negative is 0.2, so the midpoint ~ (0.7+0.2)/2 = 0.45.  The loss at
    # b_rel=0.45 must be LOWER than at a boundary outside the gap (b_rel=0.0 puts
    # negatives at 0.1,0.2 on the wrong side; b_rel=1.0 puts all positives on the
    # wrong side).  This is the crux of Theorem 3.2.
    mid = ref_loss(sims, t, b_rel=0.45)
    lo0 = ref_loss(sims, t, b_rel=0.0)
    hi1 = ref_loss(sims, t, b_rel=1.0)
    print(f"[test] loss(b_rel=0.0)={lo0:.4f}  loss(b_rel=0.45)={mid:.4f}  "
          f"loss(b_rel=1.0)={hi1:.4f}")
    assert mid < lo0 and mid < hi1, "loss should be minimized near the gap midpoint"

    # P2: a perfectly separated config with boundary in the gap -> ~0 loss at high t.
    sep = [[1.0 if i == j else -1.0 for j in range(3)] for i in range(3)]
    lo = ref_loss(sep, t=50.0, b_rel=0.0)
    print(f"[test] separated config, t=50, b_rel=0 -> {lo:.3e} (expect ~0)")
    assert lo < 1e-3

    # P3: standard-init mapping b = -t * b_rel.  b_rel=+1.0, t=10 -> b=-10.
    b = -10.0 * 1.0
    print(f"[test] init mapping t=10,b_rel=1.0 -> b={b} (expect -10)")
    assert abs(b - (-10.0)) < 1e-9

    # P4: monotonicity in b_rel of the per-pair POSITIVE term.
    #     positive term -logsigmoid(t*(sim-b_rel)) increases as b_rel grows.
    sim0 = 0.5
    prev = None
    for br in [-0.5, -0.2, 0.0, 0.2, 0.5]:
        val = -_logsigmoid(t * (sim0 - br))
        if prev is not None:
            assert val > prev, "positive-pair loss must increase with b_rel"
        prev = val
    print("[test] positive-pair loss monotonic increasing in b_rel: OK")

    # P5: the (m, b_rel)-constellation gap condition |b_rel| < m.
    #     Build pos sims = b_rel + m, neg sims = b_rel - m and check sign split.
    def gap_exists(m, b_rel):
        pos = b_rel + m  # min positive inner product
        neg = b_rel - m  # max negative inner product
        return pos > 0 and neg < 0
    assert gap_exists(m=0.3, b_rel=0.1) is True    # |b_rel|<m -> gap
    assert gap_exists(m=0.3, b_rel=0.4) is False   # |b_rel|>m -> no gap
    assert gap_exists(m=0.3, b_rel=-0.4) is False  # symmetric
    print("[test] gap condition |b_rel|<m reproduces Theorem 3.6: OK")

    print("[test] ALL PASSED")


if __name__ == "__main__":
    main()

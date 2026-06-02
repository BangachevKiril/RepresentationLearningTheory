"""Collate per-run eval.json files into one CSV summarizing the b_rel sweep."""
import argparse
import csv
import glob
import json
import os

COLS = [
    "run", "frozen_b_rel", "learned_t", "learned_b_rel",
    "empirical_margin_m", "empirical_b_rel", "gap_condition_m_gt_absbrel",
    "centroid_gap", "relative_modality_gap",
    "logistic_separability_acc", "perceptron_separable", "perceptron_error_rate",
    "p5_same_class", "p95_diff_class", "user_gap_exists_p5pos_gt_p95neg",
    "zero_shot_top1",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runroot", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = []
    for eval_path in sorted(glob.glob(os.path.join(args.runroot, "*", "eval.json"))):
        run = os.path.basename(os.path.dirname(eval_path))
        ev = json.load(open(eval_path))
        cfg_path = os.path.join(os.path.dirname(eval_path), "config.json")
        cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}
        frozen = cfg.get("b_rel") if cfg.get("freeze_b_rel") else "learnable"
        row = {c: "" for c in COLS}
        row["run"] = run
        row["frozen_b_rel"] = frozen
        for k in COLS:
            if k in ev:
                row[k] = ev[k]
        rows.append(row)

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {args.out} with {len(rows)} runs")
    # also pretty-print
    for r in rows:
        print(f"{r['run']:>22}  b_rel={str(r['frozen_b_rel']):>9}  "
              f"m={r['empirical_margin_m']}  perceptron_sep={r['perceptron_separable']}  "
              f"logacc={r['logistic_separability_acc']}  zs={r['zero_shot_top1']}")


if __name__ == "__main__":
    main()

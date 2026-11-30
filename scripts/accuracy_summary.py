"""Usage: accuracy_summary.py <dir>. Reads the final test_acc of each log in <dir> (from scripts/slurm/accuracy.sh) and
writes <dir>/summary.csv (config,gpus,test_acc,ref_acc,diff).
FP32 P100 rows are compared with gpu1.log and must be within 0.01. The FP16 row, if v100_fp16.log and v100_fp32.log
are there (Alex's 1-V100 runs, same settings), is compared with v100_fp32.log and must be within 0.02.
Prints PASS/FAIL per row and exits 1 if any row fails."""
import csv
import os
import sys

d = sys.argv[1]


def final_acc(name):
    acc = [float(l.split()[3]) for l in open(f"{d}/{name}.log") if l.startswith("epoch ") and "test_acc" in l]
    assert acc, f"no test_acc in {name}.log"
    return acc[-1]


# (log, config label, GPUs, reference log, tolerance)
RUNS = [("dp8", "dp=8 (ring)", 8), ("pp4", "pp=4 M=4", 4), ("dp4_pp2", "dp=4 x pp=2 M=4", 8)]
rows = [("gpu1", "1 GPU", 1, "gpu1", 0.01)]
rows += [(log, cfg, n, "gpu1", 0.01) for log, cfg, n in RUNS if os.path.exists(f"{d}/{log}.log")]
if os.path.exists(f"{d}/v100_fp16.log") and os.path.exists(f"{d}/v100_fp32.log"):
    rows += [("v100_fp32", "1 V100 FP32", 1, "v100_fp32", 0.02), ("v100_fp16", "1 V100 FP16", 1, "v100_fp32", 0.02)]

ok = True
with open(f"{d}/summary.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["config", "gpus", "test_acc", "ref_acc", "diff"])
    for log, cfg, n, ref, tol in rows:
        a, r = final_acc(log), final_acc(ref)
        w.writerow([cfg, n, f"{a:.4f}", f"{r:.4f}", f"{a - r:+.4f}"])
        good = abs(a - r) <= tol + 1e-9
        ok &= good
        print(f"{cfg:20s} {n} test_acc {a:.4f} ref {r:.4f} diff {a - r:+.4f} (tol {tol}): {'PASS' if good else 'FAIL'}")
sys.exit(0 if ok else 1)

#!/bin/bash
#SBATCH --job-name=accuracy
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# Milestone 4b Task 4: accuracy parity on CIFAR-10, FP32 on P100. Every run trains the same model with the same
# schedule (--hidden 1024 --layers 3 --batch 256 --lr 0.02 --epochs 5; --layers 3 gives 4 weight layers, so pp = 4
# has one per stage) and prints test_acc after each epoch. Usage: accuracy.sh [DP:PP...], where every dp * pp must
# equal the job's rank count, since each srun spans the whole allocation (a step on a subset segfaults in PMIx/UCX
# wire-up on Discovery). Defaults: 1 rank 1:1; 4 ranks 1:4; 8 ranks 8:1 4:2. pp > 1 uses M = ${MB:-4} micro-batches.
# The plan's runs need three jobs, 1 GPU, 4 GPUs (pp = 4) and 8 GPUs (dp = 8, then dp = 4 x pp = 2), 2 GPUs per node:
#   for n in 1 4 8; do per=$(( n < 2 ? 1 : 2 )); sbatch --account=<acct> --dependency=singleton --nodes=$(( n / per )) \
#     --ntasks-per-node=$per --gres=gpu:p100:$per scripts/slurm/accuracy.sh; done
# debug dry run (2 GPUs, logs kept out of results/):
#   OUT=logs/acc-dry sbatch --account=<acct> --partition=debug --nodes=1 --ntasks-per-node=2 --gres=gpu:p100:2 \
#     scripts/slurm/accuracy.sh 2:1 1:2
# Logs: $OUT/gpu1.log, dp<dp>.log, pp<pp>.log, dp<dp>_pp<pp>.log. Then scripts/accuracy_summary.py results/accuracy.
# cost: ~4 P100 SU per GPU-minute + 1 SU per CPU + 1 SU per 4 GB; ~10, ~40 and ~80 SU per minute for 1, 4 and 8
#   GPUs, a few minutes each
set -euo pipefail
source scripts/env.sh
CIFAR=${CIFAR:-$HOME/data/cifar-10-batches-bin}
[ -f "$CIFAR/test_batch.bin" ] || { echo "no CIFAR-10 at $CIFAR (set CIFAR=...)"; exit 1; }
OUT=${OUT:-results/accuracy}
mkdir -p "$OUT"
np=$SLURM_NTASKS
echo "== $np ranks on $SLURM_JOB_NUM_NODES node(s): $(srun --mpi="$SRUN_MPI" hostname -s | sort | uniq -c | xargs)"
BASE="--data $CIFAR --hidden 1024 --layers 3 --batch 256 --lr 0.02 --epochs 5 --gemm regtile --allreduce ring"
if [ $# = 0 ]; then
  case $np in 1) set -- 1:1 ;; 4) set -- 1:4 ;; *) set -- "$np:1" "$(( np / 2 )):2" ;; esac
fi
for cfg in "$@"; do
  dp=${cfg%:*}; pp=${cfg#*:}
  if (( dp * pp != np )); then echo "skip $cfg: dp * pp != $np ranks"; continue; fi
  if [ "$np" = 1 ]; then name=gpu1; extra=""
  elif [ "$pp" = 1 ]; then name=dp$dp; extra=""
  else
    extra="--pp $pp --microbatches ${MB:-4}"
    if [ "$dp" = 1 ]; then name=pp$pp; else name=dp${dp}_pp$pp; fi
  fi
  echo "== $name: dp=$dp pp=$pp $extra"
  srun --mpi="$SRUN_MPI" ./bin/train $BASE $extra > "$OUT/$name.log"
  grep test_acc "$OUT/$name.log" | tail -1
done

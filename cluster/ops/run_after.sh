#!/bin/bash
# Run a command once every SLURM job whose name starts with PREFIX has left the queue.
#
#   cluster/ops/run_after.sh <job-name-prefix> <command...>
#   cluster/ops/run_after.sh n100k2_ sbatch cluster/slurm/run_grid.sbatch cohort_rte
#   cluster/ops/run_after.sh rte_replay_scale_v5 bash cluster/slurm/launch_units.sh bernoulli_scale_v5
#
# Without SLURM (no squeue), the jobs are this user's LOCAL units under the names launch_units.sh gives SLURM jobs:
# each `python -m midian.run --grid G --methods M` is rte_G__M (rte_G without --methods) and each launcher
# `launch_units.sh G[,G2...]` is rte_G (one name per grid).
#
# Generalises the several one-off "wait for stage N, then launch stage N+1" wrappers. Polls every 10 min, which is
# cheap against squeue and fine for multi-hour stages. Requires the prefix to be non-empty so a typo cannot match all
# jobs and fire immediately.
set -uo pipefail
PREFIX="${1:?usage: run_after.sh <job-name-prefix> <command...>}"; shift
[ $# -gt 0 ] || { echo "no command given" >&2; exit 64; }
jobs_now() {
  if command -v squeue > /dev/null; then squeue -u "$USER" -h -o "%j"; return; fi
  ps -u "$USER" -o args= | awk '
    $1 ~ /(^|\/)python[0-9.]*$/ && / -m midian\.run / {
      g = m = ""; for (i = 2; i < NF; i++) { if ($i == "--grid") g = $(i + 1); if ($i == "--methods") m = $(i + 1) }
      if (g != "") print "rte_" g (m == "" ? "" : "__" m) }
    $1 ~ /(^|\/)bash$/ && $2 ~ /launch_units\.sh$/ { n = split($3, gs, ","); for (j = 1; j <= n; j++) print "rte_" gs[j] }'
}
while true; do
  N=$(jobs_now | grep -c "^$PREFIX") || N=0
  [ "$N" -eq 0 ] && break
  echo "[run_after] $(date +%H:%M) waiting on $N job(s) matching '$PREFIX*'"
  sleep 600
done
echo "[run_after] $(date +%H:%M) '$PREFIX*' drained; running: $*"
exec "$@"

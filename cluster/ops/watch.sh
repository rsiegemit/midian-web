#!/bin/bash
# Watch LOCAL launches and EXIT on any material change, so it surfaces as a task notification (as fleet_watch.sh).
# Run it FIRST after any session restart.
#   [PIDS="p1 p2"] [FILES="driver.out ..."] cluster/ops/watch.sh <grid>...
# Material: a unit of <grid> ending with local-rc >= 2 (3 = an arm wrote no row, 124 = timeout, 137 = OOM), a new
# 'FAILED:' line in its unit logs, a PID of PIDS exiting, a new line in FILES (driver logs), an OOM kill in this
# user's slice (dmesg is not readable here).
. "$(dirname "$(readlink -f "$0")")/../env.sh"
need RTE_DATA
L="$RTE_DATA/logs"
sig() {
  for g in "$@"; do
    grep -cE 'local-rc=([2-9]|[0-9]{2,})' "$L/launch_$g.txt"
    cat "$L/units/rte_${g}__"*.out 2>/dev/null | grep -ac 'FAILED:'
  done
  for p in ${PIDS:-}; do kill -0 "$p" 2>/dev/null && echo "$p"; done
  [ -z "${FILES:-}" ] || cat $FILES | wc -l
  grep '^oom_kill ' "/sys/fs/cgroup/user.slice/user-$(id -u).slice/memory.events"
}
s0=$(sig "$@"); echo "$(date -Is) baseline: $(echo $s0)"
while s1=$(sig "$@"); [ "$s1" = "$s0" ]; do sleep 60; done
echo "$(date -Is) CHANGE: $(echo $s1)"
[ -z "${FILES:-}" ] || tail -n 3 $FILES

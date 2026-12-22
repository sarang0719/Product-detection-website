#!/usr/bin/env bash
# Adopt the existing full-run shell, then retry a failed run at most twice.
set -euo pipefail
run_pid=${1:?existing full-run PID required}
run_log=${VINVL_COCO_RUN_LOG:-/tmp/vinvl_coco_full_run.log}
results=${VINVL_COCO_RESULTS:-results/vinvl_coco_full}
finished() {
  [ -s "$results/scores.json" ] && [ -s "$results/captions.json" ] && [ -s "$results/comparison.png" ]
}

for attempt in 0 1 2; do
  while kill -0 "$run_pid" 2>/dev/null; do
    if finished; then
      printf '%s Full COCO report available.\n' "$(date)"
      exit 0
    fi
    sleep 60
  done
  if finished; then
    printf '%s Full COCO report available.\n' "$(date)"
    exit 0
  fi
  if tail -40 "$run_log" | rg -qi 'Stopped before staging|No space left|quota exceeded'; then
    printf '%s Training stopped at the storage guard.\n' "$(date)"
    exit 1
  fi
  if [ "$attempt" -lt 2 ]; then
    printf '%s Resuming full COCO run after worker exit.\n' "$(date)"
    bash scripts/run_full_coco.sh >> "$run_log" 2>&1 &
    run_pid=$!
  fi
done
printf '%s Full COCO worker exited after two retries. See %s\n' "$(date)" "$run_log"
exit 1

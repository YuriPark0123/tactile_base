#!/bin/bash
# Independent eval health check, every 5 min. Prints one line per problem (and "OK ..." once an hour) to watchdog.log.
cd /workspace/openpi_data/logs
idle=0; n=0; multi=0
while true; do
  now=$(date '+%m-%d %H:%M'); prob=()
  nq=$(ps -eo cmd | grep -c "^/workspace/tactile_base/.venv/bin/python eval_queue.py")
  [ "$nq" -ne 1 ] && prob+=("queue processes=$nq")
  util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
  cur=$(sed -n 2p eval_status.txt)
  if [ "$util" -lt 5 ] && ! echo "$cur" | grep -q "idle"; then idle=$((idle+5)); else idle=0; fi
  [ $idle -ge 20 ] && prob+=("GPU util ${util}% for ${idle} min while '$cur'")
  # Self-heal (2026-12-08): GPU idle >= 30 min while the queue is not idle -> restart the queue (it re-verifies
  # downloads and resumes episodes); at most once per 30 min.
  if [ $idle -ge 30 ] && [ $(( $(date +%s) - ${last_heal:-0} )) -ge 1800 ]; then
    Q=$(ps -eo pid,args | awk '$2=="/workspace/tactile_base/.venv/bin/python" && $3=="eval_queue.py"{print $1}')
    for p in $(ps -eo pid,args | awk '$2 ~ /python$/ && ($3=="scripts/serve_policy.py" || $3 ~ /serve_openvitac.py$/){print $1}'); do
      kill -TERM -$(ps -o pgid= -p $p | tr -d ' ') 2>/dev/null; done
    [ -n "$Q" ] && kill -TERM $Q; sleep 10
    setsid nohup /workspace/tactile_base/.venv/bin/python eval_queue.py >> eval_queue.nohup 2>&1 < /dev/null &
    echo "[$now] HEAL restarted eval_queue after ${idle} min of idle GPU"; last_heal=$(date +%s); idle=0
  fi
  nsim=$(ps -eo cmd | grep -c "^/root/miniconda3/envs/OpenViTac/bin/python.*eval_policy.py")
  if [ "$nsim" -gt 1 ]; then multi=$((multi+1)); else multi=0; fi  # chip runner restarts slow sims: ignore a single overlap
  [ $multi -ge 2 ] && prob+=("$nsim simulators running for 2 checks (stray?)")
  free=$(df -BG / | awk 'NR==2{print $4}' | tr -d G)
  [ "$free" -lt 40 ] && prob+=("disk free ${free} GB")
  age=$(( $(date +%s) - $(stat -c %Y eval_status.txt) ))
  [ $age -gt 900 ] && prob+=("status not updated for $((age/60)) min")
  last=$(ls -t evalnew_*_1*.log 2>/dev/null | head -1)
  [ -n "$last" ] && grep -q "cudaError\|Traceback" "$last" && prob+=("crash in $last")
  [ -f ALERT.txt ] && [ $(( $(date +%s) - $(stat -c %Y ALERT.txt) )) -lt 300 ] && prob+=("queue ALERT: $(tail -1 ALERT.txt)")
  if [ ${#prob[@]} -gt 0 ]; then for p in "${prob[@]}"; do echo "[$now] PROBLEM $p"; done
  elif [ $((n % 12)) -eq 0 ]; then echo "[$now] OK util ${util}% | $cur | disk ${free} GB"; fi
  n=$((n+1)); sleep 300
done

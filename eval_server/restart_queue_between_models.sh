#!/bin/bash
# Restart eval_queue.py (to load code changes) at the next model boundary: wait for one more RESULT line, then
# stop the queue and the policy server, and start the queue again. Processes are matched on their exact argv
# (not pgrep -f), so shells whose command line merely mentions these names are never hit.
cd /workspace/openpi_data/logs
LOG=eval_queue.nohup
n0=$(grep -c " RESULT " $LOG)
until [ $(grep -c " RESULT " $LOG) -gt $n0 ]; do sleep 30; done
sleep 5
Q=$(ps -eo pid,args | awk '$2=="/workspace/tactile_base/.venv/bin/python" && $3=="eval_queue.py"{print $1}')
for p in $(ps -eo pid,args | awk '$2 ~ /python$/ && ($3=="scripts/serve_policy.py" || $3 ~ /serve_openvitac.py$/){print $1}'); do
  kill -TERM -$(ps -o pgid= -p $p | tr -d ' ') 2>/dev/null
done
[ -n "$Q" ] && kill -TERM $Q; sleep 10
setsid nohup /workspace/tactile_base/.venv/bin/python eval_queue.py >> $LOG 2>&1 < /dev/null &
echo "restarted $(date)"

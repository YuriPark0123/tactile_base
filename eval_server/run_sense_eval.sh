#!/bin/bash
# keeps sense_eval.py running
cd /workspace/openpi_data/logs
while true; do /workspace/tactile_base/.venv/bin/python sense_eval.py >> sense_eval.log 2>&1; echo "[$(date '+%m-%d %H:%M:%S')] ALERT sense_eval.py exited ($?), restarting" >> sense_eval.log; sleep 30; done

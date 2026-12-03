#!/usr/bin/env bash
# Runs the cleaning fine-tuning comparison (kevin_experiments/cleaning) end to end on a rented GPU machine.
# Usage on the machine: tar xzf cleaning_bundle.tgz && bash run_cleaning.sh   (from the folder holding kevin_experiments/)
set -uo pipefail
cd "$(dirname "$0")"
R=kevin_experiments/cleaning/results
mkdir -p run_logs
python -c "import scipy, matplotlib, PIL, mujoco" 2>/dev/null || pip install -q scipy matplotlib pillow mujoco numpy 2>&1 | tail -2
python - <<'PY'
import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')
PY
echo "[$(date +%T)] v5 scenes (4 parts in parallel, CPU)"
for p in 0 1 2 3; do
  [ -f $R/v5_scenes_$p.pt ] || ( python -W ignore kevin_experiments/cleaning/v5_scenes.py $p > run_logs/v5_scenes_$p.log 2>&1 ) &
done
wait
ls $R/v5_scenes_?.pt | wc -l | grep -q 4 || { echo "v5 scenes failed"; tail -5 run_logs/v5_scenes_*.log; echo FAILED > run_logs/STATUS; exit 1; }
# 1) the pilot as committed: every method, 1,000 steps.  2) longer runs of the methods that keep their weights.
LONG_ARMS='from scratch|all weights|all weights, 10x smaller steps|decoder only|small add-on (LoRA)|all weights + remember v5'
for STEPS in 1000 5000 20000; do
  if [ $STEPS = 1000 ]; then unset ARMS; else export ARMS="$LONG_ARMS"; fi
  [ -f $R/steps_$STEPS.json ] && continue
  echo "[$(date +%T)] pilot.py STEPS=$STEPS ARMS=${ARMS:-all}"
  STEPS=$STEPS OUT=steps_$STEPS.json python -W ignore kevin_experiments/cleaning/pilot.py > run_logs/pilot_$STEPS.log 2>&1 \
    || { echo "pilot $STEPS failed"; tail -20 run_logs/pilot_$STEPS.log; echo FAILED > run_logs/STATUS; exit 1; }
  mkdir -p $R/weights_steps_$STEPS && mv $R/arm_*.pt $R/weights_steps_$STEPS/ 2>/dev/null
  tail -12 run_logs/pilot_$STEPS.log
done
echo DONE > run_logs/STATUS
echo "[$(date +%T)] all done"

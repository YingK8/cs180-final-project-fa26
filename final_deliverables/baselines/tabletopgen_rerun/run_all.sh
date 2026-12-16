#!/bin/zsh
# Three TabletopGen scenes in a row; a watchdog stops the run if free disk drops below 1.5 GB.
T=/private/tmp/claude-501/s/523687099160/scratchpad/ttg
export HF_HOME=$T/cache/hf TORCH_HOME=$T/cache/torch SSL_CERT_FILE=$($T/env/bin/python -c 'import certifi; print(certifi.where())') PYTORCH_ENABLE_MPS_FALLBACK=1
mkdir -p $HF_HOME $TORCH_HOME
cd $T/repo
( while sleep 20; do free=$(df -k / | awk 'NR==2{print $4}'); if [ $free -lt 1572864 ]; then echo "WATCHDOG: disk below 1.5 GB, stopping"; pkill -f run_scene.py; exit; fi; done ) &
dog=$!
i=1
for p in "chinese tea time on a living room table" "a decorated living room console with candles" "a quiet reading corner with tea and glasses"; do
  echo "######## scene $i: $p"; ../env/bin/python ../run_scene.py $i "$p" || echo "######## scene $i FAILED"
  i=$((i+1))
done
kill $dog

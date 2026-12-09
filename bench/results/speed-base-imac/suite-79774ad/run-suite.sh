#!/bin/bash
# full eval suite, one process per case (same as the runner's own isolation), in case order
cd ~/Documents/GitHub/loadpath || exit 1
D=$HOME/speed-base/suite
V=~/Documents/GitHub/loadpath-evals/.venv
SHA=$(git rev-parse --short HEAD)
OUT=$HOME/speed-base/suite-$SHA
mkdir -p "$OUT"
export LOADPATH_EVAL_INPROCESS=1 PYTHONUNBUFFERED=1 LOADPATH_TET_CACHE="$HOME/speed-base/tetcache-suite-$SHA"
unset LOADPATH_FACTOR_BUDGET_GB
for c in ${CASES:?}; do
  C=$OUT/$c
  [ -f "$C/info" ] && grep -q '^end' "$C/info" && continue
  mkdir -p "$C"; export PROF_LOG="$C/run.log"
  echo "commit $(git rev-parse HEAD) start $(date -u +%FT%TZ) epoch $(date +%s)" > "$C/info"
  /usr/bin/time -l -o "$C/time" $V/bin/python "$D/profile_suite.py" --tier full --jobs 1 --out "$C" "$c" > "$PROF_LOG" 2>&1 &
  t=$!
  bash "$D/watch.sh" $t "$C" > "$C/mem" &
  w=$!
  wait $t; code=$?
  kill $w 2>/dev/null
  echo "end $(date -u +%FT%TZ) epoch $(date +%s) exit $code" >> "$C/info"
  bash "$D/push.sh" "$SHA" >> "$D/push.log" 2>&1
done
echo done > "$OUT/DONE2"

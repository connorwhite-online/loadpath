#!/usr/bin/env bash
# A shared limit on the long runs started by hand (evals, ground truth, seated check, profiling, ...): GitHub gives the
# repo 20 runner slots in all, and on 2026-12-31 eight of these runs held them for hours while the `tests` run for main
# waited, so no commit got a verdict. At most LIMIT (default 4) such runs may be in front of this one; if more are,
# this job fails at once (it holds a slot for seconds, not hours) and says whose runs they are. Runs are served in
# run-id order, so "my turn" means fewer than LIMIT older heavy runs are still going. A run started by a push is exempt
# (its workflow already runs one at a time). Retry later, or run the check locally.
set -euo pipefail
LIMIT=${LIMIT:-4}
if [ "${EVENT:-}" = push ]; then echo "push run: exempt"; exit 0; fi
HEAVY=".github/workflows/evals.yml .github/workflows/truth.yml .github/workflows/product-surfaces.yml .github/workflows/dream-recorder.yml .github/workflows/seated-dofs.yml .github/workflows/profile-case.yml .github/workflows/trace-case.yml .github/workflows/run-study.yml .github/workflows/change-benchmark.yml .github/workflows/interiors.yml .github/workflows/oneshot.yml"
rows=$(for st in in_progress queued pending waiting; do
  gh api "repos/$REPO/actions/runs?status=$st&per_page=100" \
    --jq '.workflow_runs[]|select(.event!="push")|[.id,(.path|split("@")[0]),.actor.login,.created_at,.html_url]|@tsv'
done | sort -u)
ahead=$(printf '%s\n' "$rows" | awk -F'\t' -v me="$RUN_ID" -v list="$HEAVY" \
  'BEGIN{n=split(list,a," ");for(i=1;i<=n;i++)h[a[i]]=1} $1!=""&&($1+0)<(me+0)&&($2 in h){print $0}')
n=$(printf '%s\n' "$ahead" | grep -c . || true)
echo "heavy runs ahead of run $RUN_ID: $n (limit $LIMIT)"
if [ "$n" -ge "$LIMIT" ]; then
  echo "::error::$n long runs are ahead of this one (limit $LIMIT). They are:"
  printf '%s\n' "$ahead" | awk -F'\t' '{print "  " $5 "  " $2 "  by " $3 "  since " $4}'
  echo "Try again when fewer are going (see the board), or run the check locally."
  exit 1
fi

# common.sh: sourced by every driver (paper/experiments/s*/*.sh). Not run on its own.
#
# PATHS (set here, used by every driver)
#   EXPS     paper/experiments
#   TOOLS    $EXPS/tools          the one real copy of every Python tool
#   INPUTS   $EXPS/inputs         starts, bounds, equilibria, near-axis states (pinned in MANIFEST.sha256)
#   HERE     the calling experiment's folder, e.g. $EXPS/s2_designs
#   CODE     $HERE/code           links into tools/: exactly the tools this experiment uses (open it to read them)
#   RUNS     $HERE/runs           where this step writes (on Modal: the Volume; DRY=1: runs/_dry)
#   RESULTS  $HERE/runs           where earlier steps' outputs are read from (the same, but never _dry)
#
# FUNCTIONS
#   run_step DIR CMD...           run CMD (from the repo root, or RUN_CWD) and keep its record in DIR:
#                                   launch.txt  date, host, commit, uncommitted files, memory cap, where, the command
#                                   stdout.log  everything it printed
#                                   DONE        written on success; a step with DONE is skipped on a rerun
#                                 and append a row to $HERE/LOG.md. Locally the command runs under a 12 GB memory
#                                 cap (the laptop: one heavy job at a time; MEMMAX=8G for another cap).
#   check_result DIR              a stage2.py run's verdict: 0 converged and unlinked, 1 not converged (flagged),
#                                 2 crashed (no result.json), 3 linked
#   capped CMD...                 run CMD under the same memory cap (for helpers outside run_step)
#   make_start OUT.h5 ARGS...     tools/poster/make_start.py: build a coil start and its dense check (OUT.json);
#                                 CPU, skipped if OUT.h5 exists
#   flatten MIXED.h5 OUT.h5 EQ    tools/lib/flatten_coils.py: a MixedCoilSet of arcs -> one CoilSet
#   perturb_planar BASE OUT SEED AMP   the seeds' rule: BASE's planar coils with an in-plane low-mode shape change
#                                 (tools/perturb_coils.py --params r_n --modes 3), largest displacement AMP metres
#   score_start COILS EQ BOUNDS OUT.json   tools/score_coils.py: dense check + B.n of one coilset
#   render OUT.html ARGS...       tools/poster/view.py: 3D HTML of coilsets on a plasma (opens offline)
#   minor_radius EQ               print DESC's a of an equilibrium
#   manifest_add FILE...          (re)register files under inputs/ in inputs/MANIFEST.sha256
#
# MODES
#   DRY=1 bash <driver>           build every problem, run nothing: stage2.py gets --maxiter 0, single_stage.py
#                                 --dry; outputs go to runs/_dry/, no LOG rows. Then python
#                                 paper/experiments/tools/problems.py <experiment> writes PROBLEMS.md.
#   Cloud (cloud/app.py sets)     RUNS_ROOT, LOGFILE, COMMIT, DIRTY, WHERE; no memory cap in a container.
set -u
EXPS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$EXPS/../.." && pwd)
TOOLS=$EXPS/tools
INPUTS=$EXPS/inputs
HERE=$(cd "$(dirname "${BASH_SOURCE[1]}")" && pwd)
CODE=$HERE/code
RUNS=${RUNS_ROOT:-$HERE/runs}
RESULTS=$RUNS
LOGFILE=${LOGFILE:-$HERE/LOG.md}
PY=${PY:-python}
export PYTHONPATH=$REPO                      # this repo's DESC
export XLA_FLAGS=--xla_gpu_autotune_level=0

DRYX=""                                      # appended last to every stage2.py call, so it wins
if [ "${DRY:-0}" = 1 ]; then
  RUNS=$RUNS/_dry
  DRYX="--maxiter 0"
fi

# the laptop's memory cap; none where systemd-run does not exist (a cloud container)
if command -v systemd-run > /dev/null && [ "${NO_CAP:-0}" != 1 ]; then
  CAPCMD=(systemd-run --user --scope -q -p MemoryMax="${MEMMAX:-12G}" -p MemorySwapMax=0)
else
  CAPCMD=()
fi
capped() { "${CAPCMD[@]}" "$@"; }

run_step() {
  local dir=$1; shift
  mkdir -p "$dir"
  if [ -f "$dir/DONE" ]; then
    echo "=== skip ${dir#$RUNS/} (DONE)"
    return 0
  fi
  local t0 rc
  t0=$(date '+%F %T')
  {
    echo "date    $t0"
    echo "host    $(hostname)"
    echo "cwd     ${RUN_CWD:-$REPO}"
    echo "commit  ${COMMIT:-$(git -C "$REPO" rev-parse HEAD)}"
    echo "dirty   ${DIRTY:-$(git -C "$REPO" status --short --untracked-files=no -- desc paper | tr '\n' ' ')}"
    echo "memcap  $([ ${#CAPCMD[@]} -gt 0 ] && echo "${MEMMAX:-12G}" || echo none)"
    echo "where   ${WHERE:-local}"
    printf 'cmd     '; printf '%q ' "$@"; echo
  } > "$dir/launch.txt"
  echo "=== ${dir#$RUNS/} start $t0"
  (cd "${RUN_CWD:-$REPO}" && capped "$@") > "$dir/stdout.log" 2>&1
  rc=$?
  [ "${DRY:-0}" = 1 ] || echo "| $t0 | $(date '+%T') | ${dir#$RUNS/} | $rc |" >> "$LOGFILE"
  echo "=== ${dir#$RUNS/} end $(date '+%T') exit $rc"
  [ $rc -eq 0 ] && touch "$dir/DONE"
  return $rc
}

check_result() {
  $PY - "$1/result.json" <<'PY'
import json, sys
try:
    r = json.load(open(sys.argv[1]))
except (OSError, ValueError):
    print("=== no result.json (crashed?)"); sys.exit(2)
if r["result"]["linked"]:
    print("=== ended LINKED"); sys.exit(3)
if not r["solver"]["success"]:
    print("=== did NOT converge (flagged)"); sys.exit(1)
PY
}

# ---- starts and renders (CPU, one at a time) ----
make_start() {
  local out=$1; shift
  [ -f "$out" ] && { echo "=== exists ${out#$INPUTS/}"; return 0; }
  mkdir -p "$(dirname "$out")"
  (cd "$REPO" && JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 \
    capped $PY "$TOOLS/poster/make_start.py" "$@" --device cpu --out "$out") > "${out%.h5}.log" 2>&1
  local rc=$?
  echo "=== make_start ${out#$INPUTS/} exit $rc: $(grep -iE 'verdict|FEASIBLE|FAILS|linked' "${out%.h5}.log" | tail -1 | cut -c1-200)"
  return $rc
}
flatten() {
  (cd "$REPO" && capped $PY "$TOOLS/lib/flatten_coils.py" "$1" "$2" --eq "$3") > "${2%.h5}_flatten.log" 2>&1
}
perturb_planar() {
  (cd "$REPO" && $PY "$TOOLS/perturb_coils.py" "$1" "$2" --params r_n --modes 3 --seed "$3" --amp "$4") \
    > "${2%.h5}.log" 2>&1
}
score_start() {
  (cd "$REPO" && capped $PY "$TOOLS/score_coils.py" "$@" 2>/dev/null | tail -1 | cut -c1-200)
}
render() {
  local out=$1; shift
  (cd "$REPO" && JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 \
    capped $PY "$TOOLS/poster/view.py" "$out" "$@" --device cpu) > "${out%.html}.log" 2>&1 && echo "=== rendered $out"
}
minor_radius() {
  (cd "$REPO" && $PY -c "
import sys; sys.path.insert(0, '$TOOLS/lib'); import device; device.setup('cpu')
from dense_check import load_equilibrium; print(float(load_equilibrium('$1').compute('a')['a']))" 2>/dev/null | tail -1)
}
manifest_add() {
  local f rel
  for f in "$@"; do
    [[ $f == "$INPUTS"/* ]] || continue
    rel=${f#$INPUTS/}
    sed -i "\|  $rel\$|d" "$INPUTS/MANIFEST.sha256"
    (cd "$INPUTS" && sha256sum "$rel") >> "$INPUTS/MANIFEST.sha256"
  done
}

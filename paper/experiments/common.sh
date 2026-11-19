# Sourced by every experiment driver (paper/experiments/s*/*.sh). Not run on its own.
#
# Sets:  REPO PAPER IN (paper/inputs)  EXP (the calling experiment's folder)  RUNS ($EXP/runs)  PY
# Gives: run_step DIR CMD...   run CMD in DIR's terms under the 12 GB memory cap (one heavy job at a time on the
#                              laptop, EXPERIMENTS.md section 0 "machine"), and keep the record:
#            DIR/launch.txt    date, host, working directory, commit, dirty files, the exact command
#            DIR/stdout.log    everything the command printed
#            DIR/DONE          written on exit code 0; a step with DONE is skipped on a rerun (delete it to redo)
#            $EXP/LOG.md       one table row per launch: start, end, step, exit code
#        RUN_CWD=dir run_step ...  runs the command from that directory (near_axis/ scripts need their own folder).
#        MEMMAX=8G ...             a different memory cap.
# DRY=1 bash <driver>  build-only check of every run the driver would launch: stage2.py gets --maxiter 0 (builds
#        the problem, prints and saves its card, problem.json, and the start's dense check, then exits), outputs go
#        to $EXP/runs/_dry/, and no LOG.md rows are written. Then: python paper/experiments/problems.py $EXP
#        writes $EXP/PROBLEMS.md from the cards.
# Cloud (cloud/app.py sets these): RUNS_ROOT (outputs on the Modal Volume), LOGFILE (launch rows, merged into LOG.md
#        by cloud/harvest.py), COMMIT and DIRTY (the shipped code's git state), WHERE (modal:<gpu>); no memory cap
#        there (no systemd-run).
set -u
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
PAPER=$REPO/paper
IN=$PAPER/inputs
EXP=$(cd "$(dirname "${BASH_SOURCE[1]}")" && pwd)
RUNS=${RUNS_ROOT:-$EXP/runs}   # RUNS_ROOT: the cloud wrapper points it at the Modal Volume (cloud/app.py)
LOGFILE=${LOGFILE:-$EXP/LOG.md}
DRYX=""
if [ "${DRY:-0}" = 1 ]; then
  RUNS=$RUNS/_dry
  DRYX="--maxiter 0"   # appended last to every stage2.py call, so it wins
fi
PY=${PY:-python}
export PYTHONPATH=$REPO
export XLA_FLAGS=--xla_gpu_autotune_level=0

# the laptop's memory cap (systemd scope); skipped where systemd-run does not exist (a cloud container)
if command -v systemd-run > /dev/null && [ "${NO_CAP:-0}" != 1 ]; then
  CAPCMD=(systemd-run --user --scope -q -p MemoryMax="${MEMMAX:-12G}" -p MemorySwapMax=0)
else
  CAPCMD=()
fi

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
  (cd "${RUN_CWD:-$REPO}" && "${CAPCMD[@]}" "$@") > "$dir/stdout.log" 2>&1
  rc=$?
  [ "${DRY:-0}" = 1 ] || echo "| $t0 | $(date '+%T') | ${dir#$RUNS/} | $rc |" >> "$LOGFILE"
  echo "=== ${dir#$RUNS/} end $(date '+%T') exit $rc"
  [ $rc -eq 0 ] && touch "$dir/DONE"
  return $rc
}

# ---- coil starts (EXPERIMENTS.md: new starts are built with the poster's coil_sandbox/make_start.py) ----
# make_start OUT.h5 [make_start.py args]   the poster script, its own DESC (DESC2-poster, via its boot.py), CPU,
#                                          under the memory cap, one at a time (2.3 GB peak; never in parallel);
#                                          log in OUT.log, the start's own dense check in OUT.json. Skips an
#                                          existing OUT.
# flatten OUT_mixed.h5 OUT.h5 EQ           paper/lib/flatten_coils.py (arcs: MixedCoilSet -> one CoilSet)
# manifest_add FILE ...                    (re)write FILE's line in inputs/MANIFEST.sha256
POSTER=${POSTER:-/home/singh/Documents/DESC2-poster/coil_sandbox}
make_start() {
  local out=$1; shift
  [ -f "$out" ] && { echo "=== exists ${out#$IN/}"; return 0; }
  mkdir -p "$(dirname "$out")"
  (cd "$POSTER" && PYTHONPATH= JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 \
    systemd-run --user --scope -q -p MemoryMax="${MEMMAX:-12G}" -p MemorySwapMax=0 \
    $PY make_start.py "$@" --device cpu --out "$out") > "${out%.h5}.log" 2>&1
  local rc=$?
  echo "=== make_start ${out#$IN/} exit $rc: $(grep -iE 'verdict|FEASIBLE|FAILS|linked' "${out%.h5}.log" | tail -1 | cut -c1-200)"
  return $rc
}
flatten() {
  (cd "$REPO" && systemd-run --user --scope -q -p MemoryMax="${MEMMAX:-12G}" -p MemorySwapMax=0 \
    $PY paper/lib/flatten_coils.py "$1" "$2" --eq "$3") > "${2%.h5}_flatten.log" 2>&1
}
manifest_add() {
  local f rel
  for f in "$@"; do
    [[ $f == "$IN"/* ]] || continue   # only files under paper/inputs are registered
    rel=${f#$IN/}
    sed -i "\|  $rel\$|d" "$IN/MANIFEST.sha256"
    (cd "$IN" && sha256sum "$rel") >> "$IN/MANIFEST.sha256"
  done
}

# render OUT.html --eq EQ --bounds B.json --h5 NAME=PATH [--h5 ...]
#     the poster's coil_sandbox/view.py: self-contained 3D HTML (opens offline) with every physical coil, the plasma
#     boundary, the closest coil-coil approach, each coil's tightest-curvature point, linked pairs and the dense-check
#     numbers. Every accepted result is rendered and looked at before it is called better (EXPERIMENTS.md section 0).
render() {
  local out=$1; shift
  (cd "$POSTER" && PYTHONPATH= JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 \
    systemd-run --user --scope -q -p MemoryMax="${MEMMAX:-12G}" -p MemorySwapMax=0 \
    $PY view.py "$out" "$@" --device cpu) > "${out%.html}.log" 2>&1 && echo "=== rendered $out"
}

# check_result DIR    reads DIR/result.json (stage2.py): 0 converged and unlinked, 1 not converged (flagged),
#                     2 no result.json (crashed), 3 linked. Chains stop on 2 and 3 and go on, flagged, on 1.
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

# ---- seeds (rule decided 2026-11-19: perturbed shapes) ----
# minor_radius EQ                        DESC's a of an equilibrium (.h5 or desc.examples name), printed
# perturb_planar BASE.h5 OUT.h5 SEED AMP  the seed's coils: BASE's FourierPlanar coils with a seeded in-plane, low-mode
#                                        shape change (../perturb_coils.py --params r_n --modes 3), largest point
#                                        displacement AMP metres; log in OUT.log
minor_radius() {
  (cd "$REPO" && $PY -c "
import sys; sys.path.insert(0, 'paper/lib'); import device; device.setup('cpu')
from dense_check import load_equilibrium; print(float(load_equilibrium('$1').compute('a')['a']))" 2>/dev/null | tail -1)
}
perturb_planar() {
  (cd "$REPO" && $PY "$PAPER/experiments/perturb_coils.py" "$1" "$2" --params r_n --modes 3 --seed "$3" \
    --amp "$4") > "${2%.h5}.log" 2>&1
}

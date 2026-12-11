#!/bin/bash
# s1, the faces sweep: field error vs number of planar faces per coil (EXPERIMENTS.md section 1).
#
#   bash paper/experiments/s1_faces/run_sweep.sh [QA] [QH] [JORGE]              every run (default QA QH)
#   CLASSES="arc4 arc5" CAPS="nocap 60" SEEDS="0 5" bash ...                    a subset (any combination)
#   RUNS_ROOT=<dir> EXTRA_ARGS="--pc-plasma-mn 64,64" CLASSES=... bash ...      a test of a setting, kept apart
#
# Reads     inputs/starts/faces_pert/<CFG>_s<seed>/<class>.h5    (build_starts.sh)
# Writes    runs/<CFG>/<class>/<cap>/s<seed>/                    stage2 records + score.json; table: table.py
# Runs on   Modal A100s, one container per run (cloud jobs s1_QA, s1_QH); ~70 A100-h in all
source "$(dirname "$0")/../common.sh"

# ---- the design matrix (1.8) ----
USER_CLASSES=${CLASSES:-}; USER_CAPS=${CAPS:-}   # a subset given on the command line wins for every CFG
CLS_ALL=${CLASSES:-planar1 arc2 arc3 arc4 arc5 arc6 arc7 arc8 modular}
#   planar1   FourierPlanarCoil N 8
#   arc2..8   PiecewisePlanarArcCoil B = 2..8 faces, M 5, free hinges
#   modular   FourierXYZCoil N 8 (phase pin, relative speed within +-0.5 of the mean): the smooth-coil floor
CAPS_ALL=${CAPS:-nocap 90 60 30}   # arcs only: turning-angle cap per hinge (deg); planar1 and modular: nocap
declare -A SEEDLIST=([QA]="0 1 2 3" [QH]="0 1 2 3 4 5 6 7" [JORGE]="0 1 2 3")
declare -A MAXITER=([QA]=800 [QH]=800 [JORGE]=800)   # QH 1600 -> 800, decided 2026-11-30 (user): unconverged runs accepted, reported
# row slots (top-k rule: hold every in-band row at the start with margin; worst-case dry builds 2026-12-01, user):
# QH s7 starts at d_pc 0.37 of the bound, 25045 plasma-coil rows in band; QH arc2 s7 111841 coil-coil rows
declare -A PCK=([QA]=20000 [QH]=40000 [JORGE]=5000)   # JORGE 40000 -> 5000 with the 24 x 48 grid (2026-12-10, user)
# JORGE (added 2026-12-08, EXPERIMENTS.md 4): the Jorge 2022 QI, NFP 1, 12 coils per half period; the cut-down matrix
# (6 classes, caps nocap and 60); plasma-coil rows on 48 x 96 (half surface): 32 x 32 is too coarse at NFP 1 with
# boundary curvature up to ~100 /m (k: dry builds)

for CFG in ${*:-QA QH}; do
  EQ=precise_$CFG                                    # desc.examples, vacuum, fixed boundary
  BOUNDS=$INPUTS/bounds/faces_precise_$CFG.json      # Gil's QA set on QA, QH set on QH
  CLASSES=$CLS_ALL; ARC_CAPS=$CAPS_ALL; PCMN=32,32; EVALMN=25,25; CFGX=()
  if [ "$CFG" = JORGE ]; then
    EQ=$INPUTS/equilibria/jorge_vac.h5               # vacuum, fixed boundary (s4's)
    BOUNDS=$INPUTS/bounds/gil_jorge_L40.json         # Gil's QH set at Jorge's a, L 2.9 m per coil (4.2)
    CLASSES=${USER_CLASSES:-planar1 arc2 arc3 arc4 arc6 modular}; ARC_CAPS=${USER_CAPS:-nocap 60}; PCMN=24,48
    # objective on 25 x 100 (NFP 1: 25 x 25 over the whole torus was aliased, 4.7x on arc4), coil-coil rows
    # among each coil's 5 nearest coils, 30000 slots (decided 2026-12-10, user; test 82292, s1 LOG)
    EVALMN=25,100; CFGX=(--cc-neighbors 5)
    # plasma-coil rows on 24 x 48, k 5000 (was 48 x 96, k 40000; never active on Jorge, dpc ~1.96x at the end):
    # 1.8x per step (Modal test s1_test_jorge_pc; decided 2026-12-10, user). The dense check is unchanged.
  fi
  for CLS in $CLASSES; do
    [[ $CLS == arc* ]] && caps=$ARC_CAPS || caps=nocap
    for CAP in $caps; do
      for SEED in ${SEEDLIST[$CFG]}; do
        [[ -n "${SEEDS:-}" && " $SEEDS " != *" $SEED "* ]] && continue
        START=$INPUTS/starts/faces_pert/${CFG}_s$SEED/$CLS.h5
        CCK=80000; [[ $CFG == QH && $CLS == arc2 ]] && CCK=160000; [[ $CFG == JORGE ]] && CCK=30000
        OUT=$RUNS/$CFG/$CLS/$([ "$CAP" = nocap ] && echo nocap || echo turn$CAP)/s$SEED
        [ -f "$START" ] || { echo "=== MISSING start $START (run build_starts.sh)"; continue; }

        ARGS=(
          --eq "$EQ" --vacuum --start "$START" --bounds "$BOUNDS" --out "$OUT"
          # objective: QuadraticFlux on LinearGrid(25, 25), coil field only (Biot-Savart on LinearGrid(N=50))
          --eval-mn "$EVALMN" --field-n 50
          # hard constraints: the bounds; |kappa| on LinearGrid(N=300); coil-coil rows (gap from the coils,
          # select 2.5 x bound, 80000 rows; QH arc2 160000)
          --curv-grid linear --curv-n 300 --cc-gap coils --cc-sel 2.5 --cc-k "$CCK"
          # plasma-coil top-k rows on the hard minimum's 32 x 32 grid (half surface), a 3 mm margin per row,
          # 20000 slots on QA, 40000 on QH (decided 2026-12-01, user: the hard minimum stalled planar1 and
          # arc2/turn30; LOG.md)
          --pc-mode rows --pc-plasma-mn "$PCMN" --pc-gap 0.003 --pc-k "${PCK[$CFG]}"
          # link guard: signed per-pair rows at initial penalty 1e8 (decided 2026-12-01, user: arc3/arc4 seeds
          # linked in the first inner step without it; LOG.md)
          --exp-pair-rows signed --link-mu 1e8
          # each current within 1 -+ 0.5 of the mean (their sum is fixed)
          --current-band 0.5
          "${CFGX[@]}"
          # solver: lsq-auglag-composite (section 0 defaults)
          --maxiter "${MAXITER[$CFG]}"
        )
        [ "$CAP" != nocap ] && ARGS+=(--turn-max "$CAP")
        # EXTRA_ARGS: tests of a setting before it is adopted (with RUNS_ROOT elsewhere); empty in the sweep
        [ -n "${EXTRA_ARGS:-}" ] && read -ra EXTRA <<< "$EXTRA_ARGS" && ARGS+=("${EXTRA[@]}")
        run_step "$OUT" $PY "$CODE/stage2.py" "${ARGS[@]}" $DRYX
        grep -E "^SOLVER|^RESULT" "$OUT/run.log" 2>/dev/null | cut -c1-250

        # score: dense check + B.n metric (i) on 96 x 72
        if [ -f "$OUT/result.h5" ] && [ ! -f "$OUT/score.json" ]; then
          (cd "$REPO" && capped $PY "$CODE/score_coils.py" "$OUT/result.h5" "$EQ" "$BOUNDS" "$OUT/score.json") \
            > "$OUT/score.log" 2>&1
          tail -1 "$OUT/score.log" | cut -c1-250
        fi
      done
    done
  done
done
echo "=== faces sweep done $(date +%T)"

# Sourced by the s4_jorge drivers (after ../common.sh): what every Jorge run shares (EXPERIMENTS.md 4.3).
EQ=$INPUTS/equilibria/jorge_vac.h5          # Jorge 2022 one-period QI, vacuum, NFP 1
BOUNDS=$INPUTS/bounds/gil_jorge_L40.json    # Gil's QH set at a = 0.12498 m, per-coil length 40 m x f, rounded to 2.9 m
STARTS=$INPUTS/starts/jorge                 # s<k>/{planar,hinged,free}.h5 (build_starts.sh)
SEEDLIST=${SEEDS:-1 2 3 4}
export XLA_PYTHON_CLIENT_MEM_FRACTION=${MEMFRAC:-0.92}   # the pointwise B.n cap needs it on an 8 GB GPU

COMMON=(
  --eq "$EQ" --vacuum
  # objective: QuadraticFlux on LinearGrid(25,25,NFP 1, sym) (the stage2 default; kept, 4.3)
  # hard constraints: the bounds; |kappa| on LinearGrid(N=300); coil-coil rows on 1025 nodes per coil (gap from the
  # node spacing), starting k 30000; plasma-coil hard minimum on the symmetric half surface 48 x 96, 257 nodes per
  # coil; currents within 1 -+ 0.5 of the mean
  --bounds "$BOUNDS"
  --curv-grid linear --curv-n 300
  --cc-gap bounds --row-n 512 --cc-k 30000
  --pc-plasma-mn 48,96 --pc-plasma-sym half --pc-row-n 128
  --current-band 0.5
  --maxiter 800
)
LEVEL=(--horizontal-hinges --hinge-zmax-rel 0.025)   # hinged: each coil's hinges level, mid-height within 0.025 m

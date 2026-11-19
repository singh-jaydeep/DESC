# Sourced by the s4_jorge drivers (after ../common.sh): the settings every Jorge run shares (EXPERIMENTS.md 4.3).
EQ=$IN/equilibria/jorge_vac.h5                 # Jorge 2022 one-period QI, vacuum, NFP 1
BND=$IN/bounds/gil_jorge_L40.json              # Gil's QH set at a = 0.12498 m, per-coil length 40 m x f = 2.94 m
ST=$IN/starts/jorge                            # s<k>/{planar,hinged,free}.h5, r/a 3.4 3.5 3.6 3.7 (build_starts.sh)
SEEDLIST=${SEEDS:-1 2 3 4}
export XLA_PYTHON_CLIENT_MEM_FRACTION=${MEMFRAC:-0.92}   # the pointwise B.n cap needs it on an 8 GB GPU
# QuadraticFlux on LinearGrid(25,25,NFP 1, sym) (stage2 default; open item 4.3); current band +-0.5; maxiter 800;
# coil-coil rows on 1025 nodes per coil (gap from node_gap_estimate), starting k 30000; plasma-coil hard minimum on
# the symmetric half surface 48 x 96, 257 nodes per coil; curvature on LinearGrid(N=300).
BASE="--eq $EQ --bounds $BND --vacuum --current-band 0.5 --maxiter 800 --cc-gap bounds --row-n 512 --cc-k 30000
--pc-plasma-mn 48,96 --pc-plasma-sym half --pc-row-n 128 --curv-grid linear --curv-n 300"
LEVEL="--horizontal-hinges --hinge-zmax-rel 0.025"      # each coil's hinges level, mid-height within 0.025 m of the axis

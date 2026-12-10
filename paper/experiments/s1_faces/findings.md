# s1 faces sweep: findings (QA and QH final; JORGE rerun in progress)

Status 2026-12-10. QA: 120/120 runs (4 seeds); QH: 240/240 (8 seeds). Every run KKT (gtol) or maxiter 800 (accepted
2026-11-30, user), unlinked; within 1% of every bound except QH planar1/s0 (d_cc 0.033 of bound: infeasible, decision
open). Settings: EXPERIMENTS.md 1 (plasma-coil rows 32 x 32, 3 mm margin, link guard, current band 0.5); objective
grid resolved on QA/QH (B.n on the objective grid = B.n on a fine grid, ratio 1.00; LOG 2026-12-09).
JORGE: the Modal results (`runs/_JORGE_modal_1209/`) are superseded (aliased objective grid on NFP 1); the rerun
with `--eval-mn 25,100 --cc-neighbors 5 --cc-k 30000` runs on stellar from 2026-12-10 (LOG).

Data: per-run records in `runs/<CFG>/<class>/<cap>/s<seed>/` (run.log, score.json, result.json in git; result.h5
coilsets in the data tarball, gitignored); all rows in `runs/faces.csv` (regenerate: `python table.py`).
Narrative and best-of-seeds discussion: `LOG.md` 2026-12-08 (QA) and 2026-12-09 (QH).

Open (with the user): QH renders review.

QH planar1/s0 (decided 2026-12-10, user): the AL stalls after outer 1 (0 inner iterations in outers 2-4,
"subproblems repeatedly stalled", not KKT) and ends tangled (d_cc 0.033 of the bound). An identical rerun on other
hardware (laptop RTX 5070 vs stellar B200, `runs/_tests_1210_p1s0/`) reproduced it to 4 digits: deterministic, not a
bad seed (every planar1 start violates d_cc/d_pc; s7's more). No setting is changed for it (section 0: x_scale "jac"
everywhere); the record stays.

**Paper wording (user, 2026-12-10):** "One of the 360 QA/QH runs (QH planar1, seed 0) stalls before convergence. The
best of the seeds is unaffected, because seeds 1-7 agree to within 0.5% (2.265-2.278e-2). Every converged coilset
meets every stated bound to within 1%."

## Summary table (`python table.py`, bn_mean = mean |B.n| / mean |B| on the dense check; feasible = strict / within 1%)

| config | class | faces | cap | rows | converged | feasible / within 1% | bn_mean min / median / max | median / modular median | best / best modular |
|---|---|---|---|---|---|---|---|---|---|
| precise_QA | planar | 1 | nocap | 4 | 4 | 0 / 4 | 2.827e-02 / 2.829e-02 / 2.834e-02 | 97.244 | 97.432 |
| precise_QA | arc | 2 | nocap | 4 | 4 | 0 / 4 | 1.107e-03 / 1.657e-03 / 2.644e-03 | 5.697 | 3.815 |
| precise_QA | arc | 2 | turn90 | 4 | 4 | 0 / 4 | 1.652e-03 / 2.238e-03 / 3.073e-03 | 7.693 | 5.694 |
| precise_QA | arc | 2 | turn60 | 4 | 4 | 0 / 4 | 8.622e-03 / 1.320e-02 / 1.435e-02 | 45.366 | 29.712 |
| precise_QA | arc | 2 | turn30 | 4 | 4 | 0 / 4 | 2.948e-02 / 3.811e-02 / 4.114e-02 | 131.027 | 101.575 |
| precise_QA | arc | 3 | nocap | 4 | 4 | 1 / 4 | 4.034e-04 / 4.424e-04 / 5.167e-04 | 1.521 | 1.390 |
| precise_QA | arc | 3 | turn90 | 4 | 4 | 1 / 4 | 4.025e-04 / 4.428e-04 / 4.710e-04 | 1.522 | 1.387 |
| precise_QA | arc | 3 | turn60 | 4 | 4 | 0 / 4 | 5.224e-04 / 5.799e-04 / 6.165e-04 | 1.994 | 1.800 |
| precise_QA | arc | 3 | turn30 | 4 | 4 | 0 / 4 | 1.998e-03 / 2.059e-03 / 2.412e-03 | 7.078 | 6.886 |
| precise_QA | arc | 4 | nocap | 4 | 4 | 2 / 4 | 3.330e-04 / 3.372e-04 / 3.507e-04 | 1.159 | 1.147 |
| precise_QA | arc | 4 | turn90 | 4 | 4 | 2 / 4 | 3.341e-04 / 3.364e-04 / 3.397e-04 | 1.156 | 1.151 |
| precise_QA | arc | 4 | turn60 | 4 | 4 | 1 / 4 | 3.352e-04 / 3.411e-04 / 3.448e-04 | 1.173 | 1.155 |
| precise_QA | arc | 4 | turn30 | 4 | 4 | 1 / 4 | 3.745e-04 / 3.851e-04 / 3.890e-04 | 1.324 | 1.291 |
| precise_QA | arc | 5 | nocap | 4 | 4 | 3 / 4 | 3.201e-04 / 3.207e-04 / 3.215e-04 | 1.103 | 1.103 |
| precise_QA | arc | 5 | turn90 | 4 | 4 | 3 / 4 | 3.167e-04 / 3.233e-04 / 3.254e-04 | 1.112 | 1.091 |
| precise_QA | arc | 5 | turn60 | 4 | 4 | 2 / 4 | 3.173e-04 / 3.226e-04 / 3.289e-04 | 1.109 | 1.093 |
| precise_QA | arc | 5 | turn30 | 4 | 4 | 2 / 4 | 3.215e-04 / 3.264e-04 / 3.394e-04 | 1.122 | 1.108 |
| precise_QA | arc | 6 | nocap | 4 | 4 | 4 / 4 | 3.077e-04 / 3.092e-04 / 3.118e-04 | 1.063 | 1.060 |
| precise_QA | arc | 6 | turn90 | 4 | 4 | 2 / 4 | 3.074e-04 / 3.113e-04 / 3.125e-04 | 1.070 | 1.059 |
| precise_QA | arc | 6 | turn60 | 4 | 4 | 4 / 4 | 3.061e-04 / 3.095e-04 / 3.138e-04 | 1.064 | 1.055 |
| precise_QA | arc | 6 | turn30 | 4 | 4 | 2 / 4 | 3.053e-04 / 3.134e-04 / 3.206e-04 | 1.078 | 1.052 |
| precise_QA | arc | 7 | nocap | 4 | 4 | 4 / 4 | 3.013e-04 / 3.054e-04 / 3.085e-04 | 1.050 | 1.038 |
| precise_QA | arc | 7 | turn90 | 4 | 4 | 4 / 4 | 3.048e-04 / 3.072e-04 / 3.086e-04 | 1.056 | 1.050 |
| precise_QA | arc | 7 | turn60 | 4 | 4 | 4 / 4 | 3.027e-04 / 3.063e-04 / 3.067e-04 | 1.053 | 1.043 |
| precise_QA | arc | 7 | turn30 | 4 | 4 | 3 / 4 | 3.045e-04 / 3.056e-04 / 3.077e-04 | 1.051 | 1.049 |
| precise_QA | arc | 8 | nocap | 4 | 4 | 4 / 4 | 2.921e-04 / 2.948e-04 / 3.039e-04 | 1.014 | 1.007 |
| precise_QA | arc | 8 | turn90 | 4 | 4 | 4 / 4 | 2.956e-04 / 2.964e-04 / 3.050e-04 | 1.019 | 1.019 |
| precise_QA | arc | 8 | turn60 | 4 | 4 | 4 / 4 | 2.955e-04 / 2.961e-04 / 3.008e-04 | 1.018 | 1.018 |
| precise_QA | arc | 8 | turn30 | 4 | 4 | 3 / 4 | 2.958e-04 / 3.004e-04 / 3.284e-04 | 1.033 | 1.019 |
| precise_QA | modular | - | nocap | 4 | 4 | 0 / 4 | 2.902e-04 / 2.909e-04 / 2.924e-04 | 1.000 | 1.000 |
| precise_QH | planar | 1 | nocap | 8 | 7 | 0 / 7 | 2.265e-02 / 2.270e-02 / 2.355e-02 | 27.544 | 27.538 |
| precise_QH | arc | 2 | nocap | 8 | 8 | 0 / 8 | 3.400e-03 / 4.087e-03 / 5.813e-03 | 4.958 | 4.134 |
| precise_QH | arc | 2 | turn90 | 8 | 8 | 0 / 8 | 4.383e-03 / 5.120e-03 / 6.092e-03 | 6.212 | 5.329 |
| precise_QH | arc | 2 | turn60 | 8 | 8 | 0 / 8 | 7.725e-03 / 9.465e-03 / 1.183e-02 | 11.483 | 9.391 |
| precise_QH | arc | 2 | turn30 | 8 | 7 | 0 / 8 | 3.523e-02 / 3.760e-02 / 4.044e-02 | 45.619 | 42.830 |
| precise_QH | arc | 3 | nocap | 8 | 8 | 0 / 8 | 1.300e-03 / 1.352e-03 / 1.605e-03 | 1.640 | 1.580 |
| precise_QH | arc | 3 | turn90 | 8 | 8 | 0 / 8 | 1.380e-03 / 1.502e-03 / 1.705e-03 | 1.822 | 1.677 |
| precise_QH | arc | 3 | turn60 | 8 | 8 | 0 / 8 | 1.640e-03 / 1.800e-03 / 2.137e-03 | 2.183 | 1.994 |
| precise_QH | arc | 3 | turn30 | 8 | 8 | 0 / 8 | 2.955e-03 / 3.487e-03 / 3.942e-03 | 4.231 | 3.592 |
| precise_QH | arc | 4 | nocap | 8 | 8 | 0 / 8 | 9.155e-04 / 9.919e-04 / 1.074e-03 | 1.203 | 1.113 |
| precise_QH | arc | 4 | turn90 | 8 | 8 | 0 / 8 | 9.306e-04 / 1.019e-03 / 1.080e-03 | 1.236 | 1.131 |
| precise_QH | arc | 4 | turn60 | 8 | 5 | 0 / 8 | 9.700e-04 / 1.021e-03 / 1.121e-03 | 1.239 | 1.179 |
| precise_QH | arc | 4 | turn30 | 8 | 8 | 0 / 8 | 1.214e-03 / 1.261e-03 / 1.432e-03 | 1.530 | 1.475 |
| precise_QH | arc | 5 | nocap | 8 | 8 | 0 / 8 | 8.384e-04 / 8.527e-04 / 9.064e-04 | 1.034 | 1.019 |
| precise_QH | arc | 5 | turn90 | 8 | 7 | 0 / 8 | 8.173e-04 / 8.569e-04 / 8.999e-04 | 1.040 | 0.994 |
| precise_QH | arc | 5 | turn60 | 8 | 8 | 0 / 8 | 8.570e-04 / 9.111e-04 / 9.411e-04 | 1.105 | 1.042 |
| precise_QH | arc | 5 | turn30 | 8 | 8 | 0 / 8 | 9.738e-04 / 1.031e-03 / 1.079e-03 | 1.250 | 1.184 |
| precise_QH | arc | 6 | nocap | 8 | 6 | 0 / 8 | 7.931e-04 / 8.271e-04 / 8.480e-04 | 1.003 | 0.964 |
| precise_QH | arc | 6 | turn90 | 8 | 7 | 0 / 8 | 7.939e-04 / 8.449e-04 / 8.743e-04 | 1.025 | 0.965 |
| precise_QH | arc | 6 | turn60 | 8 | 5 | 0 / 8 | 8.348e-04 / 8.450e-04 / 8.731e-04 | 1.025 | 1.015 |
| precise_QH | arc | 6 | turn30 | 8 | 6 | 0 / 8 | 8.985e-04 / 9.257e-04 / 1.028e-03 | 1.123 | 1.092 |
| precise_QH | arc | 7 | nocap | 8 | 5 | 0 / 8 | 7.628e-04 / 8.039e-04 / 8.545e-04 | 0.975 | 0.927 |
| precise_QH | arc | 7 | turn90 | 8 | 7 | 0 / 8 | 7.575e-04 / 8.094e-04 / 8.703e-04 | 0.982 | 0.921 |
| precise_QH | arc | 7 | turn60 | 8 | 6 | 0 / 8 | 7.937e-04 / 8.378e-04 / 8.758e-04 | 1.016 | 0.965 |
| precise_QH | arc | 7 | turn30 | 8 | 6 | 0 / 8 | 8.404e-04 / 8.702e-04 / 9.186e-04 | 1.056 | 1.022 |
| precise_QH | arc | 8 | nocap | 8 | 5 | 0 / 8 | 7.539e-04 / 7.922e-04 / 9.826e-04 | 0.961 | 0.917 |
| precise_QH | arc | 8 | turn90 | 8 | 5 | 0 / 8 | 7.531e-04 / 7.944e-04 / 9.277e-04 | 0.964 | 0.916 |
| precise_QH | arc | 8 | turn60 | 8 | 3 | 0 / 8 | 7.742e-04 / 8.034e-04 / 9.225e-04 | 0.975 | 0.941 |
| precise_QH | arc | 8 | turn30 | 8 | 6 | 0 / 8 | 8.326e-04 / 8.357e-04 / 8.733e-04 | 1.014 | 1.012 |
| precise_QH | modular | - | nocap | 8 | 8 | 0 / 8 | 8.226e-04 / 8.243e-04 / 9.002e-04 | 1.000 | 1.000 |

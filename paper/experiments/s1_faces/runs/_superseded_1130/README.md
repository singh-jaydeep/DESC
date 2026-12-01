# First QA batch, superseded 2026-12-01

The 47 QA runs of the stellar-AI cluster's first batch (2026-11-30, chains of gpu-short jobs) plus `arc4/nocap/s0_modal`
(the Modal smoke test, unrounded bounds). Settings: plasma-coil hard minimum (32 x 32), no link guard. Superseded by the
user's decision of 2026-12-01 (plasma-coil top-k rows with a 3 mm margin, and the link guard): `../../LOG.md`
2026-12-01 and `paper/experiments/EXPERIMENTS.md` 1.4. Kept as the record of the two failure modes: planar1 and
arc2/turn30 stalled at the hard minimum, arc3 s2 and arc4 s1, s2 linked. `arc4/turn60/s0` was cancelled mid-run.

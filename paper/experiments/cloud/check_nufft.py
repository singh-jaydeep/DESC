"""Check that jax-finufft runs on the GPU: one nufft2 on GPU and CPU, compared.

Exits 1 if there is no GPU device, the GPU call fails, or the results differ.
"""

import jax

jax.config.update("jax_enable_x64", True)  # as DESC runs it
import numpy as np  # noqa: E402
from jax_finufft import nufft2  # noqa: E402

rng = np.random.default_rng(0)
f = rng.standard_normal((64, 48)) + 1j * rng.standard_normal((64, 48))
x, y = rng.uniform(-np.pi, np.pi, (2, 5000))
gpu = jax.devices("gpu")[0]
cpu = jax.devices("cpu")[0]
out = {}
for name, dev in (("gpu", gpu), ("cpu", cpu)):
    a = [jax.device_put(v, dev) for v in (f, x, y)]
    out[name] = np.asarray(nufft2(*a, eps=1e-10))
err = np.max(np.abs(out["gpu"] - out["cpu"])) / np.max(np.abs(out["cpu"]))
print(f"device {gpu.device_kind}; nufft2 GPU vs CPU, max relative difference {err:.2e}")
raise SystemExit(0 if err < 1e-8 else 1)

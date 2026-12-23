#!/usr/bin/env python
"""Batched noise-weighted products against the per-pulsar loop, on real data.

    python bench/bench_batched_helpers.py CONFIG.yaml [--run NAME] [--rows 1024] [--repeat 20]

CONFIG is any atlas-run config; the run is built with sampled white noise
(``white_noise.vary: true``), which is when the products are rebuilt at every
step.  Prints and writes (bench_batched_helpers_<host>_<time>.json):

* agreement of TNT, TNr, rNr, log|D| and of the gradient of a test likelihood
  with respect to the white-noise parameters, at the noise dictionary and at
  three prior draws;
* time of the products and of that gradient for ``batched_helpers=True`` and
  ``False`` (first call includes compilation);
* the batched layout: padding, dense timing columns, window (DMX-like) columns.

With a prototype of this code, on NANOGrav 15-yr (67 pulsars, 674,683 TOAs, 28 red-noise columns, timing
marginalised) on an H200: products 26.1 -> 1.3 ms, gradient 61.9 -> 3.5 ms; with
the DMX columns removed from the timing model, 7.5 -> 0.75 ms and 20.4 -> 2.8 ms.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import socket
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_ENABLE_X64", "true")

import numpy as np
import jax
import jax.numpy as jnp


def block(x):
    return jax.tree_util.tree_map(lambda a: a.block_until_ready() if hasattr(a, "block_until_ready") else a, x)


def timeit(fn, *a, repeat=20, min_time=1.0):
    t = time.perf_counter()
    block(fn(*a))
    first = time.perf_counter() - t
    times, t0 = [], time.perf_counter()
    while len(times) < repeat or (time.perf_counter() - t0 < min_time and len(times) < 1000):
        t = time.perf_counter()
        block(fn(*a))
        times.append(time.perf_counter() - t)
    return first, float(np.median(times))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--run", default=None)
    ap.add_argument("--rows", type=int, default=1024)
    ap.add_argument("--repeat", type=int, default=20)
    opt = ap.parse_args()

    from ATLAS.nMatrix.batched import BatchedRedHelpers
    from ATLAS.runner.build import build_model
    from ATLAS.runner.config import expand_runs, load_config, validate_run

    runs = expand_runs(load_config(opt.config))
    run = copy.deepcopy(next(r for r in runs if r["run"]["name"] == opt.run) if opt.run else runs[0])
    run["white_noise"]["vary"] = True
    run["sampler"]["init_white_noise"] = None
    b = build_model(run, *validate_run(run))
    rn, N = b.rn, b.rn.data.Nmat
    T = jnp.asarray(rn.get_Fmat_concat)
    r = jnp.asarray(b.residuals)
    w0 = jnp.asarray(b.wn_vec)
    fh = BatchedRedHelpers(N, rows=opt.rows)
    out = dict(host=socket.gethostname(), device=str(jax.devices()[0]), run=run["run"]["name"],
               n_psr=int(N.npulsars), n_toa=int(N.total_ntoas), T_columns=int(T.shape[1]),
               n_wn=int(w0.size), marg=bool(N.marg), padding=fh.padding, dense_columns_max=fh.kd,
               window_columns=int(sum(fh.n_window_columns)), checks=[])
    print({k: v for k, v in out.items() if k != "checks"}, flush=True)

    m = T.shape[1]
    k = jnp.repeat(jnp.arange(1, m // 2 + 1), 2)[:m]
    phi = 1e-13 * k ** (-13.0 / 3.0)

    def lnl(h):  # a marginal likelihood with a red power law: something to differentiate
        TNT, TNr, rNr, logdet = h
        L = jnp.linalg.cholesky(TNT + jnp.diag(1.0 / phi)[None])
        y = jax.scipy.linalg.solve_triangular(L, TNr[..., None], lower=True)[..., 0]
        return -0.5 * (rNr - jnp.sum(y ** 2) + logdet + TNT.shape[0] * jnp.sum(jnp.log(phi))
                       + 2 * jnp.sum(jnp.log(jnp.diagonal(L, axis1=1, axis2=2))))

    fns = {}
    for tag, flag in (("batched", True), ("loop", False)):
        def h(w, flag=flag):
            N.batched_helpers = flag
            return N.get_red_helpers(T, r, w)
        fns[tag] = (jax.jit(h), jax.jit(jax.grad(lambda w, h=h: lnl(h(w)))))
        block(fns[tag][0](w0))          # trace now, while the flag is set
        block(fns[tag][1](w0))

    draws = [w0] + [jnp.asarray(N.prior_draw(uniform_efac=False)) for _ in range(3)]
    for i, w in enumerate(draws):
        a, c = fns["loop"][0](w), fns["batched"][0](w)
        ga, gc = fns["loop"][1](w), fns["batched"][1](w)
        rel = lambda x, y: float(jnp.max(jnp.abs(x - y)) / jnp.max(jnp.abs(x)))
        row = dict(draw="noise_dict" if i == 0 else f"prior_{i}", TNT_rel=rel(a[0], c[0]),
                   TNr_rel=rel(a[1], c[1]), rNr_abs=float(a[2] - c[2]), logdet_abs=float(a[3] - c[3]),
                   lnl_abs=float(lnl(a) - lnl(c)), grad_rel=rel(ga, gc))
        out["checks"].append(row)
        print(row, flush=True)

    for tag in ("loop", "batched"):
        for what, f in zip(("products", "gradient"), fns[tag]):
            first, med = timeit(f, w0, repeat=opt.repeat)
            out[f"{tag}_{what}_ms"] = 1e3 * med
            print(f"  {tag:8s} {what:9s} {1e3 * med:9.3f} ms   (first {first:.1f} s)", flush=True)
    print(f"speed-up: products {out['loop_products_ms'] / out['batched_products_ms']:.1f}x, "
          f"gradient {out['loop_gradient_ms'] / out['batched_gradient_ms']:.1f}x")
    f = f"bench_batched_helpers_{socket.gethostname().split('.')[0]}_{time.strftime('%Y%m%d-%H%M%S')}.json"
    with open(f, "w") as fh_:
        json.dump(out, fh_, indent=1)
    print("wrote", f)


if __name__ == "__main__":
    main()

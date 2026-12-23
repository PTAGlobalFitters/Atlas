#!/usr/bin/env python
"""Where the time goes when the chromatic-GP index is sampled.

    python bench/bench_chromatic.py CONFIG.yaml [--run NAME] [--nuts 50] [--repeat 20]

CONFIG is an atlas-run config whose run has ``model.signals.chrom.varied_index:
true`` (default: the first such run).  On the data of that run it times, value
and gradient:

  potential          the run's log density; and the same run with the index fixed
  basis              update_chrom_gp_basis (chrom rescale + cquad rebuild)
  cquad              ChromaticQuad.basis_from_index alone, and the former
                     [n_toa, K, 4] projection it replaces (for comparison)
  partial            get_helpers_partial: TNT / TNr after the chromatic columns
                     moved (what each step recomputes with fixed white noise)
  full               get_helpers: the full rebuild, for reference

the helper rows for the batched path and, if this ATLAS has it, for the former
per-pulsar loop (``batched_helpers=False``).  ``--nuts N`` adds a short NUTS run
(N warmup + N samples) to get the steps per sample.  Writes
bench_chromatic_<host>_<time>.json in the working directory.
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
import jax.flatten_util
import jax.random as jr


def block(x):
    return jax.tree_util.tree_map(lambda a: a.block_until_ready() if hasattr(a, "block_until_ready") else a, x)


def timeit(fn, *a, repeat=20, min_time=1.0):
    """(first call incl. compilation, median of later calls), seconds."""
    t = time.perf_counter()
    block(fn(*a))
    first = time.perf_counter() - t
    times, t0 = [], time.perf_counter()
    while len(times) < repeat or (time.perf_counter() - t0 < min_time and len(times) < 1000):
        t = time.perf_counter()
        block(fn(*a))
        times.append(time.perf_counter() - t)
    return first, float(np.median(times))


def peak_gb():
    try:
        return jax.devices()[0].memory_stats().get("peak_bytes_in_use", 0) / 1e9
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--run", default=None)
    ap.add_argument("--nuts", type=int, default=0)
    ap.add_argument("--repeat", type=int, default=20)
    opt = ap.parse_args()

    from numpyro.infer import MCMC, NUTS
    from numpyro.infer.util import initialize_model
    from ATLAS.runner.build import build_model
    from ATLAS.runner.config import expand_runs, load_config, validate_run
    from ATLAS.runner.execute import _model_and_args

    runs = expand_runs(load_config(opt.config))
    if opt.run:
        run = next(r for r in runs if r["run"]["name"] == opt.run)
    else:
        run = next((r for r in runs if r["model"]["signals"]["chrom"]["varied_index"]), runs[0])
    run = copy.deepcopy(run)
    run["sampler"].update(num_chains=1, progress_bar=False)
    out = dict(host=socket.gethostname(), device=str(jax.devices()[0]), jax=jax.__version__,
               config=opt.config, run=run["run"]["name"], rows=[])
    print(f"run {out['run']} on {out['device']}", flush=True)

    t = time.perf_counter()
    b = build_model(run, *validate_run(run))
    out["build_s"] = time.perf_counter() - t
    rn = b.rn
    N = rn.data.Nmat
    T0 = rn.get_Fmat_concat
    raw = jnp.asarray(b.residuals)
    out.update(n_psr=int(rn.data.npsrs), n_toa=int(T0.shape[0]), T_columns=int(T0.shape[1]),
               chrom_columns=int(len(rn.chrom_gp_cols)), chrom_blocks=list(rn.chrom_gp_names),
               timing_columns_max=int(max(np.asarray(U).shape[1] for U in rn.data.Mmat)),
               white_noise_varied=bool(run["white_noise"]["vary"]),
               batched=getattr(N, "batched_helpers_status", "n/a (this ATLAS has no batched helpers)"))
    print({k: v for k, v in out.items() if k != "rows"}, flush=True)

    def row(name, f, x):
        first, med = timeit(f, x, repeat=opt.repeat)
        out["rows"].append(dict(name=name, first_s=first, ms=1e3 * med))
        print(f"  {name:44s} {1e3 * med:10.3f} ms   (first {first:6.1f} s)", flush=True)

    # ---- the log density, index sampled and fixed ------------------------------
    for label, varied in (("potential grad, index sampled", True), ("potential grad, index fixed", False)):
        r = copy.deepcopy(run)
        r["model"]["signals"]["chrom"]["varied_index"] = varied
        bb = b if varied else build_model(r, *validate_run(r))
        model, args = _model_and_args(r, bb)
        info = initialize_model(jr.key(0), model, model_kwargs=args, dynamic_args=True)
        pot = info.potential_fn(**args)
        flat, unravel = jax.flatten_util.ravel_pytree(info.param_info.z)
        row(label, jax.jit(jax.grad(lambda v: pot(unravel(v)))), flat)
        if varied and opt.nuts:
            mcmc = MCMC(NUTS(model, **dict(r["sampler"]["nuts"])), num_warmup=opt.nuts,
                        num_samples=opt.nuts, num_chains=1, progress_bar=False, jit_model_args=True)
            t = time.perf_counter()
            mcmc.run(jr.key(1), extra_fields=("num_steps",), **args)
            block(mcmc.get_samples())
            out["nuts_s"] = time.perf_counter() - t
            out["nuts_steps_per_sample"] = float(np.mean(np.asarray(mcmc.get_extra_fields()["num_steps"])))
            print(f"  NUTS {opt.nuts}+{opt.nuts}: {out['nuts_s']:.1f} s, "
                  f"{out['nuts_steps_per_sample']:.0f} steps/sample (incl. compilation)", flush=True)

    # ---- pieces -------------------------------------------------------------------
    chi0 = jnp.asarray(rn.signal_map[rn.chrom_gp_names[0]].chrom_ref_index) + 0.1
    U = jnp.asarray(np.random.default_rng(0).normal(size=(rn.chrom_gp_cols.size,)))

    def basis(chi):
        return rn.update_chrom_gp_basis(chrom_gp_index=chi, red_noise_basis=T0)

    row("basis: update_chrom_gp_basis", jax.jit(basis), chi0)
    row("basis: grad", jax.jit(jax.grad(lambda c: jnp.sum(basis(c)[:, rn.chrom_gp_cols] @ U))), chi0)

    if "cquad" in rn.signal_map:
        cq = rn.signal_map["cquad"]
        row("cquad: basis_from_index", jax.jit(cq.basis_from_index), chi0)
        row("cquad: grad", jax.jit(jax.grad(lambda c: jnp.sum(cq.basis_from_index(c) ** 2))), chi0)
        if cq.project_timing:
            # the former implementation: an [n_toa, K, 4] product, segment-summed
            qs = [np.asarray(q, float) for q in rn.data.Mmat]
            kmax = max(q.shape[1] for q in qs)
            Q = jnp.asarray(np.concatenate([np.pad(q, ((0, 0), (0, kmax - q.shape[1]))) for q in qs]))
            rp = cq._row_psr
            seg = lambda x: jax.ops.segment_sum(x, rp, num_segments=cq.npsrs)

            def old(c):
                B = cq._T_raw * (cq._ratio ** c[rp])[:, None]
                QtB = seg(Q[:, :, None] * B[:, None, :])
                return B - jnp.einsum("nk,nkc->nc", Q, QtB[rp])
            row("cquad: former [n,K,4] projection", jax.jit(old), chi0)
            row("cquad: former projection, grad", jax.jit(jax.grad(lambda c: jnp.sum(old(c) ** 2))), chi0)
            del Q

    kw = {}
    if not rn.fixed_res:
        kw["reff"] = raw
    if not rn.fixed_wn:
        kw["white_noise_params"] = jnp.asarray(b.wn_vec)
    base = rn.get_helpers(red_noise_basis=T0, **kw)

    def scal(h):
        TNT, TNr = h[0], h[1]
        return jnp.sum(TNT[:, rn.chrom_gp_cols] ** 2) / jnp.max(jnp.abs(TNT)) ** 2 + jnp.sum(TNr ** 2)

    def helper_rows(tag):
        part = lambda c: rn.get_helpers_partial(red_noise_basis=basis(c), base_helpers=base, **kw)
        full = lambda c: rn.get_helpers(red_noise_basis=basis(c), **kw)
        row(f"partial [{tag}]", jax.jit(part), chi0)
        row(f"partial grad [{tag}]", jax.jit(jax.grad(lambda c: scal(part(c)))), chi0)
        row(f"full get_helpers [{tag}]", jax.jit(full), chi0)

    helper_rows("batched" if hasattr(N, "batched_helpers") else "this ATLAS")
    if hasattr(N, "batched_helpers"):
        N.batched_helpers = False                      # the former per-pulsar loop
        rn._partial_cores = {}
        rn.get_helpers = rn._get_helpers()
        helper_rows("per-pulsar loop")
    out["peak_memory_gb"] = peak_gb()

    f = f"bench_chromatic_{socket.gethostname().split('.')[0]}_{time.strftime('%Y%m%d-%H%M%S')}.json"
    with open(f, "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", f)


if __name__ == "__main__":
    main()

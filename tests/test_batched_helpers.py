"""Batched noise-weighted products (``ATLAS.nMatrix.batched``).

``WhiteCov.get_red_helpers`` with ``batched_helpers`` 'auto'/True forms
TNT, TNr, rNr and log|N| (log|D| when the timing model is marginalised) for
all pulsars at once, and marginalises DMX-like "window" timing columns by
segment sums.  Pinned here:

1. against a dense float64 reference (``harness.noise_blocks``, ATLAS's log|D|
   convention), with and without ECORR, marginalisation and DMX windows,
   including an ECORR epoch that straddles two windows;
2. against the per-pulsar loop (``batched_helpers=False``) at random white
   noise, values and gradients with respect to the white-noise parameters,
   under jit and vmap, and for every chunk size;
3. window detection on the design matrix, without labels;
4. fallbacks and options: fixed diagonal white noise, stabilize_TNT, bad
   values, the status string, and the runner's ``white_noise.batched_helpers``;
5. ``model_maker`` with sampled white noise: the same log density and gradient
   through either path.
"""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
import jax
import jax.numpy as jnp
from numpyro.infer.util import log_density

from . import harness as H
from .fixtures.synthetic import make_synth_pta
from ATLAS.data import PTA_Data
from ATLAS.model import model_maker
from ATLAS.nMatrix.base import WhiteCov
from ATLAS.nMatrix.batched import BatchedRedHelpers, NotBatchable, find_window_columns

TIGHT = 1e-10


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300)


# --------------------------------------------------------------------------- #
#  Fixtures: synthetic pulsars, optionally with DMX windows
# --------------------------------------------------------------------------- #

def sessions(toas, gap=3600.0):
    """Session index of each TOA (TOAs closer than `gap` seconds share one)."""
    order = np.argsort(toas)
    brk = np.concatenate([[0], np.cumsum(np.diff(toas[order]) > gap)])
    out = np.empty(toas.size, int)
    out[order] = brk
    return out


def with_dmx(psr, window_days=100.0, split=False):
    """Replace the dense DM column by DMX windows of `window_days`.

    Each window holds whole observing sessions (whole ECORR epochs); with
    `split`, one TOA of a multi-TOA session is moved to the previous window, so
    that session's epoch straddles two windows.
    """
    t = np.asarray(psr.toas)
    s = sessions(t)
    start = np.array([t[s == k].min() for k in range(s.max() + 1)])[s]
    w = np.unique(np.floor((start - start.min()) / (window_days * 86400.0)), return_inverse=True)[1]
    if split:
        k = next(k for k in range(s.max() + 1) if (s == k).sum() > 1 and w[s == k][0] > 0)
        i = np.flatnonzero(s == k)[0]
        w[i] -= 1
    V = np.zeros((t.size, w.max() + 1))
    V[np.arange(t.size), w] = (1400.0 / np.asarray(psr.freqs)) ** 2
    M = np.hstack([np.asarray(psr.Mmat)[:, :-1], V])   # the last synthetic column is the DM one
    return dataclasses.replace(psr, Mmat=M), np.arange(psr.Mmat.shape[1] - 1, M.shape[1])


# kind -> (marg, ecorr, dmx, split, toas_per_session, diag)
KINDS = {
    "ecorr":            (False, True,  False, False, 3, False),
    "no-ecorr":         (False, False, False, False, 3, False),
    "marg":             (True,  True,  False, False, 3, False),
    "marg-dmx":         (True,  True,  True,  False, 3, False),
    "marg-dmx-split":   (True,  True,  True,  True,  3, False),
    "marg-dmx-noecorr": (True,  False, True,  False, 3, False),
    "no-epochs":        (False, False, False, False, 1, False),
    "no-epochs-marg":   (True,  False, False, False, 1, False),
}


def setup(kind, npsr=3, batched="auto"):
    marg, ecorr, dmx, split, tps, diag = KINDS[kind] if kind in KINDS else (False, False, False, False, 3, True)
    psrs = make_synth_pta(npsr, toas_per_session=tps)
    if tps == 1 and marg:
        # one radio frequency per pulsar: the DM column equals the offset up to a factor,
        # so drop it (a rank-deficient design matrix is covered by its own test)
        psrs = [dataclasses.replace(p, Mmat=np.asarray(p.Mmat)[:, :-1]) for p in psrs]
    if dmx:
        psrs = [with_dmx(p, split=split)[0] for p in psrs]
    data = PTA_Data(psrs, num_gwb_bins=4, num_irn_bins=6, linear_timing=True,
                    marg_timing=marg, diag_white_cov=diag, dm_ref_freq=H.DM_REF_FREQ)
    wn = WhiteCov(data=data, stabilize_TNT=False, include_ecorr=ecorr, batched_helpers=batched)
    wn_vec = None if diag else H.white_noise_vector(psrs, ecorr)
    return psrs, wn, wn_vec, ecorr


def basis(psrs, ncol=9, seed=0):
    rng = np.random.default_rng(seed)
    f = np.arange(1, ncol // 2 + 1) / 3e8
    blocks = [np.hstack([H.ref.fourier_basis(p.toas, f),
                         rng.normal(size=(len(p.toas), ncol - 2 * f.size))]) for p in psrs]
    return jnp.asarray(np.vstack(blocks))


def residuals(psrs):
    return jnp.concat([jnp.asarray(p.residuals) for p in psrs])


def random_wn(wn, seed):
    """White noise away from the harness values: EFAC 0.5-2, log10 EQUAD/ECORR in [-8, -6]."""
    rng = np.random.default_rng(seed)
    out = []
    for cov in wn.cov_matrices:
        nb = cov.n_backends
        out += list(rng.uniform(0.5, 2.0, nb)) + list(rng.uniform(-8, -6, nb))
        if cov.include_ecorr:
            out += list(rng.uniform(-8, -6, nb))
    return jnp.asarray(out)


def dense_inv_and_logdet(cov, p, ecorr):
    """Dense C^{-1} and ATLAS's log|C| (log|N| + log|U^T N^-1 U| + Mprior when marginalised)."""
    N = H.noise_blocks(SimpleNamespace(psrs=[p], include_ecorr=ecorr))[0]
    Ni = np.linalg.inv(N)
    logdet = np.linalg.slogdet(N)[1]
    if cov.marg:
        M = np.asarray(cov.Mmat, float)
        K = M.T @ Ni @ M
        Ni = Ni - Ni @ M @ np.linalg.solve(K, M.T @ Ni)
        logdet = logdet + np.linalg.slogdet(K)[1] + float(cov.Mprior)
    return Ni, logdet


# --------------------------------------------------------------------------- #
#  1. Against the dense reference
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("kind", list(KINDS))
def test_matches_dense_reference(kind):
    psrs, wn, wn_vec, ecorr = setup(kind, batched=True)
    T, r = basis(psrs), residuals(psrs)
    TNT, TNr, rNr, logdet = wn.get_red_helpers(T, r, wn_vec)
    assert wn.batched_helpers_status == "batched"
    T, r = np.asarray(T), np.asarray(r)
    want_rNr = want_logdet = 0.0
    for i, (cov, s, e) in enumerate(zip(wn.cov_matrices, wn.toa_starts, wn.toa_ends)):
        Ci, ld = dense_inv_and_logdet(cov, psrs[i], ecorr)
        assert rel(TNT[i], T[s:e].T @ Ci @ T[s:e]) < TIGHT
        assert rel(TNr[i], T[s:e].T @ Ci @ r[s:e]) < TIGHT
        want_rNr += r[s:e] @ Ci @ r[s:e]
        want_logdet += ld
    assert rel(rNr, want_rNr) < TIGHT
    assert abs(float(logdet) - want_logdet) < 1e-9 * abs(want_logdet)
    assert np.array_equal(np.asarray(TNT), np.swapaxes(np.asarray(TNT), 1, 2))


def test_dmx_windows_are_used():
    """With DMX columns, those columns leave the dense block."""
    psrs, wn, wn_vec, _ = setup("marg-dmx", batched=True)
    b = BatchedRedHelpers(wn)
    for p, nw, nd in zip(psrs, b.n_window_columns, b.n_dense_columns):
        assert nw > 10 and nd == p.Mmat.shape[1] - nw
    assert b.kd == max(b.n_dense_columns)


# --------------------------------------------------------------------------- #
#  2. Against the loop: values, gradients, jit, vmap, chunk sizes
# --------------------------------------------------------------------------- #

def both_paths(wn, T, r, w):
    wn.batched_helpers = True
    a = wn.get_red_helpers(T, r, w)
    wn.batched_helpers = False
    b = wn.get_red_helpers(T, r, w)
    wn.batched_helpers = True
    return a, b


def scalar(h, seed=3):
    """A smooth scalar of all four outputs (stands in for a likelihood)."""
    TNT, TNr, rNr, logdet = h
    k = np.random.default_rng(seed)
    U = jnp.asarray(k.normal(size=TNT.shape))
    u = jnp.asarray(k.normal(size=TNr.shape))
    s = 1.0 / jnp.max(jnp.abs(TNT))
    return jnp.sum(U * TNT) * s + jnp.sum(u * TNr) * jnp.sqrt(s) + 1e-3 * rNr - 0.5 * logdet


@pytest.mark.parametrize("kind", list(KINDS))
@pytest.mark.parametrize("seed", [0, 1])
def test_matches_loop_at_random_white_noise(kind, seed):
    psrs, wn, _, _ = setup(kind)
    T, r = basis(psrs), residuals(psrs)
    w = random_wn(wn, seed)
    a, b = both_paths(wn, T, r, w)
    for x, y, what in zip(a, b, ("TNT", "TNr", "rNr", "logdet")):
        assert rel(x, y) < TIGHT, what


@pytest.mark.parametrize("kind", ["ecorr", "marg", "marg-dmx", "marg-dmx-split", "no-epochs-marg"])
def test_gradient_matches_loop(kind):
    psrs, wn, _, _ = setup(kind)
    T, r = basis(psrs), residuals(psrs)
    w = random_wn(wn, 5)
    grads = []
    for flag in (True, False):
        wn.batched_helpers = flag
        f = jax.jit(jax.grad(lambda v: scalar(wn.get_red_helpers(T, r, v))))
        grads.append(np.asarray(f(w)))
    assert np.isfinite(grads[0]).all()
    assert rel(grads[0], grads[1]) < 1e-8


@pytest.mark.parametrize("rows", [1, 7, 64, 100000])
def test_chunk_size_does_not_matter(rows):
    psrs, wn, _, _ = setup("marg-dmx")
    T, r = basis(psrs), residuals(psrs)
    w = random_wn(wn, 2)
    ref = BatchedRedHelpers(wn, rows=1024)(T, r, w)
    got = BatchedRedHelpers(wn, rows=rows)(T, r, w)
    for x, y in zip(got, ref):
        assert rel(x, y) < 1e-12


def test_windows_off_gives_the_same_products():
    psrs, wn, _, _ = setup("marg-dmx")
    T, r = basis(psrs), residuals(psrs)
    w = random_wn(wn, 4)
    a = BatchedRedHelpers(wn, windows=True)(T, r, w)
    b = BatchedRedHelpers(wn, windows=False)(T, r, w)
    for x, y in zip(a, b):
        assert rel(x, y) < TIGHT


def test_vmap_over_white_noise():
    psrs, wn, _, _ = setup("marg-dmx")
    T, r = basis(psrs), residuals(psrs)
    W = jnp.stack([random_wn(wn, s) for s in range(3)])
    f = jax.jit(jax.vmap(lambda v: scalar(wn.get_red_helpers(T, r, v))))
    got = np.asarray(f(W))
    want = np.array([float(scalar(wn.get_red_helpers(T, r, v))) for v in W])
    assert rel(got, want) < 1e-12


def test_padding_and_layout():
    psrs, wn, _, _ = setup("marg-dmx")
    b = BatchedRedHelpers(wn, rows=64)
    lens = [len(p.toas) for p in psrs]
    assert b.npad == sum(-(-n // 64) * 64 for n in lens)
    assert b.padding >= 1.0
    assert int(jnp.sum(b.pad_mask)) == sum(lens)


# --------------------------------------------------------------------------- #
#  3. Window detection
# --------------------------------------------------------------------------- #

def epochs_of(psr):
    s = sessions(np.asarray(psr.toas), gap=1.0)  # the ECORR threshold
    counts = np.bincount(s)
    keep = counts[s] > 1
    ids = np.unique(s[keep], return_inverse=True)[1]
    te = np.full(s.size, ids.max() + 1 if ids.size else 0)
    te[keep] = ids
    return te, (ids.max() + 1 if ids.size else 0)


def test_find_window_columns_finds_exactly_the_dmx_columns():
    psr = make_synth_pta(1)[0]
    p, dmx = with_dmx(psr)
    te, ne = epochs_of(p)
    got = find_window_columns(p.Mmat, te, ne)
    assert set(got) == set(dmx)


def test_find_window_columns_skips_windows_that_split_an_epoch():
    psr = make_synth_pta(1)[0]
    p, dmx = with_dmx(psr, split=True)
    te, ne = epochs_of(p)
    got = set(find_window_columns(p.Mmat, te, ne))
    assert got < set(dmx) and len(set(dmx) - got) == 2   # the two windows sharing the epoch


def test_find_window_columns_no_windows():
    """A design matrix of dense columns only: at most one column is taken (any single
    column is a valid one-window set), and never two overlapping ones."""
    psr = make_synth_pta(1)[0]
    te, ne = epochs_of(psr)
    got = find_window_columns(psr.Mmat, te, ne)
    assert len(got) <= 1


# --------------------------------------------------------------------------- #
#  4. Fallbacks and options
# --------------------------------------------------------------------------- #

def test_auto_falls_back_for_fixed_diagonal_white_noise():
    psrs, wn, _, _ = setup("diag")
    T, r = basis(psrs), residuals(psrs)
    a = wn.get_red_helpers(T, r, None)
    assert wn.batched_helpers_status.startswith("loop (fixed diagonal")
    wn.batched_helpers = False
    b = wn.get_red_helpers(T, r, None)
    for x, y in zip(a, b):
        assert np.array_equal(np.asarray(x), np.asarray(y))


def test_true_raises_where_batching_does_not_apply():
    psrs, wn, _, _ = setup("diag", batched=True)
    with pytest.raises(NotBatchable):
        wn.get_red_helpers(basis(psrs), residuals(psrs), None)


def test_bad_option():
    psrs = make_synth_pta(2)
    data = PTA_Data(psrs, num_gwb_bins=4, num_irn_bins=6, linear_timing=True,
                    marg_timing=False, dm_ref_freq=H.DM_REF_FREQ)
    with pytest.raises(ValueError, match="batched_helpers"):
        WhiteCov(data=data, batched_helpers="sometimes")


def test_status_strings():
    psrs, wn, wn_vec, _ = setup("ecorr")
    assert wn.batched_helpers_status == "not built yet"
    wn.get_red_helpers(basis(psrs), residuals(psrs), wn_vec)
    assert wn.batched_helpers_status == "batched"
    wn.batched_helpers = False
    assert wn.batched_helpers_status.startswith("loop (batched_helpers=False")


def test_single_frequency_fixture_is_rank_deficient_and_falls_back():
    """make_synth_pta(toas_per_session=1) has one radio frequency: DM column = offset x const."""
    psrs = make_synth_pta(2, toas_per_session=1)
    data = PTA_Data(psrs, num_gwb_bins=4, num_irn_bins=6, linear_timing=True,
                    marg_timing=True, dm_ref_freq=H.DM_REF_FREQ)
    wn = WhiteCov(data=data, include_ecorr=False)
    assert wn._batched_products() is None
    assert "rank deficient" in wn.batched_helpers_status


def test_rank_deficient_timing_model_falls_back():
    psr = make_synth_pta(1)[0]
    M = np.asarray(psr.Mmat)
    bad = dataclasses.replace(psr, Mmat=np.hstack([M, M[:, :1] * 2.0]))  # a repeated column
    data = PTA_Data([bad], num_gwb_bins=4, num_irn_bins=6, linear_timing=True,
                    marg_timing=True, dm_ref_freq=H.DM_REF_FREQ)
    wn = WhiteCov(data=data, include_ecorr=True)
    with pytest.raises(NotBatchable, match="rank deficient"):
        BatchedRedHelpers(wn)
    assert wn._batched_products() is None
    assert "rank deficient" in wn.batched_helpers_status


@pytest.mark.parametrize("kind", ["ecorr", "marg-dmx"])
def test_stabilize_matches_loop(kind):
    psrs, wn, _, _ = setup(kind)
    wn.stabilize = True
    T, r = basis(psrs), residuals(psrs)
    a, b = both_paths(wn, T, r, random_wn(wn, 6))
    for x, y in zip(a, b):
        assert rel(x, y) < TIGHT


def test_runner_config_key():
    from pathlib import Path
    import ATLAS.runner
    from ATLAS.runner.config import ConfigError, expand_runs, load_config, validate_run
    tmpl = Path(ATLAS.runner.__file__).parent / "templates" / "run_config.yaml"
    run = expand_runs(load_config(tmpl))[0]
    assert run["white_noise"]["batched_helpers"] == "auto"
    for ok in ("auto", True, False):
        run["white_noise"]["batched_helpers"] = ok
        validate_run(run, check_files=False)
    run["white_noise"]["batched_helpers"] = "yes"
    with pytest.raises(ConfigError, match="batched_helpers"):
        validate_run(run, check_files=False)


# --------------------------------------------------------------------------- #
#  5. model_maker with sampled white noise
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("case", ["curn-margtm", "ltm"])
def test_model_maker_vary_white_same_density(case):
    m = H.build.__wrapped__(npsr=3, **H.CORPUS[case])   # not the cached model: its WhiteCov is changed
    raw = jnp.concat(m.data.raw_residuals)
    lo, hi = (jnp.asarray(x) for x in m.wn.get_prior_bounds())
    marg = True
    kw = dict(raw_residuals=raw, super_sig=m.rn, marg_over_non_gwb=marg, vary_white=True,
              wn_lower_bound=lo, wn_upper_bound=hi, red_noise_basis=m.rn.get_Fmat_concat)
    nz = 2 * m.n_gwb
    p = dict(red_noise=m.red_params(),
             white_noise=jnp.clip(m.wn_vec + 0.05, lo + 1e-3, hi - 1e-3),
             z_a=jnp.asarray(np.random.default_rng(5).normal(size=(m.npsr, nz))))
    out = {}
    for flag in (False, True):
        m.wn.batched_helpers = flag
        m.rn.get_helpers = m.rn._get_helpers()      # its jitted core would keep the first trace
        f = lambda q: log_density(model_maker, (), kw, q)[0]
        out[flag] = (float(f(p)), jax.grad(f)(p))
    assert m.wn.batched_helpers_status == "batched"
    a, b = out[True][0], out[False][0]
    assert abs(a - b) <= 1e-10 * abs(b)
    for k in ("red_noise", "white_noise", "z_a"):
        ga, gb = np.asarray(out[True][1][k]), np.asarray(out[False][1][k])
        assert np.max(np.abs(ga - gb)) <= 1e-8 * max(1.0, np.max(np.abs(gb))), k


# --------------------------------------------------------------------------- #
#  6. Partial updates (a sampled chromatic index changes a few columns of T)
# --------------------------------------------------------------------------- #

def perturbed(T, cols, seed=0):
    T = np.array(T)
    rng = np.random.default_rng(seed)
    T[:, cols] = rng.normal(size=(T.shape[0], len(cols))) * np.std(T[:, cols])
    return jnp.asarray(T)


@pytest.mark.parametrize("kind", ["ecorr", "no-ecorr", "marg", "marg-dmx", "marg-dmx-split",
                                  "marg-dmx-noecorr", "no-epochs-marg"])
@pytest.mark.parametrize("cols", [[0], [2, 5, 8], [6, 7, 8]])
def test_partial_matches_full(kind, cols):
    psrs, wn, _, _ = setup(kind)
    T0, r = basis(psrs), residuals(psrs)
    w = random_wn(wn, 7)
    base = wn.get_red_helpers(T0, r, w)
    T1 = perturbed(T0, cols)
    got = wn.get_red_helpers_partial(T1, np.array(cols), base, r, w)
    assert wn.batched_helpers_status == "batched"
    want = wn.get_red_helpers(T1, r, w)
    wn.batched_helpers = False
    loop = wn.get_red_helpers_partial(T1, np.array(cols), wn.get_red_helpers(T0, r, w), r, w)
    for x, y, z, what in zip(got, want, loop, ("TNT", "TNr", "rNr", "logdet")):
        assert rel(x, y) < TIGHT, what
        assert rel(x, z) < TIGHT, what


def test_partial_gradient_matches_full():
    psrs, wn, _, _ = setup("marg-dmx")
    T0, r = basis(psrs), residuals(psrs)
    w = random_wn(wn, 8)
    cols = np.array([5, 6, 7])
    base = wn.get_red_helpers(T0, r, w)
    direction = perturbed(jnp.zeros_like(T0), cols, seed=3)

    def f(scale, partial):
        T = T0 + scale * direction
        h = (wn.get_red_helpers_partial(T, cols, base, r, w) if partial
             else wn.get_red_helpers(T, r, w))
        return scalar(h)

    gp = float(jax.jit(jax.grad(lambda s: f(s, True)))(0.3))
    gf = float(jax.jit(jax.grad(lambda s: f(s, False)))(0.3))
    assert abs(gp - gf) <= 1e-9 * abs(gf)


# --------------------------------------------------------------------------- #
#  7. Chromatic quadratic: timing projection by row chunks
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("chunk", [1, 7, 512])
def test_cquad_projection_matches_dense(chunk, monkeypatch):
    from ATLAS.signals.factorized.chromatic import ChromaticQuad
    monkeypatch.setattr(ChromaticQuad, "CHUNK_ROWS", chunk)
    psrs = make_synth_pta(3)
    data = PTA_Data(psrs, num_gwb_bins=4, num_irn_bins=6, linear_timing=True,
                    marg_timing=False, dm_ref_freq=H.DM_REF_FREQ)
    cq = ChromaticQuad(data, chrom_index=4.0, project_timing=True)
    chi = jnp.asarray([3.1, 4.4, 5.7])
    got = np.asarray(cq.basis_from_index(chi))
    start = 0
    for p, U, c in zip(psrs, data.Mmat, np.asarray(chi)):
        t = np.asarray(p.toas, float)
        tc = t - 0.5 * (t.max() + t.min())
        B = np.stack([np.ones_like(tc), tc, tc ** 2, np.zeros_like(tc)], 1)
        B = B * ((H.DM_REF_FREQ / np.asarray(p.freqs)) ** c)[:, None]
        U = np.asarray(U, float)
        B = B - U @ (U.T @ B)
        nrm = np.linalg.norm(B, axis=0)
        want = np.where(nrm > 0, B / np.where(nrm > 0, nrm, 1.0), 0.0)
        assert rel(got[start:start + len(t)], want) < 1e-10
        start += len(t)
    g = jax.grad(lambda x: jnp.sum(cq.basis_from_index(x) ** 3))(chi)
    assert np.isfinite(np.asarray(g)).all()

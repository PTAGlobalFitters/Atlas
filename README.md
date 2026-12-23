# Atlas

Bayesian inference for pulsar timing arrays in JAX, with gradient-based sampling
over the full parameter space.


This package is a cutting edge project for Bayesian PTA analysis and is a work-in-progress. Most functions are verified but their behaviors in combination may give unexpected results. Use with caution and expect major functional or design changes while it is still early.


Standard PTA analyses proceed in stages: fix the timing solution, fit the white
noise per pulsar, linearise the timing model and marginalise it analytically,
then sample the red-noise and gravitational-wave-background parameters. The
staging is a computational convenience, and it means timing and white-noise
uncertainties never propagate into the background posterior. Atlas samples
everything jointly — non-linear timing parameters, EFAC/EQUAD/ECORR, per-pulsar
intrinsic red noise, DM noise, deterministic sources and the correlated
background — in a single NumPyro model, using NUTS or HMC-within-Gibbs.

Most of the design follows from that requirement. The timing kernels are
differentiable, the Gaussian-process coefficients are sampled non-centred, the
mass matrix for the non-linear timing block is frozen from JUG's own covariance,
and the per-pulsar blocks are marginalised analytically wherever possible, all so
that a posterior of this dimension remains tractable.

## Installation

```
pip install -e .              # inference
pip install -e .[test]        # + pytest
pip install -e .[notebooks]   # + matplotlib, corner
```

Two dependencies are not on PyPI and are therefore not declared in
`pyproject.toml`:

- **JUG**, the timing back end, needed for the non-linear timing model and for
  generating Adaptus bases:
  `pip install git+https://github.com/MattTMiles/jug.git@dev`.
  PyPI also hosts an unrelated package called `jug`, so `import jug` succeeding
  proves nothing; check `import jug.delays.barycentric_jax`.
- **tempo2**, required by `libstempo`, which `enterprise` imports when it is
  available. `$TEMPO2` must point at a tempo2 runtime directory. Loading with
  `timing_package='tempo2'` handles TCB par files and tempo2's `BINARY T2`
  model, neither of which PINT reads.

Neither is needed to build a model or evaluate a likelihood. Only `ATLAS.pulsar`
and `ATLAS.signals.timing` import them, which is why the test suite runs on a
bare environment.

## Quick start

```python
import jax.numpy as jnp, jax.random as jrandom
from numpyro.infer import MCMC, NUTS

from ATLAS.data import PTA_Data
from ATLAS.model import model_maker
from ATLAS.model_builder import ModelBuilder
from ATLAS.psd_functions import hd_orf, powerlaw
from ATLAS.pulsar import load_pulsars

psrs = load_pulsars(parfiles, timfiles, timing_package="pint")

data = PTA_Data(psrs, num_gwb_bins=14, num_irn_bins=30,
                linear_timing=True, marg_timing=False)

m  = ModelBuilder(data=data)
wn = m.make_white_noise(stabilize_TNT=True)      # before make_red_noise
rn = m.make_red_noise("ltm|unc+cor->unc",
                      irn_psd_function=powerlaw,
                      gwb_psd_function=powerlaw,
                      orf_function=hd_orf,
                      irn_lower_bound_psd=jnp.array([-18., 0.]),
                      irn_upper_bound_psd=jnp.array([-11., 7.]),
                      gwb_lower_bound_psd=jnp.array([-18., 0.]),
                      gwb_upper_bound_psd=jnp.array([-11., 7.]))

raw = jnp.concat(data.raw_residuals)
lo, hi = wn.get_prior_bounds()

mcmc = MCMC(NUTS(model_maker, max_tree_depth=8), num_warmup=700, num_samples=700)
mcmc.run(jrandom.key(170817), raw_residuals=raw, super_sig=rn,
         vary_white=True, wn_lower_bound=lo, wn_upper_bound=hi,
         tm_model=None, helpers=None,
         marg_over_non_gwb=False, save_red_coeff=True)

coeff = mcmc.get_samples()["coeff"]      # [ndraw, npsr, ncol]
```

White noise must be constructed before red noise. `WhiteCov.__init__` registers
itself on the data object and `SuperSignal` reads it during construction; the
reverse order raises an `AttributeError` from inside a `functools.partial`.
Nothing enforces the ordering.

### Choosing what stays explicit

`marg_over_non_gwb` selects the likelihood, and with it the shape of the latent
vector `z_a` that NumPyro samples. The three configurations below differ only in
the arguments to `mcmc.run` and `PTA_Data`; everything above is shared.

**Every coefficient sampled non-centred** — the call above. `marg_over_non_gwb=False`
draws `z_a` of shape `[npsr, nmodes]`, one standard normal per basis column
including the timing block, and `lnposterior_reparam` maps it through the
standardising transform `c = ĉ + L⁻ᵀz`, where `L` is the Cholesky factor of the
posterior precision `Σ⁻¹ = TᵀN⁻¹T + diag(φ⁻¹)`. The sampler therefore explores
whitened coordinates while the recorded `coeff` are physical. With
`"ltm|unc+cor->unc"` and `num_irn_bins=30` above, that is the array-wide timing
width plus 60 red columns per pulsar.

With a `det` block the width is `nmodes - det_signal.num_coeff_det` instead:
deterministic columns carry no prior and are never reparameterised, since their
coefficients come from the deterministic parameters rather than from `z`.
`model_maker` computes this for you, and it is why `jnp.zeros((npsr, rn.nmodes))`
— which appears throughout the notebooks — is right only for a model without one.

`save_red_coeff=True` is what makes the coefficients retrievable — it registers
`numpyro.deterministic('coeff', coeff)`. Without it they are still sampled, and
still affect the posterior, but are discarded. The timing block of `coeff` is
what a back-transform through the design-matrix SVD turns into posteriors on
physical timing parameters.

**Only the background modes explicit** — the reduction that makes large arrays
tractable:

```python
mcmc.run(..., marg_over_non_gwb=True, save_red_coeff=True)
# z_a is now [npsr, 2 * num_gwb_bins]; coeff is [ndraw, npsr, 2*num_gwb_bins, 1]
```

`partial_marg_lnposterior` integrates the per-pulsar block analytically and keeps
only the `2 n_gwb` background coefficients. On 67 pulsars that is roughly 37,600
latent dimensions down to about 1,900. Note the trailing singleton axis on
`coeff`, which the non-marginalised path does not have.

**Timing model marginalised into `N`** — the staged-pipeline equivalent, for
comparison against conventional codes:

```python
data = PTA_Data(psrs, num_gwb_bins=14, num_irn_bins=30, marg_timing=True)
m    = ModelBuilder(data=data)                 # new data needs a new builder
wn   = m.make_white_noise(stabilize_TNT=True)  # and a fresh WhiteCov on it
rn   = m.make_red_noise("unc+cor->unc", ...)   # no `ltm|` prefix
mcmc.run(..., marg_over_non_gwb=False)         # z_a is [npsr, 2*num_irn_bins]
```

`marg_timing=True` sets `linear_timing_model_size = 0`, so `T` carries no timing
columns and the timing solution is projected out inside the noise matrix. Best
conditioned of the four treatments, and the only one with no timing coefficients
to recover.

Rebuilding the builder is not optional. `ModelBuilder` binds the dataset at
construction and `make_red_noise` reads `self.data`, so rebinding the name
`data` leaves an existing builder pointing at the previous `PTA_Data` — it would
build the *un*-marginalised model without complaint. The same applies to
`WhiteCov`, which registers itself on the data object it was given.

## Likelihood

For pulsar *a* the residuals are modelled as

```
    δt_a = M_a ε_a + T_a c_a + n_a ,        n_a ~ N(0, N_a) ,  c ~ N(0, φ)
```

where `M` is the timing design matrix, `T` collects the Fourier and low-rank
bases, and `N` carries EFAC, EQUAD and ECORR. Marginalising the Gaussian-process
coefficients gives the usual Woodbury form (van Haasteren & Levin 2013; van
Haasteren & Vallisneri 2014), with `C = N + TφTᵀ` and
`Σ = TᵀN⁻¹T + φ⁻¹`. For the background, `φ_ab(f) = Γ_ab P(f)` with `Γ` the
Hellings–Downs curve.

All of the data enters the likelihood through four arrays, computed once per
evaluation and referred to throughout the code as `helpers`:

```
    TNT        [npsr, ncol, ncol]     Tᵀ N⁻¹ T
    TNr        [npsr, ncol]           Tᵀ N⁻¹ δt
    rNr        scalar                 δtᵀ N⁻¹ δt,  summed over the array
    logdet_N   scalar                 ln det N,    summed over the array
```

Nothing downstream of `helpers` touches a TOA.

```
                        PTA_Data  (data.py)
                       /                   \
       WhiteCov (nMatrix/base.py)       SuperSignal (signals/factorized/base.py)
       N = EFAC²(σ² + EQUAD²) + ECORR   T = [ M | F_unc | F_dm | U_gtm ]
       Sherman–Morrison per epoch       column-slice map per signal
                       \                   /
                     helpers = (TNT, TNr, rNr, logdet_N)
                                  |
              lnposterior_reparam   /   partial_marg_lnposterior
                                  |
                          model_maker  (model.py)
                                  |
                  NUTS / MultiHMCGibbs  (samplers/canetoadracing.py)
```

With `vary_white=False` the helpers are built once outside the sampler and
passed in as a constant. With `vary_white=True` they are rebuilt at every
leapfrog step, over TOA-length arrays, and that rebuild dominates the cost of a
joint fit. `bench/bench_gradient.py` measures the ratio for a given
configuration.

By default (`WhiteCov(batched_helpers='auto')`, runner key
`white_noise.batched_helpers`) the helpers are formed for all pulsars at once
by `nMatrix/batched.py` instead of a Python loop over pulsars:

- each pulsar's TOAs are padded to whole chunks of rows (zero weight), so every
  per-pulsar Gram matrix comes from one batched matrix product and a segment sum;
- ECORR (Sherman–Morrison per epoch) is a segment sum over the epochs of all
  pulsars;
- with `marg_timing=True`, timing columns with disjoint supports that contain
  whole ECORR epochs (DMX windows: 7410 of the 8573 timing columns of NANOGrav
  15-yr) are marginalised as infinite-prior rank-one updates by segment sums,
  found from the design matrix rather than its labels, and the remaining dense
  columns (≤ 25 per pulsar there) by one batched Cholesky.

The products agree with the loop to rounding (`tests/test_batched_helpers.py`).
On NANOGrav 15-yr with sampled white noise (H200, measured with a prototype
of this code) a rebuild takes 1.3 ms
instead of 26 ms and its gradient 3.5 ms instead of 62 ms; without DMX, 0.75 ms
instead of 7.5 ms. The partial update used when only the chromatic-GP columns
move (`get_red_helpers_partial`) takes the same path. `'auto'` falls back to
the loop for fixed diagonal white noise or a rank-deficient design matrix
(`WhiteCov.batched_helpers_status` says which); `True` insists, `False`
always loops. `bench/bench_batched_helpers.py CONFIG` compares the two on a
run's data, `bench/bench_chromatic.py CONFIG` breaks down a run with a sampled
chromatic index.

Three entry points consume the helpers:

- `ln_likelihood_curn` marginalises all coefficients with a diagonal `φ`, i.e.
  the common-uncorrelated-red-noise model. Useful as an exact reference.
- `lnposterior_reparam` samples all coefficients non-centred, with the full
  ORF-correlated `φ`.
- `partial_marg_lnposterior` marginalises the per-pulsar block analytically
  (timing, intrinsic red noise, DM, Adaptus) and keeps only the background modes
  explicit. On a 67-pulsar configuration this reduces roughly 37,600 latent
  coefficients to about 1,900.

The standardising transform in the latter two is built from the diagonal of
`φ⁻¹`, so it whitens exactly only when the ORF vanishes; with a non-trivial ORF
it acts as a CURN preconditioner. The densities are correct either way.

## Signal specification

Signals are declared with a compact string passed to `make_red_noise`:

```
    "ltm|unc+cor->unc;gtm"
     └┬┘ └───┬───┘└┬┘ └┬┘
      │      │     │   └── separate blocks, each with its own columns
      │      │     └────── representative: whose basis the shared group uses
      │      └──────────── shared group: these signals share columns
      └─────────────────── prepend the linear timing design matrix M
```

Recognised names are `unc` (intrinsic red noise), `cor` (correlated background),
`astro` (correlated background with an astrophysical population prior; see
below), `dm` (dispersion measure), `gtm` (Adaptus timing basis) and `det`
(deterministic). `astro` takes the place of `cor`; the two cannot yet be
combined.

No name is mandatory, `cor` included. A single-pulsar noise run wants a model
with no correlated process at all — a common process cannot be separated from
intrinsic red noise in one pulsar, so including one costs two unconstrained
parameters and a flat ridge in the posterior:

```python
data = PTA_Data([psr], num_irn_bins=30, marg_timing=True)
m    = ModelBuilder(data=data)                 # see above: new data, new builder
wn   = m.make_white_noise(stabilize_TNT=True)
rn   = m.make_red_noise("unc", irn_psd_function=powerlaw,
                        irn_lower_bound_psd=jnp.array([-18., 0.]),
                        irn_upper_bound_psd=jnp.array([-11., 7.]))
mcmc.run(..., marg_over_non_gwb=False)
```

`SuperSignal` selects `PerPulsarRedNoise` instead of `CorrelatedPulsarRedNoise`
when there is no `cor` block, and no ORF is needed. `partial_marg_lnposterior`
is unavailable here by construction — it keeps the background block and
marginalises the rest, so with no background there is nothing to keep; it raises
a `ValueError` saying so. Use `marg_over_non_gwb=False`.

Signals in a shared group *overlap* rather than sit adjacent. The background is
modelled only in the lowest frequency bins, so `cor` occupies the first
`2 n_gwb` columns of the `unc` block: two independent processes on the same
basis columns, with distinct coefficient vectors. In `φ` the overlap is an
addition, and only the background bins acquire off-diagonal ORF terms — the
remainder are inverted by reciprocal rather than Cholesky.

For `"ltm|unc+cor->unc;dm,gtm"` with 4 background bins, 6 red-noise bins, 3 DM
bins, 8 Adaptus modes and a 6-column timing block:

```
    col   0 ..  5    timing    M, zero-padded to the array-wide maximum
    col   6 .. 17    unc       F_irn        (cor occupies 6..13, nested)
    col  18 .. 23    dm        F_dm
    col  24 .. 31    gtm       U_adaptus
```

Timing design matrices are zero-padded to a common width so the array is one
batched `[npsr, ntoa, ncol]` tensor. Padded columns carry unit prior precision
rather than the near-flat `1e-40` given to real timing columns, so that HMC sees
curvature instead of an unbounded flat direction.

This layout is hardcoded around the five signal names above. Adding a sixth
requires edits in both `parameterized.py` classes as well as
`signals/factorized/base.py`; replacing it with a component registry is planned.

### Astrophysical GWB prior

An `astro` block is a Hellings-Downs free-spectrum background whose amplitudes
carry a hierarchical prior from a trained normalizing flow p(log10 rho | theta)
(the Pandora approach). The astrophysical parameters theta are sampled with
everything else. It needs the `[astro]` extra and a `'rho|theta'` flow, e.g. one
trained with `ATLAS.astro.flows.train.train_astro_flow`:

```python
from ATLAS.astro.flows import load_astro_flow
from ATLAS.astro.priors import pspace_log_prior
from ATLAS.signals.correlated.astro_gwb import set_flow_tspan

flow = load_astro_flow("my_flow/")          # Atlas, ng20astromethods or Pandora flow
set_flow_tspan(data, flow)                  # the flow fixes the GWB frequencies
rn = ModelBuilder(data=data).make_red_noise(
    "ltm|unc+astro->unc", irn_psd_function=powerlaw,
    irn_lower_bound_psd=..., irn_upper_bound_psd=...,
    astro_flow=flow,
    astro_log_prior=pspace_log_prior(flow.metadata["param_space"],
                                     flow.metadata["param_names"]),
    fixed_astro={"mmb_zplaw_amp": 0.0})
mcmc.run(..., super_sig=rn, marg_over_non_gwb=True)
```

- `load_astro_flow` reads a directory saved by `FlaxAstroFlow.save` or
  `ZukoAstroFlow.save`, an ng20astromethods directory (`zuko_flow.pkl` +
  `transform_data.npz`, whose metadata it keeps), or a Pandora pickle and
  mapping (`pickle=..., mapping=...`). All but flax need torch; pickles run
  code when loaded, so only load trusted files.
- Flows trained with `zero_handling='offset'` (on y = log10(rho + c), ng20astromethods)
  are sampled in y, as `run_pandora` does: the box starts at the bottom of the zero slab
  (log10 c − `slab_dex`), a bin in the slab has rho = 0 (no GWB power), so the flow's slab
  mass is P(rho = 0 | theta), and the parameters are `astro_log10_rho_plus_c_i`. Only the
  upper `gwb_upper_bound_psd` (log10 rho, mapped to y) applies; `slab_dex` = 0 raises.
  `ATLAS.astro.utils.gwb_log10_rho` maps samples back to log10 rho (NaN where rho = 0).
- The number of background bins is the flow's. `set_flow_tspan` sets
  `data.pta_tspan` to the flow's training span, which every Fourier basis
  uses, so call it before building the model. It warns if the flow's span is
  shorter than the data's and raises if it is longer (`policy='strict'`
  raises on any mismatch beyond `rtol`). A frequency mismatch raises.
- By default, the uniform boxes on log10 rho (`gwb_lower/upper_bound_psd`) and
  on theta (`astro_lower/upper_bound`) are the flow's training ranges.
- `fixed_astro={index or name: value}` holds parameters fixed, and
  `astro_log_prior` adds a JAX-traceable prior, called with the full theta in
  the flow's context order. `pspace_log_prior` is the holodeck parameter-space
  prior (uniform, normal, multivariate normal and 2D hardening terms, as in
  run_pandora); a parameter space Atlas trained on is recorded in the flow's
  `param_space`.
- `model_maker` adds the site `astro_params` and the factor `astro_hyperprior`;
  with `MultiHMCGibbs`, put `astro_params` in one of the groups.
- The rho parameters are named `astro_halflog10_rho_i` (`astro_log10_rho_plus_c_i` for
  offset-mode flows).
- `atlas-run` configs take the same model through `model.signals.astro` (see
  `ATLAS/runner/templates/run_config.yaml`); `ATLAS/runner/examples/astro/` is the
  YAML form of a Pandora-style (`run_pandora`) analysis. Astro runs also write
  `gwb_log10_rho.npy` and the `p_rho_zero` / `gwb_log10_rho` blocks of `summary.json`, as
  `run_pandora` does.

## Timing model

Four treatments coexist, selected by different flags:

| treatment | selected by | notes |
|---|---|---|
| marginalised into `N` | `marg_timing=True` | projection inside the noise matrix; no timing columns in `T`; best conditioned, `cond(Σ) ~ 5×10⁵` |
| linear, sampled | `linear_timing=True` | `M` prepended to `T`, coefficients sampled under a near-flat prior; currently the production path; `cond(Σ)` reaches `10¹⁸` |
| non-linear | pass `tm_model` to `model_maker` | physical timing parameters through differentiable JUG kernels; needs a frozen dense mass matrix |
| Adaptus | `;gtm` in the model string | PCA of prior-predictive timing residuals used as a GP basis; combines with either linear option |

The first two are mutually exclusive and nothing currently enforces that.

## Normalisation

All three likelihoods drop the same additive constants, so they are mutually
consistent but are not normalised log-densities:

1. `−(N_toa/2) ln 2π` from the likelihood. Values are larger than normalised
   ones by that amount — of order `5.5×10⁵` at NANOGrav 15-year scale.
2. On the `linear_timing=True` path only, `−½ n_tm ln(10⁴⁰)` per pulsar over
   real (unpadded) timing columns. The flat timing prior enters `Σ` as
   `φ⁻¹ = 10⁻⁴⁰`, but its log-determinant is never added.

Both are parameter-independent, so posteriors, acceptance ratios and Bayes
factors at fixed `N_toa` are unaffected. Absolute evidences are not, nor are
comparisons across different `N_toa` (for instance including or excluding a
pulsar), nor comparisons against codes that normalise fully. The module
docstring of `tests/reference.py` states the conventions precisely, and the test
suite asserts the offset rather than assuming it.

## Tests

```
pip install -e .[test]
pytest                            # ~30 s, CPU, no data files required
pytest -m golden                  # + a 36-pulsar MDC1 fit (GPU, ~10 min)
python tools/measure_margins.py   # achieved margins -> tools/noise_floors.json
python tools/regress.py --null    # harness self-test; must be exactly 0.0
python tools/regress.py --ref-a HEAD~1 --ref-b HEAD
python bench/bench_gradient.py --case ltm-gtm --fixture ng15_3
```

The suite is anchored on `tests/reference.py`, a dense float64 NumPy evaluation
of `ln N(δt; 0, N + TφTᵀ)` that shares no code with the package. Agreement is
currently at the `10⁻¹⁶`–`10⁻¹⁵` level for the likelihoods and `3×10⁻⁸` for
gradients against central differences.

Fixtures are duck-typed rather than `enterprise` objects: `tests/fixtures/`
defines the eight attributes Atlas reads from a pulsar and stores real MDC1 and
NANOGrav data as small `.npz` files with provenance. Regenerating them
(`tools/make_fixtures.py`) requires PINT or tempo2; using them does not.

`tests/harness.py:CORPUS` is the reference list of working model strings, shared
with the regression harness:

| case | model string | columns |
|---|---|---|
| `curn` | `unc+cor->unc` | 12 |
| `curn-margtm` | `unc+cor->unc`, `marg_timing=True` | 12 |
| `ltm` | `ltm\|unc+cor->unc` | 18 |
| `ltm-dm` | `ltm\|unc+cor->unc;dm` | 24 |
| `ltm-gtm` | `ltm\|unc+cor->unc;gtm` | 26 |
| `ltm-dm-gtm` | `ltm\|unc+cor->unc;dm,gtm` | 32 |
| `curn-margtm-det` | `unc+cor->unc;det`, `marg_timing=True` | 24 |
| `ltm-det` | `ltm\|unc+cor->unc;det` | 30 |

The two `det` cases carry one continuous-wave source on 6 Fourier bins. Its 12
columns take no prior and are not whitened, so `z` is 12 columns narrower, and
every likelihood call passes `D_params`.

`tools/regress.py` compares two git revisions' log-densities and gradients
elementwise, and is intended as a gate before refactoring.

## Package layout

| path | lines | contents |
|---|---|---|
| `data.py` | 143 | `PTA_Data`: arrays plus run configuration |
| `model_builder.py` | 122 | `ModelBuilder`: the construction API |
| `model.py` | 123 | `model_maker`: the NumPyro model |
| `nMatrix/base.py` | 1470 | white-noise covariance and its solves |
| `nMatrix/batched.py` | 431 | the helpers for all pulsars at once (`batched_helpers`) |
| `signals/factorized/base.py` | 1518 | `Red`, `GaussianTiming`, `SuperSignal`, the likelihoods |
| `parameterized.py` | 1623 | `φ` assembly and inversion |
| `signals/signals_utils.py` | 565 | model-string parser, column bookkeeping, timing SVD |
| `signals/correlated/base.py` | 608 | `Correlated`: background signal and ORF |
| `signals/timing/` | 2266 | non-linear timing model (JUG) |
| `signals/deterministic/` | 402 | `Deterministic`: continuous waves and other deterministic signals |
| `samplers/canetoadracing.py` | 678 | vendored `MultiHMCGibbs` kernels |
| `psd_functions.py` | 501 | PSD and ORF library |
| `sim.py` | 357 | simulation |
| `experimental/` | 4832 | not reachable from any entry point; see its docstring |

The rows above account for 14,930 lines; the package is 16,561 across 34 modules.

## Known issues

- `ln_likelihood_curn` has no `has_det` guard. With a `det` block it either
  fails on shape or, given a matching-width `phiinv`, marginalises the
  deterministic columns under a red-noise prior and returns an answer.
- `SuperSignal.nfreqs` (`signals/factorized/base.py`) subtracts only the
  timing width, so deterministic columns are counted as red-noise bins.
- `cw_delay_evolve_float64` documents its return as `[ns]`
  (`signals/deterministic/det_signals.py:86`); the delays are in **seconds**.
- `ln_likelihood_curn` is unusable whenever `SuperSignal` selects
  `PerPulsarRedNoise` — that is, on any model with no `cor` block — because the
  two `parameterized` classes disagree over whether `get_phi_mat_CURN` returns
  an array or an `(array, psd_common)` tuple. The same mismatch blocks a
  directly supplied `gtm_psd`. The other two likelihoods are unaffected.
- `lnposterior_reparam` and `partial_marg_lnposterior` return `coeff` with
  different ranks — `[npsr, ncol]` and `[npsr, ncol, 1]` respectively.
- `linear_timing=True` combined with a model string lacking an `ltm|` prefix is
  an inconsistent configuration that fails as a raw broadcast error rather than
  a message.

## References

- Hellings & Downs 1983, ApJ 265, L39
- Lentati et al. 2013, PRD 87, 104021
- van Haasteren & Levin 2013, MNRAS 428, 1147
- van Haasteren & Vallisneri 2014, PRD 90, 104012
- Taylor 2021, *The Nanohertz Gravitational Wave Astronomer*, arXiv:2105.13270
- Agazie et al. 2023, ApJL 951, L8

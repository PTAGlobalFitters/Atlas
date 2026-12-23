# Batched noise products and faster chromatic-index updates

Branch `batched-white-helpers`, on top of `main` at b709755
(PTAGlobalFitters/Atlas). The changes are left uncommitted so that
`git diff` shows all of them; `batched_helpers.patch` (beside this folder in
the zip) is the same diff.

## What changed

| file | change |
|---|---|
| `ATLAS/nMatrix/batched.py` (new) | `BatchedRedHelpers`: TNT, TNr, rNr, log\|N\| (log\|D\| with the timing model marginalised) for all pulsars in a fixed number of array operations; `.partial()` for updates of a few columns; `find_window_columns`; `row_chunks` |
| `ATLAS/nMatrix/base.py` | `WhiteCov(batched_helpers='auto' \| True \| False)`; `get_red_helpers` and `get_red_helpers_partial` use the batched path where it applies; `batched_helpers_status` |
| `ATLAS/signals/factorized/chromatic.py` | `ChromaticQuad`: the timing projection uses batched matrix products over row chunks instead of an `[n_toa, K, 4]` array (K = the widest timing basis) |
| `ATLAS/model_builder.py` | `make_white_noise(..., batched_helpers='auto')` |
| `ATLAS/runner/config.py`, `build.py`, `templates/run_config.yaml` | the `white_noise.batched_helpers` key (auto \| true \| false); the build logs which path is used |
| `tests/test_batched_helpers.py` (new) | 76 tests |
| `bench/bench_batched_helpers.py`, `bench/bench_chromatic.py` (new) | GPU benchmarks on a run's own data |
| `README.md` | a paragraph under *Likelihood*, a row in *Package layout* |

### How the batched path works
1. White noise for every TOA comes from two gathers of the parameter vector.
2. Each pulsar's TOAs are padded to whole chunks of 1024 rows, with zero
   weight. NANOGrav 15-yr pads by 4.9%.
3. ECORR (Sherman–Morrison per epoch) is done by segment sums over all epochs.
4. Each pulsar's Gram matrix `[M_d | T | r]^T N^-1 [M_d | T | r]` comes from
   one batched matrix product over the chunks, then a segment sum per pulsar.
5. With `marg_timing`, "window" timing columns are marginalised exactly by
   segment sums. These are columns with disjoint supports, each containing
   whole ECORR epochs: DMX windows, found from the design matrix itself.
   The remaining dense columns are handled by one batched Cholesky.

The results are exact to rounding. The timing basis differs from ATLAS's
`svd(M)` only by the constant `log|M'^T M'|`, which is subtracted.

In `'auto'` mode the batched path falls back to the per-pulsar loop for fixed
diagonal white noise or a rank-deficient design matrix. `True` raises instead
of falling back; `False` always uses the loop.

## Why a varied chromatic index was slow
With the chromatic index sampled, every likelihood call rebuilds the chrom
and cquad columns of `T` and their rows of `T^T N^-1 T` (`get_helpers_partial`).
1. **Fixed.** The partial update was a per-pulsar Python loop. With
   `marg_timing` it recomputed `N^-1 M`, `M^T N^-1 M` and its Cholesky for
   every pulsar at every step. Those do not change when white noise is fixed.
   With DMX this is about the cost of a full rebuild (~63 GFLOP on NG15).
   It now uses the batched path: the window columns are handled by segment
   sums, and only the new columns go through the dense Schur step.
2. **Fixed.** `ChromaticQuad` projected out the timing model through an
   `[n_toa, K, 4]` array. K is the widest timing basis: 423 on NG15, so about
   9 GB per call, and again in the gradient. It now uses chunked matrix products.
3. **Not changed.** `update_chrom_gp_basis` writes each block into `T` with
   `.at[].set`, which copies the whole `T` per block. This is small next to 1–2.
4. **Not changed.** `dm.varied_index` (as opposed to `chrom.varied_index`)
   requires `white_noise.vary`, so it always takes the full rebuild and
   samples the white-noise parameters too.

## Tests (CPU, this machine)
- `tests/test_batched_helpers.py`: 76 passed.
- The partial-update and chromatic tests (`test_smart_chrom_basis_update.py`,
  `test_chromatic.py`) now go through the batched path, and pass.
- Whole suite without `test_astro_inference.py`: 349 passed, 10 skipped,
  1 xfailed, 1 failed. The failure, `test_astro_priors.py::test_jit_and_gradient`,
  also fails on unmodified `main`.
- `test_astro_inference.py -m "not slow"`: 23 passed, 2 skipped, the same as on
  unmodified `main`. `test_posterior_agrees_with_pandora` (`slow`: two
  40,000-step PTMCMC chains on CPU) was not run to the end. It computes the
  white-noise products once before sampling, so this change does not touch
  its run time.

Not tested here: the GPU speed of this integrated code. The ~20× numbers in
the README were measured with a prototype of the same algorithm.

## To use it
- **A separate environment:** `pip install -e .` in this folder.
- **Your existing installed ATLAS** (keeps your local pseudo-prior and
  t-process edits): from `site-packages`, run
  `git apply --include='ATLAS/*' batched_helpers.patch`. Back up `ATLAS/` first.
- **The NG20 checkout:** run
  `git apply --include='ATLAS/*' --exclude='ATLAS/runner/*' --ignore-whitespace batched_helpers.patch`.
  The runner files differ there; the batched path is on by default anyway.

`datasets/` (1.4 GB) and `.git` are not in the zip. Take them from a clone of
the repository if needed. `tests/fixtures/data` is included.

## To run on the GPU
```bash
python bench/bench_batched_helpers.py CONFIG.yaml   # batched vs loop on a run's data
python bench/bench_chromatic.py NG20_CONFIG.yaml --nuts 50
pytest tests/test_batched_helpers.py
```
`bench_chromatic.py` times the potential with the chromatic index sampled and
fixed, then each piece: the basis update, the cquad rebuild (new and the
former `[n,K,4]` form), the partial update, and the full rebuild, for both the
batched path and the former loop.

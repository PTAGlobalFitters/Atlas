"""Noise-weighted products for all pulsars at once.

``WhiteCov.get_red_helpers`` loops over pulsars in Python: for every pulsar it
applies N^{-1} (or the timing-marginalised D^{-1}) and forms one Gram matrix.
That is ~20 small device operations per pulsar, twice that for a gradient,
which leaves a GPU waiting on kernel launches.  When the white noise is
sampled, those products are rebuilt at every step.

:class:`BatchedRedHelpers` computes the same four outputs,

    TNT [npsr, m, m],  TNr [npsr, m],  rNr (scalar),  logdet (scalar),

with a fixed number of array operations, whatever the number of pulsars:

1. per-TOA white noise from the parameter vector by two gathers;
2. every pulsar's TOAs padded to a multiple of ``rows`` (zero weight, zero
   rows), so the TOA axis reshapes to ``[n_chunks, rows]`` with each chunk
   inside one pulsar;
3. ECORR (Sherman-Morrison per epoch) by segment sums over the epochs of all
   pulsars;
4. the Gram matrices ``[M_d | T | r]^T N^{-1} [M_d | T | r]`` as one batched
   matrix product over the chunks and one segment sum to the pulsars;
5. *window* timing columns (see below) removed by segment sums;
6. the remaining (dense) timing columns removed by one batched Cholesky
   Schur complement, columns padded to the widest pulsar.

Window columns.  A set of timing columns with pairwise disjoint supports, such
that every ECORR epoch lies inside one column's support or outside all of
them, makes N + (those columns with an infinite prior) block diagonal by
column: each is an infinite-prior rank-one update, removed with sums over its
support (cost ~ n_toa * columns instead of n_toa * columns^2).  DMX columns
are the usual case (7410 of the 8573 timing columns of NANOGrav 15-yr; every
TOA in one window, every epoch inside one window).  They are found from the
design matrix itself, not from labels.  Data without such columns (e.g. DM
modelled as a Gaussian process) simply has none: steps 1-4 and 6 still apply.

Exactness.  Same linear algebra in a different order.  The timing model is
marginalised in the basis ``M' = [svd(M_dense) | unit window columns]``
instead of ATLAS's ``svd(M)``; both span the same space, so
``log|M'^T N^{-1} M'| = log|U^T N^{-1} U| + log|M'^T M'|`` and the constant
``log|M'^T M'|`` is subtracted: ``logdet`` follows ATLAS's convention,
``Mprior`` included.

Used by ``WhiteCov`` (``batched_helpers='auto'`` or ``True``); construct it
directly only for testing.
"""

from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl

__all__ = ["BatchedRedHelpers", "NotBatchable", "find_window_columns", "row_chunks"]


def row_chunks(lengths, rows):
    """Padded row layout of concatenated per-pulsar arrays.

    Each pulsar's rows are padded to a multiple of ``rows``, so the padded axis
    reshapes to ``[n_chunks, rows]`` with every chunk inside one pulsar.

    Returns
    -------
    src : int array [n_pad]
        Original row of each padded row, ``sum(lengths)`` for padding (index an
        array with one zero row appended).
    pos : int array [sum(lengths)]
        Padded row of each original row (``x_pad[pos] == x``).
    chunk_psr : int array [n_chunks]
        Pulsar of each chunk.
    """
    lengths = np.asarray(lengths, dtype=np.int64)
    n = int(lengths.sum())
    plen = -(-lengths // rows) * rows
    src = np.full(int(plen.sum()), n, np.int64)
    pos = np.zeros(n, np.int64)
    chunk_psr = []
    q = a = 0
    for p, (L, P) in enumerate(zip(lengths, plen)):
        src[q:q + L] = np.arange(a, a + L)
        pos[a:a + L] = np.arange(q, q + L)
        chunk_psr.extend([p] * int(P // rows))
        q += int(P)
        a += int(L)
    return src, pos, np.asarray(chunk_psr, np.int32)


class NotBatchable(ValueError):
    """The batched path does not apply to this white-noise model."""


def find_window_columns(M, toa_epoch, nepochs):
    """Columns of ``M`` that can be marginalised as disjoint windows.

    Greedy over columns by increasing support: a column is taken when its
    support overlaps no column already taken, and contains every ECORR epoch
    it touches.  Any set chosen this way is valid; picking the small supports
    first takes all DMX windows and leaves overlapping columns (JUMP, FD,
    spin, astrometry) to the dense block.

    Parameters
    ----------
    M : array [n_toa, k]
    toa_epoch : int array [n_toa]
        ECORR epoch of each TOA, ``nepochs`` for TOAs in no epoch.
    nepochs : int

    Returns
    -------
    int array of column indices.
    """
    M = np.asarray(M)
    nz = M != 0
    size = nz.sum(0)
    toa_epoch = np.asarray(toa_epoch)
    in_epoch = toa_epoch < nepochs
    epoch_size = np.bincount(toa_epoch[in_epoch], minlength=nepochs)
    taken = np.zeros(M.shape[0], bool)
    out = []
    for c in np.argsort(size, kind="stable"):
        if size[c] == 0:
            continue
        s = nz[:, c]
        if (s & taken).any():
            continue
        e = toa_epoch[s & in_epoch]
        if e.size:
            touched = np.unique(e)
            if (np.bincount(e, minlength=nepochs)[touched] != epoch_size[touched]).any():
                continue
        taken |= s
        out.append(c)
    return np.sort(np.asarray(out, dtype=int))


def _orthonormal(M):
    """Orthonormal basis of the column space of M (columns scaled first: raw
    design-matrix columns differ by many orders of magnitude)."""
    if M.shape[1] == 0:
        return M
    norm = np.linalg.norm(M, axis=0)
    if (norm == 0).any():
        raise NotBatchable("a timing design-matrix column is identically zero")
    U, s, _ = np.linalg.svd(M / norm, full_matrices=False)
    if s[-1] <= s[0] * 1e-12:
        raise NotBatchable("the dense part of a timing design matrix is rank deficient")
    return U


class BatchedRedHelpers:
    """``WhiteCov.get_red_helpers`` for all pulsars at once.

    Parameters
    ----------
    wc : ATLAS.nMatrix.base.WhiteCov
        With ``SinglePulsarWhiteCov`` pulsars (``diag_white_cov=False``).
    rows : int
        TOA rows per chunk of the batched Gram product.  Larger chunks mean
        fewer, bigger matrix products and more padding; 1024 pads NANOGrav
        15-yr by 5%.
    windows : bool
        Marginalise window columns by segment sums (exact; see the module
        docstring).  False keeps every timing column in the dense block.

    Calling it as ``(red_noise_basis, residuals, white_noise_params)`` returns
    ``(TNT, TNr, rNr, logdet)``, unstabilised.  It is jit-, grad- and
    vmap-compatible.

    Raises
    ------
    NotBatchable
        Fixed diagonal white noise (``DiagSinglePulsarWhiteCov``), a
        rank-deficient timing model, or ATLAS's timing basis having a
        different number of columns than the design matrix.
    """

    def __init__(self, wc, rows=1024, windows=True):
        if getattr(wc, "diag_white_cov", False):
            raise NotBatchable("fixed diagonal white noise (its products are computed once)")
        covs = wc.cov_matrices
        psrs = wc.data.psrs
        self.npsr = len(covs)
        self.marg = bool(wc.marg)
        self.rows = int(rows)
        if self.rows < 1:
            raise ValueError("rows must be >= 1")
        n = int(wc.total_ntoas)
        self.n = n

        toaerr2 = np.zeros(n)
        ef_idx = np.zeros(n, np.int64)
        eq_idx = np.zeros(n, np.int64)
        epoch = np.zeros(n, np.int64)
        window = np.full(n, -1, np.int64)
        vval = np.zeros(n)
        ec_idx = []
        dense = []
        win_psr, win_slot = [], []
        logdet_const = 0.0
        p0 = e0 = w0 = 0
        self.n_window_columns = []
        self.n_dense_columns = []
        for p, (cov, psr, a, b) in enumerate(zip(covs, psrs, wc.toa_starts, wc.toa_ends)):
            nb = cov.n_backends
            B = np.asarray(cov.B)
            toaerr2[a:b] = np.asarray(cov.toaerrs, float) ** 2
            ef_idx[a:b] = p0 + B
            eq_idx[a:b] = p0 + nb + B
            te = np.asarray(cov.toa_epoch).astype(np.int64)
            ne = int(cov.nepochs)
            epoch[a:b] = np.where(te < ne, te + e0, -1)
            if cov.include_ecorr:
                ec_idx.extend(p0 + 2 * nb + np.asarray(cov.V).astype(np.int64))
            else:
                ec_idx.extend([-1] * ne)
            e0 += ne
            p0 += cov.n_params
            if not self.marg:
                continue

            M = np.asarray(psr.Mmat, float)
            k_atlas = np.asarray(cov.Mmat).shape[1]
            if k_atlas != M.shape[1]:
                raise NotBatchable(f"{psr.name}: {M.shape[1]} design-matrix columns, "
                                   f"{k_atlas} in ATLAS's timing basis")
            wcols = find_window_columns(M, te, ne) if windows else np.zeros(0, int)
            isw = np.zeros(M.shape[1], bool)
            isw[wcols] = True
            V = M[:, isw]
            Vn = V / np.linalg.norm(V, axis=0) if V.shape[1] else V
            if V.shape[1]:
                nzv = V != 0
                loc = np.where(nzv.any(1), np.argmax(nzv, 1), -1)
                window[a:b] = np.where(loc >= 0, loc + w0, -1)
                vval[a:b] = np.where(loc >= 0, Vn[np.arange(len(V)), np.maximum(loc, 0)], 0.0)
            win_psr.extend([p] * V.shape[1])
            win_slot.extend(range(V.shape[1]))
            w0 += V.shape[1]
            Ud = _orthonormal(M[:, ~isw])
            dense.append(Ud)
            self.n_window_columns.append(int(V.shape[1]))
            self.n_dense_columns.append(int(Ud.shape[1]))
            Mp = np.concatenate([Ud, Vn], axis=1)
            sign, ld = np.linalg.slogdet(Mp.T @ Mp)
            if sign <= 0:
                raise NotBatchable(f"{psr.name}: the timing design matrix is rank deficient")
            logdet_const += ld - float(cov.Mprior)

        self.n_wn = p0
        self.E, self.W = e0, w0
        epoch[epoch < 0] = e0
        window[window < 0] = w0

        # padded layout: each pulsar to a multiple of `rows`; padded row -> appended zero row n
        src, _pos, chunk_psr = row_chunks([b - a for a, b in zip(wc.toa_starts, wc.toa_ends)],
                                          self.rows)
        self.npad = int(src.size)
        pad = lambda x, fill: np.concatenate([x, [fill]])[src]

        self.src = jnp.asarray(src)
        self.chunk_psr = jnp.asarray(chunk_psr)
        self.pad_mask = jnp.asarray(src < n)
        self.toaerr2 = jnp.asarray(toaerr2)
        self.ef_idx = jnp.asarray(ef_idx)
        self.eq_idx = jnp.asarray(eq_idx)
        self.epoch = jnp.asarray(pad(epoch, e0).astype(np.int32))
        ec_idx = np.asarray(ec_idx, np.int64)
        self.ec_idx = jnp.asarray(np.maximum(ec_idx, 0))
        self.ec_on = jnp.asarray(ec_idx >= 0)

        self.kd = 0
        if self.marg:
            self.window = jnp.asarray(pad(window, w0).astype(np.int32))
            self.vval = jnp.asarray(pad(vval, 0.0))
            if w0:
                wmax = int(np.bincount(np.asarray(win_psr, int), minlength=self.npsr).max())
                gather = np.full((self.npsr, wmax), w0, np.int64)   # w0 -> a zero row
                gather[np.asarray(win_psr, int), np.asarray(win_slot, int)] = np.arange(w0)
                self.win_gather = jnp.asarray(gather)
            self.kd = max(u.shape[1] for u in dense) if dense else 0
            Md = np.zeros((n + 1, self.kd))
            mask = np.zeros((self.npsr, self.kd))
            for p, (u, a, b) in enumerate(zip(dense, wc.toa_starts, wc.toa_ends)):
                Md[a:b, :u.shape[1]] = u
                mask[p, :u.shape[1]] = 1.0
            self.Md = jnp.asarray(Md[src])
            self.dmask_fill = jnp.asarray(1.0 - mask)
            # log|D| = ... - sum_p log|M'^T M'| + sum_p Mprior
            self.const = -logdet_const

    # ------------------------------------------------------------------ #
    @property
    def padding(self):
        """Padded rows / TOAs."""
        return self.npad / self.n

    def nvec_jvec(self, wn):
        """Per-TOA diagonal variance and per-epoch ECORR variance."""
        nvec = wn[self.ef_idx] ** 2 * (self.toaerr2 + 10.0 ** (2.0 * wn[self.eq_idx]))
        if self.E:
            jvec = jnp.where(self.ec_on, 10.0 ** (2.0 * wn[self.ec_idx]), 0.0)
        else:
            jvec = jnp.zeros((0,), nvec.dtype)
        return nvec, jvec

    def _pad(self, x):
        """TOA axis -> padded axis (padded rows zero)."""
        return jnp.concatenate([x, jnp.zeros((1,) + x.shape[1:], x.dtype)])[self.src]

    def _weights(self, white_noise_params):
        """(A^{-1} on the padded rows, ECORR variances, log|N|)."""
        nvec, jvec = self.nvec_jvec(jnp.asarray(white_noise_params))
        a = jnp.where(self.pad_mask, self._pad(1.0 / nvec), 0.0)
        logdet = jnp.sum(jnp.log(nvec))
        if self.E:
            s = jax.ops.segment_sum(a, self.epoch, num_segments=self.E + 1)[:self.E]
            logdet = logdet + jnp.sum(jnp.log1p(jvec * s))
        else:
            s = None
        return a, jvec, s, logdet

    def _apply_Ninv(self, Z, a, jvec, s):
        """N^{-1} Z on the padded rows: diagonal, then Sherman-Morrison per ECORR epoch."""
        AZ = a[:, None] * Z
        if not self.E:
            return AZ
        UZ = jax.ops.segment_sum(AZ, self.epoch, num_segments=self.E + 1)[:self.E]
        w = UZ * (jvec / (1.0 + jvec * s))[:, None]
        w = jnp.concatenate([w, jnp.zeros((1, w.shape[1]), w.dtype)])
        return AZ - a[:, None] * w[self.epoch]

    def _gram(self, A, B):
        """Per-pulsar A_p^T B_p of padded-row arrays: one batched product over the
        row chunks, then a segment sum over the chunks of each pulsar."""
        R = self.rows
        Gc = jnp.einsum("cri,crj->cij", A.reshape(-1, R, A.shape[1]), B.reshape(-1, R, B.shape[1]))
        return jax.ops.segment_sum(Gc, self.chunk_psr, num_segments=self.npsr)

    def _dense_factor(self, Gdd):
        """Cholesky of the dense timing block, padded columns on a unit diagonal."""
        return jnp.linalg.cholesky(Gdd + jax.vmap(jnp.diag)(self.dmask_fill))

    def __call__(self, red_noise_basis, residuals, white_noise_params):
        T = jnp.asarray(red_noise_basis)
        r = jnp.reshape(jnp.asarray(residuals), (-1,))
        m = T.shape[1]
        a, jvec, s, logdet = self._weights(white_noise_params)
        X = jnp.concatenate(([self.Md] if self.kd else []) + [self._pad(T), self._pad(r[:, None])],
                            axis=1)                                         # [npad, C] = [Md | T | r]
        C = X.shape[1]
        has_w = self.marg and self.W > 0
        Z = jnp.concatenate([X, self.vval[:, None]], axis=1) if has_w else X
        NiZ = self._apply_Ninv(Z, a, jvec, s)
        G = self._gram(X, NiZ[:, :C])                                       # [npsr, C, C]

        if has_w:
            # window columns: an infinite-prior rank one per window
            q = jax.ops.segment_sum(self.vval[:, None] * NiZ, self.window,
                                    num_segments=self.W + 1)               # [W+1, C+1]
            d = q[:self.W, C]
            P = q[:self.W, :C] / jnp.sqrt(d)[:, None]
            P = jnp.concatenate([P, jnp.zeros((1, C), P.dtype)])[self.win_gather]  # [npsr, wmax, C]
            G = G - jnp.einsum("pwi,pwj->pij", P, P)
            logdet = logdet + jnp.sum(jnp.log(d))

        if self.marg and self.kd:
            kd = self.kd
            L = self._dense_factor(G[:, :kd, :kd])
            Zs = jsl.solve_triangular(L, G[:, :kd, kd:], lower=True)
            S = G[:, kd:, kd:] - jnp.einsum("pki,pkj->pij", Zs, Zs)
            logdet = logdet + 2.0 * jnp.sum(jnp.log(jnp.diagonal(L, axis1=1, axis2=2)))
        else:
            S = G
        if self.marg:
            logdet = logdet + self.const
        S = 0.5 * (S + jnp.swapaxes(S, 1, 2))
        return S[:, :m, :m], S[:, :m, m], jnp.sum(S[:, m, m]), logdet

    def partial(self, red_noise_basis, cols, base_helpers, residuals, white_noise_params):
        """``__call__`` output after only the columns ``cols`` of T changed.

        Recomputes ``C^T D^{-1} [T | r]`` for ``C = T[:, cols]`` and writes it
        into rows/columns ``cols`` of TNT and entries ``cols`` of TNr; rNr and
        log|D| are returned from ``base_helpers`` (they do not depend on T).
        Cost ~ n_toa * (k_dense + n_cols) * (k_dense + N_basis + 1) instead of
        n_toa * (k_dense + N_basis + 1)^2.  Same contract as
        ``WhiteCov.get_red_helpers_partial``: ``base_helpers`` must hold the same
        white noise and residuals, ``cols`` (static) must not repeat.

        With D^{-1} = N1^{-1} - N1^{-1} Md A^{-1} Md^T N1^{-1}, N1 the white noise
        with the window columns marginalised and A = Md^T N1^{-1} Md:

            C^T D^{-1} X = H_CX - (L^{-1} H_dC)^T (L^{-1} H_dX),   H = [Md|C]^T N1^{-1} X.
        """
        TNT, TNr, rNr, logdet = base_helpers
        T = jnp.asarray(red_noise_basis)
        r = jnp.reshape(jnp.asarray(residuals), (-1,))
        m = T.shape[1]
        cols = np.asarray(cols, dtype=int)
        kd = self.kd if self.marg else 0
        a, jvec, _s, _ld = self._weights(white_noise_params)
        Xd = [self.Md] if kd else []
        X = jnp.concatenate(Xd + [self._pad(T), self._pad(r[:, None])], axis=1)   # [npad, kd+m+1]
        Xc = jnp.concatenate(Xd + [self._pad(T[:, cols])], axis=1)                # [npad, kd+c]
        has_w = self.marg and self.W > 0
        Z = jnp.concatenate([Xc, self.vval[:, None]], axis=1) if has_w else Xc
        NiZ = self._apply_Ninv(Z, a, jvec, _s)
        Y = NiZ[:, :Xc.shape[1]]
        if has_w:
            # N1^{-1} Xc = N^{-1} Xc - (N^{-1} v) q_w / d_w on the rows of window w
            q = jax.ops.segment_sum(self.vval[:, None] * NiZ, self.window,
                                    num_segments=self.W + 1)
            d = q[:self.W, -1]
            coef = jnp.concatenate([q[:self.W, :-1] / d[:, None],
                                    jnp.zeros((1, Xc.shape[1]), q.dtype)])
            Y = Y - NiZ[:, -1:] * coef[self.window]
        H = self._gram(Y, X)                                                # [npsr, kd+c, kd+m+1]
        if kd:
            L = self._dense_factor(H[:, :kd, :kd])
            Zd = jsl.solve_triangular(L, H[:, :kd, kd:], lower=True)                 # [kd, m+1]
            Zc = jsl.solve_triangular(L, jnp.swapaxes(H[:, kd:, :kd], 1, 2), lower=True)  # [kd, c]
            Rm = H[:, kd:, kd:] - jnp.einsum("pki,pkj->pij", Zc, Zd)                  # [c, m+1]
        else:
            Rm = H
        CNT, CNr = Rm[:, :, :m], Rm[:, :, m]
        TNT = TNT.at[:, cols, :].set(CNT)
        TNT = TNT.at[:, :, cols].set(jnp.swapaxes(CNT, 1, 2))
        TNr = TNr.at[:, cols].set(CNr)
        return TNT, TNr, rNr, logdet

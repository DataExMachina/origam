"""Sparse normal-equations core (M5 W1/W2).

Replaces the dense QR + SVD stack of PIRLS with the m×m normal
equations. The weighted design product ``N = X'W²X`` is assembled with
C-speed sparse products (exploiting the B-spline basis sparsity), the
penalized matrix ``A = N + penalty`` is factored with a symmetric
eigendecomposition, and the solve applies the #25 singular-value mask
translated to the eigenvalue cutoff (``lambda <= lambda_max * EPS``,
equivalent to the legacy ``d <= d.max() * sqrt(EPS)`` rule). No n×m
dense array is ever materialized; only m×m work remains.

Statistics reproduce the legacy quantities through the identities the
stacked QR+SVD satisfies exactly:

- edof_per_coef = diag(A^(-1/2) N A^(-1/2))  ==  diag(V (U1'U1) V'),
  computed as a Gram square so the diagonal is non-negative.
- cov_base = A⁻¹_masked N A⁻¹_masked, also as a Gram square. The
  legacy path computes U1'U1 from orthonormal SVD rows (eps-flat);
  any eigenbasis-only route for that middle factor carries either
  ||N||-scaled product noise (a direct V'NV) or eigenvector-error
  amplification (I - (E V d⁻¹)'(E V d⁻¹) breaks under degenerate-
  cluster rotations). The Gram-square sandwich is the accurate m×m
  formulation; on condition-limited directions its entries differ
  from the legacy draw at the eps*cond level, which the tolerance
  policy documents.

The legacy dense QR+SVD path remains as the ladder's fallback rung
for non-finite inputs and carries the unconstrained-mask behavior in
the fully degenerate regime.
"""

import numpy as np
import scipy.sparse as sp

EPS = np.finfo(np.float64).eps


def _as_dense(A):
    if sp.issparse(A):
        return np.asarray(A.todense(), dtype=float)
    return np.asarray(A, dtype=float)


def _psd_root(N):
    """Factor ``N = L L'`` with L dense: Cholesky, or a symmetric PSD
    root when N is rank-deficient (the #25 regime).

    The eigen-route clips the spectrum at the computational noise floor
    (m * EPS * ||N||): positive eps-noise eigenvalues of a numerically
    singular N would otherwise produce sqrt-noise columns that the
    covariance Gram amplifies by A⁻¹ (observed as a ~20000x inflated
    standard error on the intercept of ill-conditioned GLM fits). True
    null directions contribute exactly zero columns, matching the
    legacy orthonormal-U route whose null-block entries carry no
    product noise.
    """
    try:
        return np.linalg.cholesky(N)
    except np.linalg.LinAlgError:
        lam_n, V_n = np.linalg.eigh(N)
        floor = N.shape[0] * EPS * np.linalg.norm(N)
        lam_n = np.where(lam_n > floor, lam_n, 0.0)
        return V_n * np.sqrt(lam_n)


def solve_normal_equations(A, rhs, N_sparse=None):
    """Solve the normal equations ``A β = rhs`` with the #25 mask.

    Parameters
    ----------
    A : array-like or sparse of shape (m, m)
        normal-equation matrix (X'W²X + penalty terms), symmetric PSD
    rhs : array of shape (m,)
    N_sparse : array-like or sparse of shape (m, m), optional
        the plain X'W²X product; when given, the returned extras carry
        ``edof_per_coef`` = diag(A^(-1/2) N A^(-1/2)) and
        ``cov_base`` = A⁻¹_masked N A⁻¹_masked, both as Gram squares

    Returns
    -------
    (coef, extras) or None
        ``None`` for non-finite inputs, a non-finite spectrum, a
        non-positive spectrum, or a genuinely indefinite matrix
        (min << -lambda_max*EPS) - the caller falls back to the legacy
        dense path, whose cholesky owns the l2-escalation semantics.
        Rank-deficient systems are solved with the masked
        pseudoinverse, matching the legacy #25 semantics.
    """
    A_dense = _as_dense(A)
    rhs = np.asarray(rhs, dtype=float)
    if not (np.isfinite(A_dense).all() and np.isfinite(rhs).all()):
        return None

    try:
        lam, V = np.linalg.eigh(A_dense)
    except np.linalg.LinAlgError:
        return None
    if not np.isfinite(lam).all() or lam.max() <= 0:
        return None
    if lam.min() < -lam.max() * EPS:
        # genuinely indefinite: eps-noise negatives are handled by the
        # mask below, worse is not this module's contract
        return None

    # #25 mask: legacy zeroes d <= d.max()*sqrt(EPS) of the stacked
    # SVD; since A = V d² V', the same cutoff is lambda <= lambda_max*EPS
    cutoff = lam.max() * EPS
    # where=/out= idiom: the masked inverse must not evaluate on the
    # discarded entries (warnings under np.seterr(all='raise'), and the
    # legacy helper _mask_small_singular_values sets the same precedent)
    lam_inv = np.zeros_like(lam)
    np.divide(1.0, lam, out=lam_inv, where=lam > cutoff)

    coef = V @ (lam_inv * (V.T @ rhs))
    if not np.isfinite(coef).all():
        return None

    extras = None
    if N_sparse is not None:
        N_dense = _as_dense(N_sparse)
        if not np.isfinite(N_dense).all():
            return None
        try:
            L = _psd_root(N_dense)
        except np.linalg.LinAlgError:
            return None
        # edof: diag(A^(-1/2) N A^(-1/2)) as the Gram square (K K')'.
        # A direction's edof contribution is (V'NV)aa / lambda_a. For
        # directions whose N-projection sits at the computational noise
        # floor (null space of a saturated fit), that contribution is
        # pure eigh-cluster noise, and Gram squares bias it positive -
        # enough to push the edof sum above the data rank (negative phi
        # -> NaN scale). The legacy stacked SVD suppressed these
        # structurally through the min(n, m) crop of U1; here the
        # per-direction N-projection is tested against the noise floor
        # of the V'NV diagonal itself. Real but small contributions
        # (e.g. a ridge-floor direction carrying genuine data signal)
        # sit orders of magnitude above the floor and are kept.
        NV = N_dense @ V
        proj = (V * NV).sum(axis=0)
        noise_floor = V.shape[0] * EPS * np.linalg.norm(N_dense)
        signal = (proj > noise_floor) & (lam > cutoff)
        # where=/out= idiom (see lam_inv above): sqrt and divide must
        # not evaluate on the masked entries
        sqrt_lam = np.zeros_like(lam)
        np.sqrt(lam, out=sqrt_lam, where=signal)
        d_inv = np.zeros_like(lam)
        np.divide(1.0, sqrt_lam, out=d_inv, where=signal)
        K = (V * d_inv) @ V.T @ L
        edof_per_coef = (K**2).sum(axis=1)
        # cov: A⁻¹_masked N A⁻¹_masked as the Gram square (G G')'
        G = (V * lam_inv) @ V.T @ L
        cov_base = G @ G.T
        if not (
            np.isfinite(edof_per_coef).all() and np.isfinite(cov_base).all()
        ):
            return None
        extras = {"edof_per_coef": edof_per_coef, "cov_base": cov_base}

    return coef, extras

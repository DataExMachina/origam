"""Sparse normal-equations solve for PIRLS (M5).

Replaces the per-iteration dense QR + SVD stack with the m×m normal
equations: the weighted design product ``N = X'W²X`` is assembled with
C-speed sparse products (exploiting the B-spline basis sparsity), the
penalized matrix ``A = N + penalty`` is factored with a symmetric
eigendecomposition, and the solve applies the #25 singular-value mask
translated to the eigenvalue cutoff (``lambda <= lambda_max * EPS``,
equivalent to the legacy ``d <= d.max() * sqrt(EPS)`` rule), once ``A``
is scaled to a unit diagonal: the units of the features play no part. No n×m
dense array is materialized in the iteration loop; only m×m work
remains.

Scope note: "sparse" names the assembly and the absence of n×m dense
arrays in the loop - the m×m factorization itself is a dense ``eigh``.

The covariance / effective-dof statistics deliberately do NOT live
here. Forming ``N`` explicitly carries ``eps * ||N||`` noise on its
small eigenvalues (the spectrum even dips negative on wide-weight-
range GLM fits - the classic squared-condition-number cost of normal
equations), and no post-hoc filtering of ``N`` recovers it: the
covariance amplifies the surviving mid-band corruption (measured 236%
intercept-se drift on ``normal_log_link`` at cond(A) ~ 5.5e10; three
filtering designs were tried and measured before this conclusion).
The statistics therefore never read their spectrum off ``N``: they use
a triangular factor R of the weighted design, computed once per fit
after the PIRLS loop (``Design.r_factor``). ``N`` only serves as a
preconditioner; a second pass over the rows re-forms the Gram matrix
of the preconditioned design, whose condition number is ~1 (CholeskyQR2),
and retains the covariance the normal equations lose. A QR of the
design remains the fallback.

The legacy dense QR+SVD path remains as the ladder's fallback rung
for non-finite inputs, a non-finite spectrum, a non-positive spectrum,
or a genuinely indefinite matrix.
"""

import numpy as np
import scipy.sparse as sp

EPS = np.finfo(np.float64).eps


def _as_dense(A):
    if sp.issparse(A):
        return np.asarray(A.todense(), dtype=float)
    return np.asarray(A, dtype=float)


def solve_normal_equations(A, rhs):
    """Solve the normal equations ``A β = rhs`` with the #25 mask.

    Parameters
    ----------
    A : array-like or sparse of shape (m, m)
        normal-equation matrix (X'W²X + penalty terms), symmetric PSD
    rhs : array of shape (m,)

    Returns
    -------
    coef or None
        ``None`` for non-finite inputs, a non-finite spectrum, a
        non-positive spectrum, or a genuinely indefinite matrix
        (min < -m*lambda_max*EPS) - the caller falls back to the legacy
        dense path, whose cholesky owns the l2-escalation semantics.
        Rank-deficient systems are solved with the masked
        pseudoinverse, matching the legacy #25 semantics.
    """
    A_dense = _as_dense(A)
    rhs = np.asarray(rhs, dtype=float)
    if not (np.isfinite(A_dense).all() and np.isfinite(rhs).all()):
        return None

    # unit diagonal: whether a direction is singular must not depend on the
    # units of the features (a linear term in bytes would hide the intercept)
    d = np.sqrt(np.clip(np.diag(A_dense), 0.0, None))
    d[d == 0.0] = 1.0
    try:
        lam, V = np.linalg.eigh(A_dense / d / d[:, None])
    except np.linalg.LinAlgError:
        return None
    if not np.isfinite(lam).all() or lam.max() <= 0:
        return None
    if lam.min() < -lam.max() * EPS * len(lam):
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

    coef = V @ (lam_inv * (V.T @ (rhs / d))) / d
    if not np.isfinite(coef).all():
        return None
    return coef

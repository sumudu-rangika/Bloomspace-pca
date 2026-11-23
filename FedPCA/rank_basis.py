"""Rank-aware basis construction; no local sample data are used here."""
import numpy as np
import scipy.linalg as la


def rank_aware_projection(stack, k, *, retain_all=False):
    """Return P with orthonormal rows, the full thin spectrum, and cutoff.

    Uses tau = eps * max(m, width) * sigma_max. This is a numerical-rank
    criterion, not a statistical choice of the number of output PCs.
    Does not modify stack. Exact inter-client agreement must still be checked.
    """
    stack = np.asarray(stack, dtype=np.float64)
    if stack.ndim != 2 or min(stack.shape) == 0:
        raise ValueError('H_stack must be a nonempty matrix')
    if not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError('k must be a positive integer')
    if not np.isfinite(stack).all():
        raise ValueError('H_stack contains nonfinite entries')
    q, r = la.qr(stack, mode='economic', check_finite=False)
    u, singular_values, _ = la.svd(r, full_matrices=False, check_finite=False)
    cutoff = np.finfo(np.float64).eps * max(stack.shape) * singular_values[0]
    rank = int(np.count_nonzero(singular_values > cutoff))
    if rank < k:
        raise ValueError(f'Projection numerical rank {rank} is below requested k={k}; '
                         'do not pad the basis with unresolved directions')
    if retain_all:
        numerical_rank = rank
        rank = len(singular_values)
        print(
            f"DIAGNOSTIC KEEP ALL: numerical_rank={numerical_rank}, "
            f"retained={rank}, requested_k={k}"
        )
    basis = q @ u[:, :rank]
    # Fix the sign by the largest absolute feature loading in each column.
    # This does not resolve rotations inside exactly degenerate subspaces.
    pivots = np.argmax(np.abs(basis), axis=0)
    signs = np.where(basis[pivots, np.arange(rank)] < 0, -1.0, 1.0)
    basis *= signs
    projection = np.ascontiguousarray(basis.T)
    error = np.linalg.norm(projection @ projection.T - np.eye(rank))
    if not np.isfinite(error) or error > 1e-10:
        raise RuntimeError(f'Projection basis orthonormality error: {error:.6e}')
    return projection, singular_values, float(cutoff)


def leading_covariance_vectors(covariance, k):
    """Handle rank == k without silently reducing the requested PC count."""
    covariance = np.asarray(covariance, dtype=np.float64)
    if covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]:
        raise ValueError('Reduced covariance must be square')
    if not np.isfinite(covariance).all() or not 1 <= k <= len(covariance):
        raise ValueError('Invalid reduced covariance or component count')
    values, vectors = la.eigh((covariance + covariance.T) * 0.5,
                              check_finite=False)
    if values[-k] <= 0:
        raise ValueError('Reduced covariance has insufficient positive eigenvalues')
    result = vectors[:, -k:][:, ::-1].copy()
    pivots = np.argmax(np.abs(result), axis=0)
    result *= np.where(result[pivots, np.arange(k)] < 0, -1.0, 1.0)
    return result

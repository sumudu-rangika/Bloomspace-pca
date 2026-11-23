"""Experimental server-side reorthogonalization of aggregated iteration blocks.

Only global aggregates are used. No convergence claim is made from numerical
rank alone. Breakdown fails closed; it is not treated as successful convergence.
"""
import numpy as np
import scipy.linalg as la


class ReorthogonalizedHistory:
    def __init__(self, k):
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
            raise ValueError("k must be a positive integer")
        self.k = int(k)
        self.blocks = []

    def append_product(self, product):
        product = np.asarray(product, dtype=np.float64)
        if product.ndim != 2 or min(product.shape) == 0:
            raise ValueError("Iteration product must be a nonempty matrix")
        if not np.isfinite(product).all():
            raise ValueError("Iteration product contains nonfinite values")
        if self.blocks and product.shape[0] != self.blocks[0].shape[0]:
            raise ValueError("Feature dimension changed during iteration")
        if self.blocks and product.shape[1] != self.blocks[-1].shape[1]:
            raise ValueError("Iteration block width differs from the previous block")
        if not self.blocks and product.shape[1] != self.k:
            raise ValueError("Initial iteration product must have k columns")

        previous = np.concatenate(self.blocks, axis=1) if self.blocks else None
        residual = product.copy()
        # Two projection passes reduce loss of orthogonality through cancellation.
        if previous is not None:
            for _ in range(2):
                residual -= previous @ (previous.T @ residual)

        # Scale the cutoff by the ORIGINAL product, not the tiny residual.
        cutoff = np.finfo(np.float64).eps * max(product.shape) * la.norm(product)
        q, r = la.qr(residual, mode="economic", check_finite=False)
        u, values, _ = la.svd(r, full_matrices=False, check_finite=False)
        rank = int(np.count_nonzero(values > cutoff))
        if rank == 0 or (not self.blocks and rank < self.k):
            raise RuntimeError(
                f"Krylov breakdown: resolved block rank={rank}, requested k={self.k}; "
                "no arbitrary padding or convergence assumption is allowed"
            )
        if previous is not None and previous.shape[1] + rank > product.shape[0]:
            raise RuntimeError("Krylov basis would exceed feature dimension")

        if previous is None:
            # Match the existing canonical QR for the first, full-rank block.
            block = q * np.where(np.diag(r) < 0, -1.0, 1.0)
        else:
            block = q @ u[:, :rank]
            for _ in range(2):
                block -= previous @ (previous.T @ block)
            block, r = la.qr(block, mode="economic", check_finite=False)
            block *= np.where(np.diag(r) < 0, -1.0, 1.0)

        own_error = la.norm(block.T @ block - np.eye(block.shape[1]))
        cross_error = 0.0 if previous is None else la.norm(previous.T @ block)
        if not np.isfinite(own_error + cross_error) or max(own_error, cross_error) > 1e-10:
            raise RuntimeError("Reorthogonalized block failed orthogonality checks")
        # Own the history independently of any caller's later mutations.
        self.blocks.append(block.copy())
        print(
            f"BLOCK KRYLOV: blocks={len(self.blocks)}, new_rank={rank}, "
            f"basis_width={sum(b.shape[1] for b in self.blocks)}, "
            f"cutoff={cutoff:.6e}, cross_error={cross_error:.6e}",
            flush=True,
        )
        return block

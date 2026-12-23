"""Best possible rank of a document under inner-product search, over ALL queries.

If document d is a weighted average of other documents, then for every query q the score
q.d is the same average of their scores, so at least one of them scores as high as d.
That set is a certificate that d can never be strictly first. Each further certificate that
shares no documents with the earlier ones pushes d's best possible rank down by one more.

If d is not such an average, d minus its projection onto the hull of the other documents
is a query that ranks d first: a witness anyone can replay.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import nnls


@dataclass
class Finding:
    index: int
    rank_at_least: int  # proven: no query ranks the document better than this
    rank_at_most: int | None  # achieved by `query`; None if the search stopped at max_rank
    query: np.ndarray | None  # the witness
    certificates: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)  # (documents, weights)

    @property
    def dark(self) -> bool:
        return self.rank_at_least > 1

    @property
    def duplicate(self) -> bool:
        """Dark only because another document has the same vector, so the two always tie."""
        return any(len(ids) == 1 for ids, _ in self.certificates)


def _hull_step(X, d, alive, tol, batch=32):
    """Return ("inside", ids, weights) or ("outside", query, None) for d against X[alive]."""
    ids = np.flatnonzero(alive)
    if not len(ids):
        return "outside", d.copy(), None
    A = X[ids] - d
    norms = np.einsum("ij,ij->i", A, A)
    n0 = min(batch, len(ids))
    active = list(dict.fromkeys([*np.argpartition(norms, n0 - 1)[:n0],
                                 *np.argpartition(-(A @ d), n0 - 1)[:n0]]))
    chosen = set(active)
    scale = np.sqrt(norms.max()) or 1.0
    B = A / scale
    while True:
        # Nearest point to the origin in the hull of the active rows, as a non-negative least squares.
        M = np.vstack([B[active].T, np.ones(len(active))])
        w, _ = nnls(M, np.r_[np.zeros(X.shape[1]), 1.0], maxiter=30 * M.shape[1])
        w /= w.sum()
        p = w @ B[active]
        if np.linalg.norm(p) <= tol:
            used = w > 0
            return "inside", ids[np.asarray(active)[used]], w[used]
        gain = -(B @ p)  # score advantage of each other document over d for the query -p
        if gain.max() < 0:
            return "outside", -p / np.linalg.norm(p), None
        order = np.argsort(-gain)[:batch]
        new = [j for j in order if gain[j] >= 0 and j not in chosen]
        if not new:
            raise ArithmeticError("could not decide at this tolerance; try a larger tol")
        # Rows with zero weight are not needed to describe the current nearest point.
        active = [j for j, x in zip(active, w) if x > 0] + new
        chosen = set(active)


def best_rank(X, i, max_rank=1, tol=1e-9) -> Finding:
    """Bound the best rank document i can reach. Stops once the rank is proven worse than max_rank."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or not np.isfinite(X).all():
        raise ValueError("X must be a 2-D array of finite numbers")
    if not 0 <= i < len(X):
        raise IndexError(f"document {i} is not in 0..{len(X) - 1}")
    if max_rank < 1:
        raise ValueError("max_rank must be at least 1")
    alive = np.ones(len(X), bool)
    alive[i] = False
    certs = []
    while True:
        kind, a, b = _hull_step(X, X[i], alive, tol)
        if kind == "outside":
            scores = X @ a
            return Finding(i, len(certs) + 1, 1 + int((scores > scores[i]).sum()), a, certs)
        certs.append((a, b))
        alive[a] = False
        if len(certs) >= max_rank:
            return Finding(i, len(certs) + 1, None, None, certs)


def audit(X, documents=None, max_rank=1, tol=1e-9) -> list[Finding]:
    """Run best_rank for the given document numbers (default: all of them)."""
    X = np.asarray(X, dtype=float)
    return [best_rank(X, int(i), max_rank, tol) for i in (range(len(X)) if documents is None else documents)]

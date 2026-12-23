import numpy as np
import pytest
from scipy.optimize import linprog

from neverfirst import audit, best_rank

SQUARE = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]], float)


def test_centre_of_a_square_is_dark():
    f = best_rank(np.vstack([SQUARE, [[0.1, 0.0]]]), 4)
    assert f.dark and f.rank_at_least == 2


def test_nested_squares_push_the_rank_down():
    X = np.vstack([SQUARE, 2 * SQUARE, 3 * SQUARE, [[0.05, 0.02]]])
    f = best_rank(X, 12, max_rank=10)
    q = np.random.default_rng(0).normal(size=(20000, 2)) @ X.T
    seen = 1 + (q > q[:, [12]]).sum(1).min()
    assert f.rank_at_least > 2 and f.rank_at_least <= seen <= f.rank_at_most


def in_hull_lp(X, i):
    A = np.delete(X, i, 0)
    r = linprog(np.zeros(len(A)), A_eq=np.vstack([A.T, np.ones(len(A))]), b_eq=np.r_[X[i], 1], method="highs")
    return r.status == 0


@pytest.mark.parametrize("dim", [2, 3, 5, 8])
def test_agrees_with_linear_programming(dim):
    X = np.random.default_rng(dim).normal(size=(120, dim))
    assert [f.dark for f in audit(X)] == [in_hull_lp(X, i) for i in range(len(X))]


@pytest.mark.parametrize("dim", [3, 6])
def test_evidence_can_be_replayed(dim):
    X = np.random.default_rng(1).normal(size=(200, dim))
    for f in audit(X, max_rank=5):
        used = [j for ids, _ in f.certificates for j in ids]
        assert len(used) == len(set(used)) and f.index not in used
        for ids, w in f.certificates:
            assert w.min() > 0 and w.sum() == pytest.approx(1)
            np.testing.assert_allclose(w @ X[ids], X[f.index], atol=1e-7)
        if f.query is not None:
            s = X @ f.query
            assert 1 + (s > s[f.index]).sum() == f.rank_at_most >= f.rank_at_least


def test_normalised_vectors_are_never_dark():
    X = np.random.default_rng(2).normal(size=(150, 6))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    assert not any(f.dark for f in audit(X))


def test_exact_duplicate_is_never_strictly_first():
    X = np.vstack([SQUARE, SQUARE[:1]])
    f = best_rank(X, 4)
    assert f.dark and f.duplicate
    assert not best_rank(np.vstack([SQUARE, [[0.1, 0.0]]]), 4).duplicate


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        best_rank([[np.nan, 1.0]], 0)
    with pytest.raises(ValueError):
        best_rank(SQUARE, 0, max_rank=0)
    with pytest.raises(IndexError):
        best_rank(SQUARE, -1)


AWKWARD = {
    "grid": np.array([[a, b] for a in range(6) for b in range(6)], float),
    "flat": np.random.default_rng(0).normal(size=(80, 2)) @ np.random.default_rng(1).normal(size=(2, 10)),
    "outlier": np.vstack([np.random.default_rng(2).normal(size=(80, 4)), [[1e6] * 4]]),
    "tiny": np.random.default_rng(3).normal(size=(80, 4)) * 1e-8,
    "far from origin": np.random.default_rng(4).normal(size=(80, 4)) * 1e-3 + 100,
}


@pytest.mark.parametrize("name", AWKWARD)
def test_awkward_data_agrees_with_linear_programming(name):
    X = AWKWARD[name]
    scaled = (X - X.mean(0)) / np.abs(X - X.mean(0)).max()
    assert [f.dark for f in audit(X)] == [in_hull_lp(scaled, i) for i in range(len(X))]

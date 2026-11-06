"""mlp_router's sparse design matrix (decision 36) is the old dense [agent one-hot | embedding] matrix, element for
element, and sklearn treats it like the dense one (toy scale; at real scale fits differ in summation order)."""
import numpy as np
import scipy.sparse as sp
from sklearn.neural_network import MLPRegressor

from midian.methods.mlp_router import design


def _dense(E):                                  # the construction mlp_router used before 2026-11-06
    n, m, d = E.shape
    return np.concatenate([np.repeat(np.eye(n, dtype=np.float32), m, 0), E.reshape(n * m, d)], 1)


def test_design_is_the_dense_matrix_and_fits_agree():
    rng = np.random.default_rng(0)
    n, m, d = 40, 12, 16
    E = rng.standard_normal((n, m, d)).astype(np.float32)
    Y = (rng.random(n * m) < 0.5).astype(np.float32)
    X = design(E)
    assert sp.issparse(X) and np.array_equal(X.toarray(), _dense(E))
    q = rng.standard_normal(d).astype(np.float32)
    Q = design(np.broadcast_to(q, (n, 1, d)))                           # fetch's query: one row per agent
    assert np.array_equal(Q.toarray(), np.concatenate([np.eye(n, dtype=np.float32), np.tile(q, (n, 1))], 1))
    fit = lambda A: MLPRegressor(hidden_layer_sizes=(32,), max_iter=30, random_state=0).fit(A, Y)  # noqa: E731
    p_sparse, p_dense = fit(X).predict(Q), fit(_dense(E)).predict(Q.toarray())
    assert np.allclose(p_sparse, p_dense, atol=1e-4)

"""mlp_router's sparse design matrix (decision 36) is the old dense [agent one-hot | embedding] matrix, element for
element, and sklearn treats it like the dense one (toy scale; at real scale fits differ in summation order)."""
import numpy as np
import scipy.sparse as sp
from sklearn.neural_network import MLPRegressor

from midian.methods.mlp_router import design, fit_torch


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


def test_torch_fit_is_sklearns_fit():
    """fit_torch in float64 follows MLPRegressor step for step (init, shuffles, ragged last batch, Adam, stopping)."""
    rng = np.random.default_rng(1)
    n, m, d = 40, 12, 16                                                # 480 rows: batches of 200, 200, 80
    E = rng.standard_normal((n, m, d))
    q = rng.standard_normal(d)
    X = design(E).astype(np.float64)
    for Y, epochs in ((rng.random(n * m) < 0.5, 30), (np.full(n * m, 0.5), 2000)):   # the second stops early
        sk = MLPRegressor(hidden_layer_sizes=(32,), max_iter=epochs, random_state=0).fit(X, Y)
        W1, b1, W2, b2 = fit_torch(E, Y.astype(np.float64), 32, epochs, dtype="float64")
        assert np.allclose(W1, sk.coefs_[0], atol=1e-9) and np.allclose(W2, sk.coefs_[1], atol=1e-9)
        got = (np.maximum(W1[:n] + q @ W1[n:] + b1, 0) @ W2 + b2)[:, 0]
        assert np.allclose(got, sk.predict(design(np.broadcast_to(q, (n, 1, d))).astype(np.float64)), atol=1e-9)
    assert sk.n_iter_ < 2000

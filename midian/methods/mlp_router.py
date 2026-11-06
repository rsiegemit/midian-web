"""RouterBench's MLP predictive router (Hu et al. 2024) on MIDIAN's probe budget, without the report channel.

Mechanism: one regressor (prompt embedding concatenated with an agent one-hot) -> success, fit on the n*K*b probes; at
route time every agent is scored on the task's text and the argmax is picked. Offline only (sklearn has no masked
multi-output partial fit); the online learned router is knn_router(online=True).

Ledger: build = n*K*b probes; fetch = n comparisons; observe = 0.
Params: hidden=128, epochs=30.
The design matrix is built sparse (2026-11-06, decision 36): the same matrix, but dense (float32) it is 7-33 GB at
n = 10^4 (peak 13-65 GB). Same arithmetic in a different summation order, so, like any float-level change, the fitted
net and per-task picks move within the MLP's numerical spread (decision 33); rows before 2026-11-06 used dense."""
import numpy as np
import scipy.sparse as sp
from sklearn.neural_network import MLPRegressor

from ._est import scan_argmax
from ._learned import probe_set, task_vec
from .base import Method


def design(E):
    """[agent one-hot | embedding] as CSR, built directly: E (n, m, d) -> (n*m, n + d); agent i owns rows i*m.."""
    n, m, d = E.shape
    data = np.concatenate([np.ones((n * m, 1), np.float32), E.reshape(n * m, d)], 1).ravel()
    cols = np.empty((n * m, d + 1), np.int32)
    cols[:, 0], cols[:, 1:] = np.arange(n * m) // m, np.arange(n, n + d)
    return sp.csr_matrix((data, cols.ravel(), np.arange(0, data.size + 1, d + 1)), shape=(n * m, n + d))


class MLPRouter(Method):
    name = "mlp_router"
    needs = frozenset({"probe"})

    def __init__(self, hidden=128, epochs=30, **p):
        super().__init__(hidden=hidden, epochs=epochs, **p)
        self.hidden, self.epochs = hidden, epochs

    def build(self, view, budget):
        self.view = view
        E, Y = probe_set(view, budget.b)                                # (n, m, d), (n, m)
        self.model = MLPRegressor(hidden_layer_sizes=(self.hidden,), max_iter=self.epochs,
                                  random_state=0).fit(design(E), Y.reshape(-1))

    def fetch(self, task):
        q = task_vec(self.view, task)
        X = design(np.broadcast_to(q, (self.view.n, 1, q.size)))                 # one row per agent
        return scan_argmax(self.view, self.model.predict(X))

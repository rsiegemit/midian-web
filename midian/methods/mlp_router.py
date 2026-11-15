"""RouterBench's MLP predictive router (Hu et al. 2024) on MIDIAN's probe budget, without the report channel.

Mechanism: one regressor (prompt embedding concatenated with an agent one-hot) -> success, fit on the n*K*b probes; at
route time every agent is scored on the task's text and the argmax is picked. Offline only (sklearn has no masked
multi-output partial fit); the online learned router is knn_router(online=True).

Ledger: build = n*K*b probes; fetch = n comparisons; observe = 0.
Params: hidden=128, epochs=30.
The design matrix is built sparse (2026-11-06, decision 36): the same matrix, but dense (float32) it is 7-33 GB at
n = 10^4 (peak 13-65 GB). Same arithmetic in a different summation order, so, like any float-level change, the fitted
net and per-task picks move within the MLP's numerical spread (decision 33); rows before 2026-11-06 used dense.
RTE_MLP_TORCH=1 (opt-in) runs the same fit in torch, on a GPU when one is visible (fit_torch): sklearn rewrites all
(n + d) * hidden first-layer weights in numpy on every step, 0.26 s per step at n = 10^5. Float-level change again."""
import numpy as np
import scipy.sparse as sp
from sklearn.neural_network import MLPRegressor

from ..config import flag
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


def fit_torch(E, Y, hidden, epochs, dtype="float32"):
    """MLPRegressor(hidden_layer_sizes=(hidden,), max_iter=epochs, random_state=0).fit(design(E), Y) step for step (same
    initial weights, shuffle order, loss, Adam and stopping rule), the one-hot block of the first layer as a row lookup.
    Returns the weights W1 (n + d, hidden), b1, W2 (hidden, 1), b2 as numpy arrays."""
    import torch
    n, m, d = E.shape
    N, alpha, rs = n * m, 1e-4, np.random.RandomState(0)
    dev, dt = "cuda" if torch.cuda.is_available() else "cpu", getattr(torch, dtype)
    P = []
    for i, o in ((n + d, hidden), (hidden, 1)):
        r = np.sqrt(6.0 / (i + o))
        P += [torch.as_tensor(rs.uniform(-r, r, (i, o)), dtype=dt, device=dev),
              torch.as_tensor(rs.uniform(-r, r, o), dtype=dt, device=dev)]
    W1, b1, W2, b2 = P
    M, V = [torch.zeros_like(p) for p in P], [torch.zeros_like(p) for p in P]
    X, y = torch.as_tensor(E.reshape(N, d), dtype=dt), torch.as_tensor(Y.reshape(N), dtype=dt)
    idx, t, best, bad = np.arange(N), 0, np.inf, 0
    for _ in range(epochs):
        idx = idx[rs.permutation(N)]                                  # sklearn.utils.shuffle of the previous order
        tot = torch.zeros((), dtype=torch.float64, device=dev)
        for lo in range(0, N, 200):
            j = torch.from_numpy(idx[lo:lo + 200])
            a, x, yb, B = (j // m).to(dev), X[j].to(dev), y[j].to(dev), len(j)
            h = torch.relu(W1[a] + x @ W1[n:] + b1)
            dl = (h @ W2 + b2)[:, 0] - yb
            tot += (0.5 * dl.square().mean() + 0.5 * alpha * (W1.square().sum() + W2.square().sum()) / B) * B
            dh = dl[:, None] * W2.T * (h > 0)
            g1 = alpha * W1
            torch.use_deterministic_algorithms(True)                  # CUDA index_add_ is run-dependent otherwise
            g1.index_add_(0, a, dh)
            torch.use_deterministic_algorithms(False)
            g1[n:] += x.T @ dh
            t += 1
            lr = 1e-3 * np.sqrt(1 - 0.999 ** t) / (1 - 0.9 ** t)
            G = g1 / B, dh.sum(0) / B, (h.T @ dl[:, None] + alpha * W2) / B, dl.sum(0, True) / B
            for p, g, mo, v in zip(P, G, M, V):
                mo.mul_(0.9).add_(g, alpha=0.1)
                v.mul_(0.999).addcmul_(g, g, value=0.001)
                p.addcdiv_(mo, v.sqrt().add_(1e-8), value=-lr)
        loss = float(tot) / N
        bad = bad + 1 if loss > best - 1e-4 else 0
        best = min(best, loss)
        if bad > 10:                                                  # sklearn: tol 1e-4, n_iter_no_change 10
            break
    if not all(torch.isfinite(p).all() for p in P):                   # sklearn raises too (NaN scores pick agent 0)
        raise ValueError("fit_torch: non-finite weights")
    return [p.cpu().numpy() for p in P]


class MLPRouter(Method):
    name = "mlp_router"
    needs = frozenset({"probe"})

    def __init__(self, hidden=128, epochs=30, **p):
        super().__init__(hidden=hidden, epochs=epochs, **p)
        self.hidden, self.epochs = hidden, epochs

    def build(self, view, budget):
        self.view = view
        E, Y = probe_set(view, budget.b)                                # (n, m, d), (n, m)
        if flag("RTE_MLP_TORCH"):
            W1, b1, W2, b2 = fit_torch(E, Y, self.hidden, self.epochs)
            n = view.n
            self.score = lambda q: (np.maximum(W1[:n] + q @ W1[n:] + b1, 0) @ W2 + b2)[:, 0]
        else:
            model = MLPRegressor(hidden_layer_sizes=(self.hidden,), max_iter=self.epochs,
                                 random_state=0).fit(design(E), Y.reshape(-1))
            Q = lambda q: design(np.broadcast_to(q, (view.n, 1, q.size)))            # one row per agent
            self.score = lambda q: model.predict(Q(q))

    def fetch(self, task):
        return scan_argmax(self.view, self.score(task_vec(self.view, task)))

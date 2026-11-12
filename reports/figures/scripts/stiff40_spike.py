"""The 40-dof stiff fixed-point test of the preCICE spike, re-run without neofoam.

Pure-numpy copies of
- the spike's native IQN-ILS prototype (scratchpad precice_spike/iqnils_native.py), and
- NeoFOAM's AitkenRelaxation (framework/coupling/strategies/acceleration.py),
on the problem of precice_spike/test_native2.py, recording the relative residual
||H(x_k) - x_k|| / ||H(x_k)|| of every iteration of every time window.
"""

import numpy as np


class Aitken:
    def __init__(self, relaxation=0.1):
        self.relaxation, self._last, self._residual, self._omega = relaxation, None, None, 0.0

    def _factor(self, residual, iteration):
        previous = self._residual if iteration > 1 else None
        self._residual = residual
        if previous is None or np.linalg.norm(previous) <= 1e-6 * np.linalg.norm(residual):
            self._omega = self.relaxation
            return self._omega
        change = residual - previous
        squared = float(change @ change)
        if squared > 0.0:
            self._omega *= -float(previous @ change) / squared
        return self._omega

    def __call__(self, values, iteration):
        if iteration == 1:
            self._last = None
        if self._last is not None:
            residual = values - self._last
            values = self._last + self._factor(residual, iteration) * residual
        self._last = values
        return values


class IQNILS:
    def __init__(self, relaxation=0.1, max_used_iterations=50, time_windows_reused=0, filter_limit=1e-3):
        self.relaxation, self.max_used, self.reuse, self.filter_limit = (
            relaxation, max_used_iterations, time_windows_reused, filter_limit)
        self._x = self._res = self._xt = None
        self._V, self._W, self._old = [], [], []

    def __call__(self, xt, iteration):
        if iteration == 1:
            if self._V and self.reuse > 0:
                self._old = ([(self._V, self._W)] + self._old)[: self.reuse]
            self._V, self._W, self._x, self._res, self._xt = [], [], None, None, None
        if self._x is None:
            self._x = self._xt = xt
            self._res = None
            return xt
        r = xt - self._x
        if self._res is not None:
            self._V.insert(0, r - self._res)
            self._W.insert(0, xt - self._xt)
            del self._V[self.max_used:], self._W[self.max_used:]
        self._res, self._xt = r, xt
        V = [v for vs, _ in [(self._V, self._W)] + self._old for v in vs]
        W = [w for _, ws in [(self._V, self._W)] + self._old for w in ws]
        if not V:
            x_new = self._x + self.relaxation * r
        else:
            V, W = np.column_stack(V), np.column_stack(W)
            Q, R = np.linalg.qr(V)
            keep = np.abs(np.diag(R)) > self.filter_limit * np.linalg.norm(R[:, 0])
            keep[0] = True
            if not keep.all():
                V, W = V[:, keep], W[:, keep]
                Q, R = np.linalg.qr(V)
            alpha = np.linalg.solve(R, -Q.T @ r)
            x_new = xt + W @ alpha
        self._x = x_new
        return x_new


def problem():
    rng = np.random.default_rng(0)
    n = 40
    Qm, _ = np.linalg.qr(rng.standard_normal((n, n)))
    eig = np.r_[-2.5, -1.8, 1.5, 0.9, -0.7, rng.uniform(-0.3, 0.3, n - 5)]
    J = Qm @ np.diag(eig) @ Qm.T
    b = rng.standard_normal(n)
    return n, J, b


def solve(acc, windows=4, max_iter=200, tol=1e-8):
    """Iterations and residual history per window; error of the last window's solution."""
    n, J, b = problem()
    d = np.zeros(n)
    its, hist, errors = [], [], []
    for w in range(windows):
        bw = b * (1 + 0.05 * w)
        h = []
        for k in range(1, max_iter):
            out = acc(J @ d + bw, k)
            res = np.linalg.norm(out - d) / np.linalg.norm(out)
            h.append(res)
            if res <= tol:
                d = out
                break
            d = out
        its.append(k)
        hist.append(h)
        errors.append(float(np.linalg.norm(d - np.linalg.solve(np.eye(n) - J, bw))))
    return its, hist, errors


if __name__ == "__main__":
    for name, acc in [("IQN-ILS reuse=2", IQNILS(0.1, time_windows_reused=2)),
                      ("IQN-ILS reuse=0", IQNILS(0.1)), ("Aitken", Aitken(0.1))]:
        its, _, err = solve(acc)
        print(name, its, ["%.2e" % e for e in err])

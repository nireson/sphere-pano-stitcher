"""Bundle adjustment: robust Levenberg-Marquardt with analytic Jacobians.

Camera model
------------
Each photo has a rotation ``R_k = exp([w_k]) R0_k`` (``R0_k`` from the gimbal), and all photos
share a focal length ``f = f0 * exp(lf)`` and radial distortion ``k1, k2``.

With ``use_parallax`` the model also gives every photo a small camera-centre offset ``c_k`` (a
hovering drone drifts 0.2-0.6 m in wind between shots) and adds a horizontal ground plane at
distance ``H`` below the panorama centre. Rays above the horizon are treated as infinitely far
away; rays below it hit the ground plane. That turns the drift into parallax on the ground, which
is what a pure-rotation model cannot explain and why it leaves doubled trees and broken roads.

Residual
--------
For a match (pixel ``pa`` in photo a, ``pb`` in b) the ray of ``pa`` is intersected with the scene
model, re-observed from b's centre, and compared with b's measured ray: ``r = f0 * (u/|u| - d_b)``
(roughly pixels). Each match contributes both a->b and b->a residuals so the problem is symmetric.

The cost is a Cauchy (Lorentzian) robust loss of the residuals plus Gaussian priors that keep
each rotation near its gimbal reading (tight in tilt, looser in yaw), the lens near nominal, and
the camera centres near the GPS/barometer track. The normal equations are small and dense
(``3n + 4 + 3n`` unknowns for ``n`` photos), so they are assembled with ``np.bincount`` and solved
directly; IRLS weights make each LM step a weighted Gauss-Newton step on the Cauchy loss.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .features import Matches
from .geometry import DEG, FloatArray, skew, so3_exp, so3_left_jacobian

NOMINAL_GROUND = 0.75  # initial ground distance, as a fraction of the drone's height above take-off


@dataclass
class Priors:
    sig_tilt: float = 1.0 * DEG  # gimbal pitch/roll are good to about a degree
    sig_yaw: float = 4.0 * DEG  # compass yaw is worse
    sig_log_f: float = 0.08
    sig_k1: float = 0.08
    sig_k2: float = 0.05
    sig_log_ground: float = 0.5


class BundleProblem:
    """Parameter vector layout: ``[w (3n) | log f, k1, k2, log H (4) | z (3n, parallax only)]``.

    Camera centres are ``c = c_bound * tanh(z / c_bound)``, in units of the nominal ground distance,
    so drift can never run away to absurd values.
    """

    NG = 4

    def __init__(
        self,
        matches: Matches,
        n: int,
        R0: list[FloatArray] | FloatArray,
        f0: float,
        width: int,
        height: int,
        use_parallax: bool = False,
        robust_px: float = 2.0,
        priors: Priors | None = None,
        c_prior: FloatArray | None = None,
        c_sigma: FloatArray | None = None,
    ) -> None:
        self.m = matches
        self.n = n
        self.R0 = np.array(R0)
        self.f0 = f0
        self.cx, self.cy = width / 2, height / 2
        self.use_parallax = use_parallax
        self.priors = priors or Priors()
        self.robust_px = robust_px
        self.nr = 3 * n
        self.nc = 3 * n if use_parallax else 0
        self.npar = self.nr + self.NG + self.nc
        self.c_bound = 0.12
        self.c_prior = np.zeros((n, 3)) if c_prior is None else np.asarray(c_prior, float)
        self.c_sigma = np.full((n, 3), 0.03) if c_sigma is None else np.asarray(c_sigma, float)

    # -------------------------------------------------------------------------------- parameters

    def unpack(self, x: FloatArray) -> tuple[FloatArray, float, float, float, FloatArray, float]:
        """x -> (rotations (n,3,3), f, k1, k2, centres (n,3), ground distance H)."""
        R = so3_exp(x[: self.nr].reshape(self.n, 3)) @ self.R0
        lf, k1, k2, lh = x[self.nr : self.nr + 4]
        if self.use_parallax:
            C = self.c_bound * np.tanh(x[self.nr + 4 :].reshape(self.n, 3) / self.c_bound)
        else:
            C = np.zeros((self.n, 3))
        return R, self.f0 * math.exp(lf), float(k1), float(k2), C, math.exp(lh)

    def x0(self) -> FloatArray:
        x = np.zeros(self.npar)
        x[self.nr + 3] = math.log(NOMINAL_GROUND)
        if self.use_parallax:
            z = np.arctanh(np.clip(self.c_prior / self.c_bound, -0.95, 0.95)) * self.c_bound
            x[self.nr + 4 :] = z.ravel()
        return x

    def _dc_dz(self, x: FloatArray) -> FloatArray:
        t = np.tanh(x[self.nr + 4 :].reshape(self.n, 3) / self.c_bound)
        return 1.0 - t * t

    # -------------------------------------------------------------------------------- residuals

    def _rays(self, f: float, k1: float, k2: float, px: FloatArray, jac: bool) -> tuple[FloatArray, FloatArray | None]:
        """Unit camera rays for pixels, and d(ray)/d(log f, k1, k2, log H) (m, 3, 4)."""
        xd = (px[:, 0] - self.cx) / f
        yd = (px[:, 1] - self.cy) / f
        r2 = xd * xd + yd * yd
        s = 1 + k1 * r2 + k2 * r2 * r2
        p = np.stack([xd * s, yd * s, np.ones_like(xd)], 1)
        L = np.linalg.norm(p, axis=1)
        d = p / L[:, None]
        if not jac:
            return d, None
        m = len(px)
        ds_dlf = (k1 + 2 * k2 * r2) * (-2 * r2)
        dp = np.zeros((m, 3, 4))
        dp[:, 0, 0] = -xd * s + xd * ds_dlf
        dp[:, 1, 0] = -yd * s + yd * ds_dlf
        dp[:, 0, 1] = xd * r2
        dp[:, 1, 1] = yd * r2
        dp[:, 0, 2] = xd * r2 * r2
        dp[:, 1, 2] = yd * r2 * r2
        Pn = (np.eye(3)[None] - d[:, :, None] * d[:, None, :]) / L[:, None, None]
        return d, Pn @ dp

    def _direction(self, R, Jl, C, H, ia, ib, da, dda, db, ddb, jac):
        """Residual of rays from a re-observed in b. Returns r (m,3) and J (m,3,16) with columns
        ``[w_a(3), w_b(3), globals(4), c_a(3), c_b(3)]``."""
        m = len(ia)
        Ra, Rb = R[ia], R[ib]
        q = np.einsum("mij,mj->mi", Ra, da)  # world ray of a
        Y = q.copy()
        down = (q[:, 2] < -1e-4) if self.use_parallax else np.zeros(m, bool)
        if down.any():
            ca, cb, qd = C[ia[down]], C[ib[down]], q[down]
            t = (-H - ca[:, 2]) / qd[:, 2]
            Y[down] = ca + qd * t[:, None] - cb  # ground point seen from b's centre
        u = np.einsum("mji,mj->mi", Rb, Y)  # R_b^T Y
        nu = np.linalg.norm(u, axis=1)
        un = u / nu[:, None]
        r = (un - db) * self.f0
        if not jac:
            return r, None
        Nu = (np.eye(3)[None] - un[:, :, None] * un[:, None, :]) / nu[:, None, None]
        RbT = np.transpose(Rb, (0, 2, 1))
        A = Nu @ RbT  # d e / d Y
        dq_dw = -skew(q) @ Jl[ia]
        dq_dg = Ra @ dda
        dY_dq = np.repeat(np.eye(3)[None], m, 0)
        dY_dH = np.zeros((m, 3))
        dY_dca = np.zeros((m, 3, 3))
        dY_dcb = np.zeros((m, 3, 3))
        if down.any():
            qd = q[down]
            ca = C[ia[down]]
            t = (-H - ca[:, 2]) / qd[:, 2]
            ez = np.array([0.0, 0.0, 1.0])
            dY_dq[down] = t[:, None, None] * np.eye(3)[None] - (t / qd[:, 2])[:, None, None] * (
                qd[:, :, None] * ez[None, None, :]
            )
            dY_dH[down] = (-qd / qd[:, 2:3]) * H  # w.r.t. log H
            dc = np.repeat(np.eye(3)[None], len(qd), 0)
            dc[:, :, 2] += -qd / qd[:, 2:3]
            dY_dca[down] = dc
            dY_dcb[down] = -np.eye(3)[None]
        J = np.zeros((m, 3, 16))
        AdYq = A @ dY_dq
        J[:, :, 0:3] = AdYq @ dq_dw
        J[:, :, 3:6] = Nu @ RbT @ skew(Y) @ Jl[ib]
        J[:, :, 6:10] = AdYq @ dq_dg - ddb
        J[:, :, 9] += np.einsum("mij,mj->mi", A, dY_dH)
        J[:, :, 10:13] = A @ dY_dca
        J[:, :, 13:16] = A @ dY_dcb
        return r, J * self.f0

    def evaluate(self, x: FloatArray, jac: bool = True):
        """Match residuals (2m, 3), and with ``jac`` the per-row Jacobian blocks and their columns."""
        R, f, k1, k2, C, H = self.unpack(x)
        Jl = so3_left_jacobian(x[: self.nr].reshape(self.n, 3)) if jac else None
        da, dda = self._rays(f, k1, k2, self.m.pa, jac)
        db, ddb = self._rays(f, k1, k2, self.m.pb, jac)
        r1, J1 = self._direction(R, Jl, C, H, self.m.i, self.m.j, da, dda, db, ddb, jac)
        r2, J2 = self._direction(R, Jl, C, H, self.m.j, self.m.i, db, ddb, da, dda, jac)
        r = np.concatenate([r1, r2], 0)
        if not jac:
            return r, None, None
        m = self.m.count

        def cols_for(ia: np.ndarray, ib: np.ndarray) -> np.ndarray:
            c = np.zeros((m, 16), np.int64)
            c[:, 0:3] = 3 * ia[:, None] + np.arange(3)
            c[:, 3:6] = 3 * ib[:, None] + np.arange(3)
            c[:, 6:10] = self.nr + np.arange(4)
            c[:, 10:13] = self.nr + 4 + 3 * ia[:, None] + np.arange(3)
            c[:, 13:16] = self.nr + 4 + 3 * ib[:, None] + np.arange(3)
            return c

        J = np.concatenate([J1, J2], 0)
        cols = np.concatenate([cols_for(self.m.i, self.m.j), cols_for(self.m.j, self.m.i)], 0)
        if self.use_parallax:
            g = self._dc_dz(x)  # chain rule through the tanh bound
            J[:m, :, 10:13] *= g[self.m.i][:, None, :]
            J[:m, :, 13:16] *= g[self.m.j][:, None, :]
            J[m:, :, 10:13] *= g[self.m.j][:, None, :]
            J[m:, :, 13:16] *= g[self.m.i][:, None, :]
        else:
            J, cols = J[:, :, :10], cols[:, :10]
        return r, J, cols

    def dense_jacobian(self, x: FloatArray) -> FloatArray:
        """Full (2m*3, npar) Jacobian of the match residuals; for testing against finite differences."""
        r, J, cols = self.evaluate(x)
        out = np.zeros((r.shape[0], 3, self.npar))
        for k in range(cols.shape[1]):
            np.add.at(out, (np.arange(r.shape[0]), slice(None), cols[:, k]), J[:, :, k])
        return out.reshape(-1, self.npar)

    # -------------------------------------------------------------------------------- priors

    def mean_terms(self, x: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Gauge fix: the panorama centre is the mean camera position. Residuals (3,), Jacobian (3, npar)."""
        if not self.use_parallax:
            return np.zeros(0), np.zeros((0, self.npar))
        C = self.unpack(x)[4]
        wgt = self.robust_px / 0.002
        J = np.zeros((3, self.npar))
        g = self._dc_dz(x)
        for k in range(3):
            J[k, self.nr + 4 + k :: 3] = g[:, k] / self.n * wgt
        return C.mean(0) * wgt, J

    def prior_terms(self, x: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Diagonal Gaussian priors: residuals (x - mean) / sigma scaled to pixels, and the diagonal."""
        p = self.priors
        sig = np.empty(self.npar)
        mean = np.zeros(self.npar)
        rot = sig[: self.nr].reshape(self.n, 3)
        rot[:, :2] = p.sig_tilt
        rot[:, 2] = p.sig_yaw
        sig[self.nr : self.nr + 4] = [p.sig_log_f, p.sig_k1, p.sig_k2, p.sig_log_ground]
        mean[self.nr + 3] = math.log(NOMINAL_GROUND)
        if self.use_parallax:
            sig[self.nr + 4 :] = self.c_sigma.ravel()
            mean[self.nr + 4 :] = self.c_prior.ravel()
        s = self.robust_px / sig
        return (x - mean) * s, s

    def cost(self, x: FloatArray, r: FloatArray | None = None) -> float:
        if r is None:
            r, _, _ = self.evaluate(x, jac=False)
        e2 = (r * r).sum(1)
        c2 = self.robust_px**2
        pr, _ = self.prior_terms(x)
        mr, _ = self.mean_terms(x)
        return float(0.5 * c2 * np.log1p(e2 / c2).sum() + 0.5 * (pr * pr).sum() + 0.5 * (mr * mr).sum())

    def match_errors(self, x: FloatArray) -> FloatArray:
        """Per-match reprojection error in pixels at the solved focal length (mean of both directions)."""
        r, _, _ = self.evaluate(x, jac=False)
        f = self.unpack(x)[1]
        e = np.linalg.norm(r, axis=1) * (f / self.f0)
        m = self.m.count
        return 0.5 * (e[:m] + e[m:])


@dataclass
class SolveReport:
    iterations: int
    initial_cost: float
    final_cost: float
    converged: bool


def levenberg_marquardt(
    prob: BundleProblem,
    x0: FloatArray,
    max_iter: int = 40,
    on_iter: Callable[[int, float], None] | None = None,
) -> tuple[FloatArray, SolveReport]:
    """Minimise ``prob.cost`` with Levenberg-Marquardt and Cauchy IRLS weights."""
    x = x0.copy()
    lam = 1e-3
    npar = prob.npar
    r, J, cols = prob.evaluate(x)
    cost = prob.cost(x, r)
    initial = cost
    c2 = prob.robust_px**2
    diag = np.diag_indices(npar)
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        wgt = 1.0 / (1.0 + (r * r).sum(1) / c2)
        Jw = J * wgt[:, None, None]
        blocks = np.einsum("mki,mkj->mij", Jw, J)
        gb = np.einsum("mki,mk->mi", Jw, r)
        lin = (cols[:, :, None] * npar + cols[:, None, :]).ravel()
        A = np.bincount(lin, weights=blocks.ravel(), minlength=npar * npar).reshape(npar, npar)
        g = np.bincount(cols.ravel(), weights=gb.ravel(), minlength=npar)
        pr, ps = prob.prior_terms(x)
        A[diag] += ps * ps
        g += pr * ps
        mr, mJ = prob.mean_terms(x)
        if mr.size:
            A += mJ.T @ mJ
            g += mJ.T @ mr

        improved = False
        rel = 0.0
        dx = np.zeros(npar)
        for _ in range(10):
            Ad = A.copy()
            Ad[diag] *= 1 + lam
            Ad[diag] += 1e-9
            try:
                dx = -np.linalg.solve(Ad, g)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            xn = x + dx
            cn = prob.cost(xn)
            if cn < cost:
                rel = (cost - cn) / max(cost, 1e-12)
                x, cost = xn, cn
                lam = max(lam / 5, 1e-7)
                improved = True
                break
            lam *= 8
        if on_iter:
            on_iter(it, cost)
        if not improved:
            converged = True  # no downhill step at any damping: a (local) minimum
            break
        r, J, cols = prob.evaluate(x)
        if rel < 1e-7 or np.abs(dx).max() < 1e-9:
            converged = True
            break
    return x, SolveReport(it, initial, cost, converged)

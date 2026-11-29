"""Dynamic Bernoulli-Gaussian (BG) regression, fitted by mean-field variational Bayes (CAVI).

Implements Bernardi, Bianchi & Bianco (2023), Section 2:
    y_t = sum_j beta_jt x_{j,t-1} + eps_t,   eps_t ~ N(0, exp(h_t))
    beta_jt = b_jt * gamma_jt,  b_j ~ GMRF(eta_j^2),  gamma_jt | omega_jt ~ Bern(expit(omega_jt)),
    omega_j ~ GMRF(xi_j^2),  h ~ GMRF(nu^2)
Updates follow Props 2.1 (b), 2.2 (gamma), 2.3 (omega), 2.5 (h), B.7-B.10 (Polya-Gamma and variances),
optional Prop 2.6 (B-spline smoothing, "BGS") and Algorithm 2 (dropping predictors).

All GMRF precision matrices share the tridiagonal Q from the paper. Q^-1 is never formed: a
tridiagonal LU gives the posterior mean and the diagonal / first off-diagonal of the covariance in O(n).

Choices the paper (as far as I read) does not pin down are marked ASSUMPTION.
"""
import numpy as np
from scipy.special import expit


def q_diag(m, k0):
    q = np.full(m, 2.0)
    q[0] = 1.0 + 1.0 / k0
    q[-1] = 1.0
    return q


def q_mul(qd, v):
    out = qd * v
    out[:-1] -= v[1:]
    out[1:] -= v[:-1]
    return out


def tridiag(a, lam, rhs):
    """For symmetric tridiagonal T with diagonal `a` and every off-diagonal equal to -lam (lam>0):
    returns (T^-1 rhs, diag(T^-1), first off-diagonal of T^-1). Stable ratio recursions, O(m)."""
    m = len(a)
    al = a.tolist()
    rl = rhs.tolist()
    c2 = lam * lam
    r = [0.0] * m
    s = [0.0] * m
    r[0] = al[0]
    for i in range(1, m):
        r[i] = al[i] - c2 / r[i - 1]
    s[m - 1] = al[m - 1]
    for i in range(m - 2, -1, -1):
        s[i] = al[i] - c2 / s[i + 1]
    y = [0.0] * m
    y[0] = rl[0]
    for i in range(1, m):
        y[i] = rl[i] + lam * y[i - 1] / r[i - 1]
    x = [0.0] * m
    x[m - 1] = y[m - 1] / r[m - 1]
    for i in range(m - 2, -1, -1):
        x[i] = (y[i] + lam * x[i + 1]) / r[i]
    d = [0.0] * m
    d[m - 1] = 1.0 / r[m - 1]
    off = [0.0] * (m - 1)
    for i in range(m - 2, -1, -1):
        d[i] = 1.0 / (r[i] - c2 / s[i + 1])
        off[i] = lam * d[i] / s[i + 1]
    return np.array(x), np.array(d), np.array(off)


def _quad_trace(qd, mean, sdiag, soff):
    """E[v'Qv] = mean'Q mean + tr(Q Sigma) for a tridiagonal Q."""
    quad = np.sum(qd * mean**2) - 2.0 * np.sum(mean[:-1] * mean[1:])
    tr = np.sum(qd * sdiag) - 2.0 * np.sum(soff)
    return quad + tr


def _pg_mean(c):
    c = np.maximum(c, 1e-8)
    return np.tanh(c / 2.0) / (2.0 * c)


def _bspline_basis(n, k):
    from scipy.interpolate import BSpline
    deg = 3
    nint = max(k - deg, 1)
    inner = np.linspace(0, 1, nint + 1)
    knots = np.r_[[0.0] * deg, inner, [1.0] * deg]
    x = np.linspace(0, 1, n)
    W = BSpline.design_matrix(np.clip(x, 0, 1 - 1e-12), knots, deg).toarray()
    return W


def _smooth_gamma(theta, W):
    """Prop 2.6: B-spline-constrained Bernoulli approximation to Bern(expit(theta_t))."""
    from scipy.optimize import minimize
    f0 = np.linalg.lstsq(W, theta, rcond=None)[0]

    def negpsi(f):
        eta = W @ f
        p = expit(eta)
        val = np.sum((theta - eta) * p + np.logaddexp(0.0, eta))
        grad = W.T @ ((theta - eta) * p * (1 - p))
        return -val, -grad

    res = minimize(negpsi, f0, jac=True, method="L-BFGS-B", options={"maxiter": 50})
    return expit(W @ res.x)


def fit_bg(X, y, k0=10.0, A_xi=2.0, B_xi=5.0, A_eta=0.01, B_eta=0.01, A_nu=0.01, B_nu=0.01,
           max_iter=150, tol=1e-3, init_li_eta=100.0, drop=True, drop_eps=0.01, smooth=False, n_basis=12, verbose=False):
    """X: (n,p) with row i = x_{t-1} aligned to y[i] = y_t. Both should be on O(1) scale.
    ASSUMPTION: k0=10 (the text I read does not give k0)."""
    n, p = X.shape
    m = n + 1
    qd = q_diag(m, k0)
    W = _bspline_basis(n, n_basis) if smooth else None

    mb = np.zeros((p, m)); Sb = np.ones((p, m))
    mg = np.full((p, n), 0.5)
    mom = np.zeros((p, m)); Som = np.ones((p, m))
    mh = np.full(m, np.log(np.var(y) + 1e-12)); Sh = np.full(m, 0.1)
    li_eta = np.full(p, init_li_eta)         # E[1/eta_j^2]  ASSUMPTION: start stiff (eta~0.1) to avoid noise-fitting
    li_xi = np.full(p, A_xi / B_xi)          # E[1/xi_j^2], prior mean
    li_nu = 100.0                            # E[1/nu^2]  (nu ~ 0.1 start)
    active = list(range(p))
    F = (X.T * (mg * mb[:, 1:])).sum(0)

    for it in range(max_iter):
        old_mg = mg.copy(); old_F = F.copy()
        einv = np.exp(-mh[1:] + Sh[1:] / 2.0)           # E[1/sigma_t^2]
        for j in active:
            xj = X[:, j]
            r = y - F + xj * mg[j] * mb[j, 1:]          # partial residual
            a = li_eta[j] * qd
            a[1:] += einv * mg[j] * xj**2               # D_j^2 + E[1/eta^2] Q
            rhs = np.zeros(m); rhs[1:] = einv * mg[j] * xj * r
            mean, sd, so = tridiag(a, li_eta[j], rhs)
            li_eta[j] = (A_eta + m / 2.0) / (B_eta + 0.5 * _quad_trace(qd, mean, sd, so))
            Eb2 = mean[1:]**2 + sd[1:]
            wq = mom[j, 1:] - 0.5 * einv * (xj**2 * Eb2 - 2.0 * mean[1:] * xj * r)
            g_new = _smooth_gamma(wq, W) if smooth else expit(wq)
            F += xj * (g_new * mean[1:] - mg[j] * mb[j, 1:])
            mb[j] = mean; Sb[j] = sd; mg[j] = g_new
        # omega block (Prop 2.3) and xi^2, Polya-Gamma means (B.7)
        for j in active:
            mz = _pg_mean(np.sqrt(mom[j, 1:]**2 + Som[j, 1:]))
            a = li_xi[j] * qd
            a[1:] += mz
            rhs = np.zeros(m); rhs[1:] = mg[j] - 0.5
            mean, sd, so = tridiag(a, li_xi[j], rhs)
            mom[j] = mean; Som[j] = sd
            li_xi[j] = (A_xi + m / 2.0) / (B_xi + 0.5 * _quad_trace(qd, mean, sd, so))
        # log-volatility (Prop 2.5, damped Newton) and nu^2 (B.10)
        V = np.zeros(n)
        for j in active:
            V += X[:, j]**2 * (mg[j] * (mb[j, 1:]**2 + Sb[j, 1:]) - (mg[j] * mb[j, 1:])**2)
        Eeps2 = (y - F)**2 + V
        ex = np.exp(-mh + Sh / 2.0)
        grad = np.zeros(m); grad[1:] = -0.5 + 0.5 * Eeps2 * ex[1:]
        grad -= li_nu * q_mul(qd, mh)
        a = li_nu * qd; a[1:] += 0.5 * Eeps2 * ex[1:]
        step, Sh, so_h = tridiag(a, li_nu, grad)
        mh = mh + np.clip(step, -1.0, 1.0)
        li_nu = (A_nu + m / 2.0) / (B_nu + 0.5 * _quad_trace(qd, mh, Sh, so_h))
        # Algorithm 2: drop predictors whose inclusion probability is ~0 at every t
        if drop and it >= 3:
            for j in list(active):
                if mg[j].max() < drop_eps:
                    F -= X[:, j] * mg[j] * mb[j, 1:]
                    mg[j] = 0.0
                    active.remove(j)
        delta = max(np.abs(mg - old_mg).max(), np.sqrt(np.mean((F - old_F) ** 2)))
        if verbose:
            print(f"iter {it:3d} active={len(active):3d} delta={delta:.5f}")
        if delta < tol and it >= 3:
            break
    return dict(mb=mb, Sb=Sb, mg=mg, mom=mom, Som=Som, mh=mh, Sh=Sh, li_eta=li_eta, li_xi=li_xi,
                li_nu=li_nu, active=active, iters=it + 1, X=X, y=y, F=F)


def forecast(fit, x_new):
    """One-step-ahead mean and sd (random-walk forecast of b, omega, h). Inputs on the fit's scale."""
    act = fit["active"]
    pi = np.zeros(len(fit["mb"]))
    for j in act:
        var_om = fit["Som"][j, -1] + 1.0 / fit["li_xi"][j]
        pi[j] = expit(fit["mom"][j, -1] / np.sqrt(1.0 + np.pi * var_om / 8.0))
    mb_n = fit["mb"][:, -1]
    var_b = fit["Sb"][:, -1] + 1.0 / fit["li_eta"]
    mean = float(np.sum(x_new * pi * mb_n))
    var_beta = pi * (mb_n**2 + var_b) - (pi * mb_n)**2
    var_h = fit["Sh"][-1] + 1.0 / fit["li_nu"]
    var = float(np.sum(x_new**2 * var_beta) + np.exp(fit["mh"][-1] + var_h / 2.0))
    return mean, float(np.sqrt(var)), pi

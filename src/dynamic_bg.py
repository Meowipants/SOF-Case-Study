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
           max_iter=250, tol=1e-2, drop=True, drop_eps=0.10, smooth=False, n_basis=12, verbose=False):
    """Fit the independent-predictor BG model.

    This follows the update ordering and starting values in the authors' released
    ``BGTVP_independent.R`` implementation.  In particular, each factor updates
    b -> eta -> omega -> xi -> gamma, and gamma starts at 1/2.  ``drop_eps=.10``
    mirrors their released implementation; set ``drop=False`` only for a
    diagnostic comparison, not to claim a different paper specification.
    """
    n, p = X.shape
    m = n + 1
    qd = q_diag(m, k0)
    W = _bspline_basis(n, n_basis) if smooth else None

    # These are the authors' released starting values, not tuning choices.
    mb = np.zeros((p, m)); Sb = np.full((p, m), 0.8)
    mg = np.full((p, n), 0.5)
    mom = np.zeros((p, m)); Som = np.full((p, m), 0.5)
    mz = np.full((p, n), 1e-3)
    mh = np.zeros(m); Sh = np.ones(m)
    li_eta = np.full(p, np.sqrt(n))           # E[1/eta_j^2]
    li_xi = np.full(p, 0.1)                   # E[1/xi_j^2]
    li_nu = 3.0                               # E[1/nu^2]
    eta2 = np.full(p, 0.1)
    xi2 = np.ones(p)
    nu2 = 0.3
    active = list(range(p))
    # F is the current fitted forecast E[y_t].  The paper's key decomposition
    # is beta_(j,t) = b_(j,t) * gamma_(j,t), represented here by mb * mg.
    F = (X.T * (mg * mb[:, 1:])).sum(0)
    par_old = np.r_[nu2, eta2, xi2]

    for it in range(max_iter):
        einv = np.exp(-mh[1:] + Sh[1:] / 2.0)           # E[1/sigma_t^2]
        for j in active:
            xj = X[:, j]
            old_b = mb[j, 1:].copy()
            # Partial residual: temporarily remove factor j so its random-walk
            # coefficient is estimated from what that factor adds on its own.
            r = y - F + xj * mg[j] * old_b
            a = li_eta[j] * qd
            a[1:] += einv * mg[j] * xj**2               # D_j^2 + E[1/eta^2] Q
            rhs = np.zeros(m); rhs[1:] = einv * mg[j] * xj * r
            mean, sd, so = tridiag(a, li_eta[j], rhs)
            Bq_eta = B_eta + 0.5 * _quad_trace(qd, mean, sd, so)
            Aq_eta = A_eta + m / 2.0
            li_eta[j] = Aq_eta / Bq_eta
            eta2[j] = Bq_eta / (Aq_eta - 1.0)
            mb[j] = mean; Sb[j] = sd

            # The released code updates the latent inclusion path *before*
            # computing gamma.  The earlier Python scaffold did this in a
            # separate later sweep, which can lock every gamma near zero.
            aom = li_xi[j] * qd
            aom[1:] += mz[j]
            om, som, so_om = tridiag(aom, li_xi[j], np.r_[0.0, mg[j] - 0.5])
            mom[j] = om; Som[j] = som
            mz[j] = _pg_mean(np.sqrt(om[1:] ** 2 + som[1:]))
            Bq_xi = B_xi + 0.5 * _quad_trace(qd, om, som, so_om)
            Aq_xi = A_xi + m / 2.0
            li_xi[j] = Aq_xi / Bq_xi
            xi2[j] = Bq_xi / (Aq_xi - 1.0)

            Eb2 = mean[1:]**2 + sd[1:]
            wq = om[1:] - 0.5 * einv * (xj**2 * Eb2 - 2.0 * mean[1:] * xj * r)
            # expit maps the latent inclusion score to P(gamma_jt = 1), a
            # probability—not a forced 0/1 decision.
            g_new = _smooth_gamma(wq, W) if smooth else expit(wq)
            F += xj * (g_new * mean[1:] - mg[j] * old_b)
            mg[j] = g_new
        # log-volatility (Prop 2.5, damped Newton) and nu^2 (B.10)
        V = np.zeros(n)
        for j in active:
            V += X[:, j]**2 * (mg[j] * (mb[j, 1:]**2 + Sb[j, 1:]) - (mg[j] * mb[j, 1:])**2)
        # Volatility rises when residuals are large.  V includes uncertainty in
        # the dynamic coefficients, rather than treating them as known exactly.
        Eeps2 = (y - F)**2 + V
        # Proposition 4 is an inner Newton optimisation.  Iterate it rather than
        # taking a single damped step, as the original scaffold did.
        for _ in range(100):
            ex = np.exp(-mh + Sh / 2.0)
            grad = np.zeros(m); grad[1:] = -0.5 + 0.5 * Eeps2 * ex[1:]
            grad -= li_nu * q_mul(qd, mh)
            ah = li_nu * qd; ah[1:] += 0.5 * Eeps2 * ex[1:]
            step, sh_new, so_h = tridiag(ah, li_nu, grad)
            mh_new = np.clip(mh + step, -10.0, 10.0)
            if np.max(np.abs(mh_new - mh)) < 1e-2:
                mh, Sh = mh_new, sh_new
                break
            mh, Sh = mh_new, sh_new
        Bq_nu = B_nu + 0.5 * _quad_trace(qd, mh, Sh, so_h)
        Aq_nu = A_nu + m / 2.0
        li_nu = Aq_nu / Bq_nu
        nu2 = Bq_nu / (Aq_nu - 1.0)

        # The authors' released R code applies this after iteration 2.  It is
        # deliberately exposed so the diagnostic no-drop run remains possible.
        if drop and it >= 1:
            for j in list(active):
                if mg[j].max() < drop_eps:
                    # Paper implementation's computation shortcut: a factor
                    # whose inclusion probability stays below .10 is removed.
                    F -= X[:, j] * mg[j] * mb[j, 1:]
                    mg[j] = 0.0
                    active.remove(j)
        par_new = np.r_[nu2, eta2, xi2]
        delta = np.max(np.abs(par_new - par_old) / np.maximum(np.abs(par_old), 1e-12))
        if verbose:
            print(f"iter {it:3d} active={len(active):3d} delta={delta:.5f}")
        if delta < tol and it >= 1:
            break
        par_old = par_new
    return dict(mb=mb, Sb=Sb, mg=mg, mom=mom, Som=Som, mh=mh, Sh=Sh, li_eta=li_eta, li_xi=li_xi,
                li_nu=li_nu, active=active, iters=it + 1, X=X, y=y, F=F, mz=mz)


def forecast(fit, x_new):
    """One-step-ahead mean and sd (random-walk forecast of b, omega, h). Inputs on the fit's scale."""
    act = fit["active"]
    pi = np.zeros(len(fit["mb"]))
    for j in act:
        # Project the latent inclusion random walk forward by one time step.
        var_om = fit["Som"][j, -1] + 1.0 / fit["li_xi"][j]
        pi[j] = expit(fit["mom"][j, -1] / np.sqrt(1.0 + np.pi * var_om / 8.0))
    mb_n = fit["mb"][:, -1]
    var_b = fit["Sb"][:, -1] + 1.0 / fit["li_eta"]
    # One-step forecast: current factor value × chance factor is on × expected
    # coefficient.  Summing this over all active factors gives E[y_(t+1)].
    mean = float(np.sum(x_new * pi * mb_n))
    var_beta = pi * (mb_n**2 + var_b) - (pi * mb_n)**2
    var_h = fit["Sh"][-1] + 1.0 / fit["li_nu"]
    var = float(np.sum(x_new**2 * var_beta) + np.exp(fit["mh"][-1] + var_h / 2.0))
    return mean, float(np.sqrt(var)), pi

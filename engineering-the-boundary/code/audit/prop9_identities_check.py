"""Deterministic identities behind Proposition 8 (prop:implement),
on fresh random systems (independent code):
(1) E[eps_y eps_x^T] at the LMS solution = (P^{-1})_YX, independent of Lambda_BB; and for arbitrary A it equals
    Sigma_YX|B + (A_Y-A_Y*) Sigma_BB (A_X-A_X*)^T (LMS error enters only at second order);
(2) grad_W h(B) at fixed Lambda_BB = -Sigma_YB Sigma_BB^{-1} Sigma_BX = -E[yhat xhat^T] (finite differences);
(3) homeostat ODE dU/dt = U^{-1} - S0 converges to S0^{-1} from random far initial U (and -phi/2 = E_{p0}[-ln p_B] + const);
(4) Euler-Maruyama: stationary precision = Lambda - (d/2)Lambda^2 and the PE-rule equilibrium is the Sylvester solution W_d;
    compare with the EM fixed-point gap reported in the paper (median 6.8e-7 at d=0.01) on the systems of implementable_tightening.py."""
import numpy as np, sys, os, json
from scipy.linalg import solve_discrete_lyapunov, solve_sylvester
from scipy.integrate import solve_ivp
rng = np.random.default_rng(31415)
ld = lambda M: np.linalg.slogdet(M)[1]
def rsys(nY, nB, nX):
    n = nY+nB+nX
    while True:
        Q, _ = np.linalg.qr(rng.normal(size=(n, n))); L = Q @ np.diag(rng.uniform(0.3, 3, n)) @ Q.T
        if np.linalg.eigvalsh(L).min() > 0.1: return L
out = {}; e1 = e1b = e2 = 0; e3 = []; e4 = 0
for trial in range(40):
    nY, nB, nX = rng.integers(1, 4, 3); n = nY+nB+nX
    Y, B, X = np.arange(nY), np.arange(nY, nY+nB), np.arange(nY+nB, n); YX = np.r_[Y, X]; ix = np.ix_
    L = rsys(nY, nB, nX); S = np.linalg.inv(L)
    Ay = S[ix(Y, B)] @ np.linalg.inv(S[ix(B, B)]); Ax = S[ix(X, B)] @ np.linalg.inv(S[ix(B, B)])
    E = S[ix(Y, X)] - Ay @ S[ix(B, X)] - S[ix(Y, B)] @ Ax.T + Ay @ S[ix(B, B)] @ Ax.T
    e1 = max(e1, np.abs(E - np.linalg.inv(L[ix(YX, YX)])[:nY, nY:]).max())
    dAy, dAx = rng.normal(size=Ay.shape), rng.normal(size=Ax.shape); A1, A2 = Ay + dAy, Ax + dAx
    E2 = S[ix(Y, X)] - A1 @ S[ix(B, X)] - S[ix(Y, B)] @ A2.T + A1 @ S[ix(B, B)] @ A2.T
    e1b = max(e1b, np.abs(E2 - (np.linalg.inv(L[ix(YX, YX)])[:nY, nY:] + dAy @ S[ix(B, B)] @ dAx.T)).max())
    # (2) grad h(B) by central differences
    def hB(W):
        M = L.copy(); M[ix(Y, X)] = W; M[ix(X, Y)] = W.T; return 0.5*ld(np.linalg.inv(M)[ix(B, B)])
    W0 = L[ix(Y, X)]; G = np.zeros_like(W0); hh = 1e-6
    for i in range(nY):
        for j in range(nX):
            D = np.zeros_like(W0); D[i, j] = hh; G[i, j] = (hB(W0 + D) - hB(W0 - D))/(2*hh)
    e2 = max(e2, np.abs(G + S[ix(Y, B)] @ np.linalg.solve(S[ix(B, B)], S[ix(B, X)])).max())
    # (3) homeostat ODE from random far initial U
    S0 = np.linalg.inv(rsys(0, nB, 0)) if False else S[ix(B, B)]*rng.uniform(0.5, 2)
    for rep in range(3):
        Q, _ = np.linalg.qr(rng.normal(size=(nB, nB))); U0 = Q @ np.diag(np.exp(rng.uniform(-3, 3, nB))) @ Q.T
        f = lambda t, u: (np.linalg.inv(u.reshape(nB, nB)) - S0).ravel()
        sol = solve_ivp(f, [0, 400], U0.ravel(), rtol=1e-9, atol=1e-12, method='LSODA')
        Uf = sol.y[:, -1].reshape(nB, nB)
        e3.append(np.abs(Uf - np.linalg.inv(S0)).max()/np.abs(np.linalg.inv(S0)).max())
    # (4) EM stationary precision
    d = 0.05/np.linalg.eigvalsh(L).max()
    Sd = solve_discrete_lyapunov(np.eye(n) - d*L, 2*d*np.eye(n))
    e4 = max(e4, np.abs(np.linalg.inv(Sd) - (L - d/2*L@L)).max())
print("(1) max |E[eps_y eps_x^T] - (P^-1)_YX| = %.1e ; second-order LMS-error identity max err %.1e" % (e1, e1b))
print("(2) max |grad h(B) + S_YB S_BB^-1 S_BX| = %.1e" % e2)
print("(3) homeostat ODE: max rel. distance to S0^-1 after t=400 from 120 random far starts: %.1e" % max(e3))
print("(4) EM stationary precision = L - (d/2) L^2: max err %.1e" % e4)
# (4b) systems of implementable_tightening.py: Sylvester W_delta and the gap at it vs the EM fixed point (median 6.8e-7 reported)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))   # code/ of this repository
def make_system_authors(seed):     # transcribed generator (same rng stream) to obtain the same 8 systems
    r = np.random.default_rng(seed)
    while True:
        A = r.normal(0, 0.45, (9, 9)); L = 0.5*(A + A.T); L += (abs(np.linalg.eigvalsh(L).min()) + 0.6)*np.eye(9)
        L[0:3, 6:9] += r.normal(0, 0.25, (3, 3)); L[6:9, 0:3] = L[0:3, 6:9].T
        if np.linalg.eigvalsh(L).min() > 0.05: return L
d = 0.01; gaps = []; fixed_err = []
for s in range(8):
    L = make_system_authors(s); LYY, LXX, LYB, LBX = L[:3, :3], L[6:, 6:], L[:3, 3:6], L[3:6, 6:]
    Wd = solve_sylvester(np.eye(3) - d/2*LYY, -d/2*LXX, d/2*LYB @ LBX)
    M = L.copy(); M[:3, 6:] = Wd; M[6:, :3] = Wd.T; Md = M - d/2*M@M
    fixed_err.append(np.abs(Md[:3, 6:]).max())
    P = np.block([[LYY, Wd], [Wd.T, LXX]]); gaps.append(0.5*(ld(LYY) + ld(LXX) - ld(P)))
print("(4b) Sylvester W_delta: max |(M_delta)_YX| = %.1e; gap Delta(W_delta) median %.2e range %.2e-%.2e (EM fixed point in the paper: median 6.8e-7)"
      % (max(fixed_err), np.median(gaps), min(gaps), max(gaps)))
json.dump(dict(e1=e1, e1b=e1b, e2=e2, e3=max(e3), e4=e4, sylv_gap_median=float(np.median(gaps)), sylv_gaps=gaps),
          open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'prop9_identities_check.json'), 'w'), indent=1)

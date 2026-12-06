"""
thermo_measured.py -- measured thermodynamic price of factorisation in the
linear (Ornstein-Uhlenbeck) systems of Simulations 1-2.

Units: k_B T = 1, mobility mu = 1.  Joint dynamics dz = -Lambda z dt + sqrt(2) dW
(gradient diffusion, invariant law N(0, Lambda^{-1})), exactly as in Sims 1-2.
Boundary clamped at b (the "clamped" setting of Sakthivadivel 2026, Sec. 12.6):
hidden zeta=(y,x) obeys d zeta = -(P zeta + C b) dt + sqrt(2) dW, P = Lambda_HH,
C = Lambda_HB, whose equilibrium law is Pi^b = N(-P^{-1} C b, P^{-1}).
Pi^b is a Gibbs law relative to the clamped product reference
Q^b_Y x Q^b_X = N(-Pd^{-1} C b, Pd^{-1}), Pd = blockdiag(P_YY, P_XX), with action
A_b(y,x) = y^T W x (W = P_YX), as Eq. (12.8) requires.

Quantities computed (all closed form or linear ODEs):
  * Delta_fac (stationary exclusive gap) = 1/2 ln det Pd / det P.
  * One-shot protocols (control potential added to the physical energy, switched
    off at the end = cyclic accounting of Cor. 12.18):
      naive decoupling     K(s)=P+s(Pd-P), field C (target = clamped reference)
      mean-preserving      K(s)=P+s(Pd-P), field H(s)=C+s(Pd P^{-1} C - C)
    linear ramp over duration tau, hold until relaxed (no work), sudden release.
    Mean work, b-averaged over the stationary boundary law, from the moment ODEs.
  * Finite-time optimum (Aurell et al. 2011): W*(tau)=min_{q in Prod}
      [KL(q||Pi)+W2^2(Pi,q)/tau], and the geodesic value Delta+W2^2(Pi,q*)/tau.
  * Maintenance: path-space gap rate (closed form), Girsanov control-cost rates of
    the cancelling controller and of the optimal (stiffened) product controller,
    and the physical steady entropy production (Sakthivadivel Thm 12.11) of
    natural and controlled processes; plus non-reciprocal (NESS) variants.
"""
import json, time, sys
import numpy as np
from numpy.linalg import slogdet, inv, eigvalsh
from scipy.linalg import sqrtm, solve_continuous_lyapunov, block_diag
from scipy.integrate import solve_ivp
from scipy.optimize import minimize

def ld(M): return slogdet(M)[1]
def sym(M): return 0.5 * (M + M.T)

# ----------------------------------------------------------------- systems
def chain(eps):
    n = 13; A = np.zeros((n, n))
    for i in range(n - 1): A[i, i + 1] = A[i + 1, i] = 1
    L = 1.25 * np.eye(n) - 0.45 * A
    L[1, 6] -= eps; L[6, 1] -= eps
    return L

def sim1_random(n_trials=400, seed=1):
    """Random sparse fields of Sim 1 regenerated from the Appendix description
    (an independent random stream; seed below)."""
    rng = np.random.default_rng(seed); out = []
    for t in range(n_trials):
        n = 30
        Wt = np.triu((rng.random((n, n)) < 0.08) * rng.uniform(0.1, 0.3, (n, n)), 1)
        Wt = Wt + Wt.T
        Xi = rng.choice(n, 4, replace=False)
        nb = sorted(set(np.nonzero(Wt[Xi].sum(0))[0]) - set(Xi))
        if len(nb) == 0 or len(nb) > 12:
            continue
        k = 0                                   # environmental change: three new couplings
        while k < 3:
            i, j = rng.choice(n, 2, replace=False)
            if Wt[i, j] == 0:
                Wt[i, j] = Wt[j, i] = rng.uniform(0.1, 0.3); k += 1
        L = -Wt + np.diag(np.abs(Wt).sum(1) + 0.3)
        X = list(Xi); B = list(nb); Y = [i for i in range(n) if i not in X + B]
        out.append(dict(L=L, Y=Y, B=B, X=X, trial=t))
    return out

def sim2_system(seed):
    """Exact generator of implementable_tightening.py (3+3+3, seeds 0-7)."""
    rng = np.random.default_rng(seed)
    while True:
        A = rng.normal(0, 0.45, (9, 9)); L = 0.5 * (A + A.T)
        L += (abs(eigvalsh(L).min()) + 0.6) * np.eye(9)
        L[0:3, 6:9] += rng.normal(0, 0.25, (3, 3)); L[6:9, 0:3] = L[0:3, 6:9].T
        if eigvalsh(L).min() > 0.05:
            return L

# ----------------------------------------------------------------- blocks
def blocks(L, Y, B, X):
    H = list(Y) + list(X); nY = len(Y)
    P = L[np.ix_(H, H)]; C = L[np.ix_(H, list(B))]
    Pd = P.copy(); Pd[:nY, nY:] = 0; Pd[nY:, :nY] = 0
    SB = inv(L)[np.ix_(list(B), list(B))]      # stationary boundary covariance
    return P, C, Pd, SB, nY

def gap(P, Pd): return 0.5 * (ld(Pd) - ld(P))

def kl_gauss(Mq, Sq, Mp, Pp, SB):
    """b-averaged KL( N(Mq b, Sq) || N(Mp b, Pp^{-1}) ), b ~ N(0, SB)."""
    n = Sq.shape[0]; dM = Mq - Mp
    return 0.5 * (np.trace(Pp @ Sq) - n - ld(Sq) - ld(Pp)
                  + np.trace(dM.T @ Pp @ dM @ SB))

# ----------------------------------------------------------------- one-shot ramps
def ramp_work(P, C, Pd, SB, Hend, tau, rtol=1e-9):
    """Linear ramp K: P->Pd, H: C->Hend over [0,tau], then hold (relax), then sudden
    release back to (P,C).  Returns (W_cov, W_mean, KL_target) b-averaged."""
    n, nB = C.shape
    dK = (Pd - P); dH = (Hend - C)
    S0 = inv(P); M0 = -inv(P) @ C
    def rhs(s, v):                                # s in [0,1], d/ds = tau d/dt
        S = v[:n * n].reshape(n, n); M = v[n * n:n * n + n * nB].reshape(n, nB)
        K = P + s * dK; H = C + s * dH
        dS = tau * (-K @ S - S @ K + 2 * np.eye(n))
        dM_ = tau * (-K @ M - H)
        wc = 0.5 * np.trace(dK @ S)               # covariance work rate per ds
        wm = 0.5 * np.trace(dK @ M @ SB @ M.T) + np.trace(dH.T @ M @ SB)
        return np.concatenate([dS.ravel(), dM_.ravel(), [wc, wm]])
    v0 = np.concatenate([S0.ravel(), M0.ravel(), [0.0, 0.0]])
    if tau == 0:
        Wc = 0.5 * np.trace(dK @ S0); Wm = 0.5 * np.trace(dK @ M0 @ SB @ M0.T) + np.trace(dH.T @ M0 @ SB)
    else:
        sol = solve_ivp(rhs, (0, 1), v0, method='LSODA' if tau > 5 else 'RK45',
                        rtol=rtol, atol=1e-11)
        Wc, Wm = sol.y[-2, -1], sol.y[-1, -1]
    # hold: relax to equilibrium of (Pd, Hend); release: work = E_q[U_orig - U_end]
    Sq = inv(Pd); Mq = -inv(Pd) @ Hend
    Wc += 0.5 * np.trace((P - Pd) @ Sq)
    Wm += 0.5 * np.trace((P - Pd) @ Mq @ SB @ Mq.T) + np.trace((C - Hend).T @ Mq @ SB)
    return Wc, Wm, kl_gauss(Mq, Sq, -inv(P) @ C, P, SB)

def quasistatic_free_energy(P, C, Pd, SB, Hend):
    """Reversible work of the ramp alone (field kept on): F_eq(end)-F_eq(start)."""
    F = lambda K, H: 0.5 * ld(K) - 0.5 * np.trace(H.T @ inv(K) @ H @ SB)
    return F(Pd, Hend) - F(P, C)

# ----------------------------------------------------------------- optimal transport
def w2sq(S1, S2):
    r = np.real(sqrtm(S1)); return float(np.trace(S1 + S2 - 2 * np.real(sqrtm(r @ S2 @ r))))

def finite_time_optimum(P, nY, tau, x0=None):
    """min over block-diagonal Gaussian q (means kept) of KL(q||Pi)+W2^2/tau."""
    n = P.shape[0]; nX = n - nY; S = inv(P)
    iy = np.tril_indices(nY); ix = np.tril_indices(nX)
    def unpack(th):
        Ly = np.zeros((nY, nY)); Ly[iy] = th[:len(iy[0])]
        Lx = np.zeros((nX, nX)); Lx[ix] = th[len(iy[0]):]
        return block_diag(Ly @ Ly.T, Lx @ Lx.T)
    def f(th):
        Sq = unpack(th) + 1e-12 * np.eye(n)
        return 0.5 * (np.trace(P @ Sq) - n - ld(Sq) - ld(P)) + w2sq(S, Sq) / tau
    if x0 is None:
        Ly = np.linalg.cholesky(inv(P[:nY, :nY])); Lx = np.linalg.cholesky(inv(P[nY:, nY:]))
        x0 = np.concatenate([Ly[iy], Lx[ix]])
    r = minimize(f, x0, method='L-BFGS-B', options=dict(maxiter=3000, ftol=1e-13, gtol=1e-10))
    return r.fun, r.x

# ----------------------------------------------------------------- maintenance
def ep_linear(K, D=None):
    """Steady entropy production rate of d z = -K z dt + sqrt(2D) dW (Thm 12.11):
    sigma = tr(K^T D^{-1} K Sigma) - tr K, with K Sigma + Sigma K^T = 2D."""
    n = K.shape[0]; D = np.eye(n) if D is None else D
    S = solve_continuous_lyapunov(K, 2 * D)
    return float(np.trace(K.T @ inv(D) @ K @ S) - np.trace(K)), S

def path_gap_rate_sym(P, nY):
    W = P[:nY, nY:]; PY = P[:nY, :nY]; PX = P[nY:, nY:]
    return 0.5 * (np.trace(np.real(sqrtm(PY @ PY + W @ W.T))) + np.trace(np.real(sqrtm(PX @ PX + W.T @ W)))
                  - np.trace(PY) - np.trace(PX))

def path_gap_rate_spectral(K, nY, nw=4001):
    """(1/4pi) int [ln det blockdiag(S^-1) - ln det S^-1] dw, S^-1 = 1/2 (K^T - iw)(K + iw)."""
    n = K.shape[0]; u = np.linspace(-np.pi / 2, np.pi / 2, nw + 2)[1:-1]
    w = np.tan(u); jac = 1 / np.cos(u) ** 2; vals = np.empty_like(w)
    for k, om in enumerate(w):
        Si = 0.5 * (K.T - 1j * om * np.eye(n)) @ (K + 1j * om * np.eye(n))
        vals[k] = (np.linalg.slogdet(Si[:nY, :nY])[1] + np.linalg.slogdet(Si[nY:, nY:])[1]
                   - np.linalg.slogdet(Si)[1])
    return float(np.trapezoid(vals * jac, u) / (4 * np.pi))

def girsanov_rates(P, nY):
    """Control-cost rates 1/4 E_q|u|^2 of (i) the cancelling controller u=(W(x-mx), W^T(y-my))
    and (ii) the stiffened controller giving drift sqrt(P_YY^2+WW^T), sqrt(P_XX^2+W^TW)."""
    W = P[:nY, nY:]; PY = P[:nY, :nY]; PX = P[nY:, nY:]
    rc = 0.25 * (np.trace(W @ inv(PX) @ W.T) + np.trace(W.T @ inv(PY) @ W))
    KY = np.real(sqrtm(PY @ PY + W @ W.T)); KX = np.real(sqrtm(PX @ PX + W.T @ W))
    ro = 0.25 * (np.trace((KY - PY) @ inv(KY) @ (KY - PY)) + np.trace(W @ inv(KX) @ W.T)
                 + np.trace((KX - PX) @ inv(KX) @ (KX - PX)) + np.trace(W.T @ inv(KY) @ W))
    return rc, ro, KY, KX

# ----------------------------------------------------------------- driver
TAUS = [0.0, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000]

def analyse(L, Y, B, X, taus=TAUS, do_opt=True):
    P, C, Pd, SB, nY = blocks(L, Y, B, X)
    D = gap(P, Pd)
    out = dict(gap=D, nY=nY, nB=len(list(B)), nX=len(list(X)))
    Hmp = Pd @ inv(P) @ C
    for name, Hend in (('naive', C), ('meanpres', Hmp)):
        Wc, Wm, KLt = [], [], None
        for tau in taus:
            a, b_, KLt = ramp_work(P, C, Pd, SB, Hend, tau)
            Wc.append(a); Wm.append(b_)
        out[name] = dict(W_cov=Wc, W_mean=Wm, W_tot=list(np.add(Wc, Wm)), KL_target=KLt,
                         Frev_field_kept=quasistatic_free_energy(P, C, Pd, SB, Hend))
    S = inv(P); Sq = inv(Pd)
    out['W2sq_qstar'] = w2sq(S, Sq)
    out['geodesic'] = [D + out['W2sq_qstar'] / t if t > 0 else None for t in taus]
    out['F_decoupled_minus_coupled_b0'] = 0.5 * (ld(Pd) - ld(P))
    if do_opt:
        opt = []; x0 = None
        for t in taus[::-1]:
            if t == 0: opt.append(None); continue
            v, x0 = finite_time_optimum(P, nY, t, x0); opt.append(v)
        out['optimal'] = opt[::-1]
    rc, ro, KY, KX = girsanov_rates(P, nY)
    out['path_rate_closed'] = path_gap_rate_sym(P, nY)
    out['girsanov_cancel'] = rc; out['girsanov_stiff'] = ro
    out['EP_natural'] = ep_linear(P)[0]
    out['EP_cancel'] = ep_linear(Pd)[0]
    out['EP_stiff'] = ep_linear(block_diag(KY, KX))[0]
    return out

def ness_case(rng, nY=3, nX=3, a=0.5):
    """Non-reciprocal hidden coupling: K = [[P_YY, W+aR],[(W-aR)^T, P_XX]]."""
    while True:
        A = rng.normal(0, 0.45, (nY + nX, nY + nX)); P = sym(A) + (abs(eigvalsh(sym(A)).min()) + 0.6) * np.eye(nY + nX)
        W = rng.normal(0, 0.35, (nY, nX)); R = rng.normal(0, 1, (nY, nX))
        K = P.copy(); K[:nY, nY:] = W + a * R; K[nY:, :nY] = (W - a * R).T
        if np.linalg.eigvals(K).real.min() > 0.05: break
    ep_nat, S = ep_linear(K)
    Dst = 0.5 * (ld(S[:nY, :nY]) + ld(S[nY:, nY:]) - ld(S))      # stationary gap (Gaussian)
    Kd = K.copy(); Kd[:nY, nY:] = 0; Kd[nY:, :nY] = 0
    ep_dec = ep_linear(Kd)[0]
    W1 = K[:nY, nY:]; W2 = K[nY:, :nY]
    rc = 0.25 * (np.trace(W1 @ inv(Kd[nY:, nY:]) @ W1.T) + np.trace(W2 @ inv(Kd[:nY, :nY]) @ W2.T))
    pr = path_gap_rate_spectral(K, nY)
    return dict(a=a, gap_stationary=Dst, EP_natural=ep_nat, EP_decoupled=ep_dec,
                girsanov_cancel=rc, path_gap_rate=pr)

if __name__ == '__main__':
    t0 = time.time(); res = dict(units='k_B T = 1, mobility = 1', taus=TAUS)
    L = sim2_system(0); P, C, Pd, SB, nY = blocks(L, range(3), range(3, 6), range(6, 9))
    chk = dict(path_rate_closed=path_gap_rate_sym(P, 3), path_rate_spectral=path_gap_rate_spectral(P, 3),
               girsanov_stiff=girsanov_rates(P, 3)[1])
    res['checks'] = chk; print('checks', chk, flush=True)
    chain_res = []
    for eps in [0.1, 0.2, 0.3, 0.4]:
        r = analyse(chain(eps), [0, 1, 2, 3, 9, 10, 11, 12], [4, 8], [5, 6, 7]); r['eps'] = eps
        chain_res.append(r); print('chain', eps, r['gap'], r['meanpres']['W_tot'][-1], flush=True)
    res['chain'] = chain_res
    s2 = []
    for seed in list(range(8)) + list(range(100, 200)):
        r = analyse(sim2_system(seed), range(3), range(3, 6), range(6, 9)); r['seed'] = seed; s2.append(r)
    res['sim2'] = s2; print('sim2 done', time.time() - t0, flush=True)
    s1 = []
    for d in sim1_random():
        P, C, Pd, SB, nY = blocks(d['L'], d['Y'], d['B'], d['X'])
        if gap(P, Pd) < 1e-10: continue
        r = analyse(d['L'], d['Y'], d['B'], d['X'], taus=[0.0, 1, 10, 100], do_opt=False)
        r['trial'] = d['trial']; s1.append(r)
    res['sim1_random'] = s1; print('sim1 done', len(s1), time.time() - t0, flush=True)
    rng = np.random.default_rng(42)
    res['ness'] = [ness_case(rng, a=a) for a in [0.25, 0.5, 1.0] for _ in range(30)]
    print('ness done', time.time() - t0, flush=True)
    json.dump(res, open('thermo_measured_results.json', 'w'), indent=1, default=float)
    print('saved', time.time() - t0)

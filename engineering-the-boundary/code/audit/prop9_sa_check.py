"""Independent check of Proposition 8 (prop:implement): the four recursions (LMS, boundary covariance,
homeostat, anti-Hebbian) on EXACTLY sampled OU chains (as in assumption (c)), new random systems of
several sizes, new seeds, step-size exponents different from those of implementable_tightening.py. Written from scratch.
Modes: H = homeostat on + prediction-error (PE) rule; G = loop off + stated stochastic gradient of h(B)+Delta
(eps_y eps_x^T + yhat xhat^T); R = loop off + raw rule y x^T; E = loop off + PE rule."""
import numpy as np, json, sys, time, os
from numba import njit, prange
from scipy.integrate import solve_ivp
from scipy.optimize import minimize

def make_sys(seed, nY, nB, nX, sp_scale):
    rng = np.random.default_rng(seed); n = nY + nB + nX
    while True:
        Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
        L = Q @ np.diag(rng.uniform(0.5, 2.5, n)) @ Q.T
        lk = rng.normal(0, 0.3, (nY, nX)); L[:nY, nY+nB:] += lk; L[nY+nB:, :nY] += lk.T
        if np.linalg.eigvalsh(L).min() > 0.15: break
    SB0 = sp_scale*np.linalg.inv(L)[nY:nY+nB, nY:nY+nB]      # set point; sp_scale != 1 forces the homeostat to work
    return L, SB0

@njit(cache=False)
def run(L0, SB0, nY, nB, nX, mode, seed, nsteps, delta, a0, c0, e0, k0, ra, rc, re, rec_every, refresh, nwarm=50000):
    np.random.seed(seed)
    n = nY + nB + nX; L = L0.copy()
    yi = np.arange(nY); bi = np.arange(nY, nY+nB); xi = np.arange(nY+nB, n)
    ev, V = np.linalg.eigh(L)
    z = V @ (np.random.standard_normal(n)/np.sqrt(ev))
    Ay = np.zeros((nY, nB)); Ax = np.zeros((nX, nB)); S = np.eye(nB)
    nrec = (nsteps - 1)//rec_every + 1
    rW = np.zeros((nrec, nY, nX)); rL = np.zeros((nrec, nB, nB)); rAy = np.zeros((nrec, nY, nB))
    rAx = np.zeros((nrec, nX, nB)); rS = np.zeros((nrec, nB, nB)); minev = 1e9; r = 0
    F = np.zeros((n, n)); C = np.zeros((n, n))
    for kk in range(nwarm + nsteps):
        k = kk - nwarm
        if kk % refresh == 0:
            ev, V = np.linalg.eigh(L)
            if ev.min() < minev: minev = ev.min()
            if ev.min() <= 1e-6: return rW, rL, rAy, rAx, rS, minev, max(k, 0)
            F = V @ np.diag(np.exp(-ev*delta)) @ V.T
            C = V @ np.diag(np.sqrt((1 - np.exp(-2*ev*delta))/ev))
        z = F @ z + C @ np.random.standard_normal(n)
        y = z[:nY]; b = z[nY:nY+nB]; x = z[nY+nB:]
        if k < 0:
            a = a0; c = 0.0; e = 0.0
        else:
            a = a0/(1.0 + k/k0)**ra; c = c0/(1.0 + k/k0)**rc; e = e0/(1.0 + k/k0)**re
        yh = Ay @ b; xh = Ax @ b; ey = y - yh; ex = x - xh
        Ay += a*np.outer(ey, b); Ax += a*np.outer(ex, b)
        S += a*(np.outer(b, b) - S)
        if mode == 0:
            D = c*(S - SB0)
            for i in range(nB):
                for j in range(nB):
                    L[nY+i, nY+j] += 0.5*(D[i, j] + D[j, i])
        if mode == 1: dW = e*(np.outer(ey, ex) + np.outer(yh, xh))
        elif mode == 2: dW = e*np.outer(y, x)
        else: dW = e*np.outer(ey, ex)
        for i in range(nY):
            for j in range(nX):
                L[i, nY+nB+j] += dW[i, j]; L[nY+nB+j, i] += dW[i, j]
        if k >= 0 and k % rec_every == 0:
            rW[r] = L[:nY, nY+nB:]; rL[r] = L[nY:nY+nB, nY:nY+nB]; rAy[r] = Ay; rAx[r] = Ax; rS[r] = S; r += 1
    return rW, rL, rAy, rAx, rS, minev, -1

@njit(parallel=True)
def batch(Ls, SB0s, dims, modes, seeds, nsteps, delta, a0, c0, e0, k0, ra, rc, re, rec_every, refresh, maxdim):
    m = Ls.shape[0]; nrec = (nsteps - 1)//rec_every + 1
    W = np.zeros((m, nrec, maxdim, maxdim)); LB = np.zeros((m, nrec, maxdim, maxdim))
    AY = np.zeros((m, nrec, maxdim, maxdim)); AX = np.zeros((m, nrec, maxdim, maxdim)); SS = np.zeros((m, nrec, maxdim, maxdim))
    MINEV = np.zeros(m); BRK = np.zeros(m, np.int64)
    for i in prange(m):
        nY, nB, nX = dims[i, 0], dims[i, 1], dims[i, 2]; n = nY + nB + nX
        rW, rL, rAy, rAx, rS, mev, brk = run(Ls[i, :n, :n].copy(), SB0s[i, :nB, :nB].copy(), nY, nB, nX, modes[i], seeds[i],
                                             nsteps, delta, a0, c0, e0, k0, ra, rc, re, rec_every, refresh)
        W[i, :, :nY, :nX] = rW; LB[i, :, :nB, :nB] = rL; AY[i, :, :nY, :nB] = rAy; AX[i, :, :nX, :nB] = rAx
        SS[i, :, :nB, :nB] = rS; MINEV[i] = mev; BRK[i] = brk
    return W, LB, AY, AX, SS, MINEV, BRK

# ---------------- exact quantities (independent) ----------------
def blocks(nY, nB, nX):
    n = nY+nB+nX; return np.arange(nY), np.arange(nY, nY+nB), np.arange(nY+nB, n)
def setL(L0, W, LBB, nY, nB, nX):
    Y, B, X = blocks(nY, nB, nX); L = L0.copy(); L[np.ix_(Y, X)] = W; L[np.ix_(X, Y)] = W.T
    if LBB is not None: L[np.ix_(B, B)] = LBB
    return L
def condYX(L0, W, nY, nB, nX):
    Y, B, X = blocks(nY, nB, nX); YX = np.r_[Y, X]; P = setL(L0, W, None, nY, nB, nX)[np.ix_(YX, YX)]
    return np.linalg.inv(P)[:nY, nY:]
def gapD(L0, W, nY, nB, nX):
    Y, B, X = blocks(nY, nB, nX); YX = np.r_[Y, X]; P = setL(L0, W, None, nY, nB, nX)[np.ix_(YX, YX)]
    ld = lambda M: np.linalg.slogdet(M)[1]
    return 0.5*(ld(L0[np.ix_(Y, Y)]) + ld(L0[np.ix_(X, X)]) - ld(P))
def LBB_reg(L0, W, SB0, nY, nB, nX):
    Y, B, X = blocks(nY, nB, nX); YX = np.r_[Y, X]; L = setL(L0, W, None, nY, nB, nX)
    P = L[np.ix_(YX, YX)]; Cb = L[np.ix_(B, YX)]
    return np.linalg.inv(SB0) + Cb @ np.linalg.solve(P, Cb.T)
def MI(L, nY, nB, nX):
    Y, B, X = blocks(nY, nB, nX); S = np.linalg.inv(L); YX = np.r_[Y, X]; ld = lambda M: np.linalg.slogdet(M)[1]
    return 0.5*(ld(S[np.ix_(Y, Y)]) + ld(S[np.ix_(X, X)]) - ld(S[np.ix_(YX, YX)]))
def W_circ(L0, nY, nB, nX):
    """minimiser of h(Z) = -1/2 logdet Lambda(W) at fixed Lambda_BB (Thm isolation), by Newton-free BFGS"""
    Y, B, X = blocks(nY, nB, nX)
    def f(wv):
        W = wv.reshape(nY, nX); L = setL(L0, W, None, nY, nB, nX); s, ld = np.linalg.slogdet(L)
        if s <= 0: return 1e10, np.zeros_like(wv)
        S = np.linalg.inv(L); return -0.5*ld, -S[np.ix_(Y, X)].ravel()
    r = minimize(f, L0[np.ix_(Y, X)].ravel(), jac=True, method='BFGS', options=dict(gtol=1e-13, maxiter=5000))
    return r.x.reshape(nY, nX)

if __name__ == '__main__':
    NSTEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 2_000_000
    DELTA, A0, C0, E0, K0, RA, RC, RE = 0.1, 0.02, float(os.environ.get('C0', 0.002)), float(os.environ.get('E0', 0.0006)), 2e4, 0.55, 0.7, 0.85
    REC, REF = 5000, 5
    specs = [(2, 2, 2, 1.0), (2, 3, 2, 1.3), (3, 2, 3, 0.8), (2, 2, 3, 1.0), (3, 3, 2, 1.2), (3, 3, 3, 1.0)]
    seeds_sys = [101, 202, 303, 404, 505, 606]
    sysl = [make_sys(s, *sp) for s, sp in zip(seeds_sys, specs)]
    maxd = 9; modes = [0, 1, 2, 3]
    Ls, SBs, dims, md, sd = [], [], [], [], []
    for i, (L0, SB0) in enumerate(sysl):
        nY, nB, nX, _ = specs[i]
        for m in modes:
            Lp = np.zeros((maxd, maxd)); Lp[:L0.shape[0], :L0.shape[0]] = L0; Sp = np.zeros((maxd, maxd)); Sp[:nB, :nB] = SB0
            Ls.append(Lp); SBs.append(Sp); dims.append((nY, nB, nX)); md.append(m); sd.append(9000 + 17*i + m)
    t0 = time.time()
    W, LB, AY, AX, SS, MINEV, BRK = batch(np.array(Ls), np.array(SBs), np.array(dims, np.int64), np.array(md, np.int64),
                                          np.array(sd, np.int64), NSTEPS, DELTA, A0, C0, E0, K0, RA, RC, RE, REC, REF, maxd)
    wall = time.time() - t0
    ks = np.arange(W.shape[1])*REC
    tau = np.array([np.sum(E0/(1.0 + np.arange(k)/K0)**RE) for k in ks]) if NSTEPS <= 200000 else \
          E0*K0/(1-RE)*((1 + ks/K0)**(1-RE) - 1)
    res = dict(params=dict(NSTEPS=NSTEPS, DELTA=DELTA, A0=A0, C0=C0, E0=E0, K0=K0, RA=RA, RC=RC, RE=RE, refresh=REF,
                           specs=specs, seeds_sys=seeds_sys), wall=wall, tau_end=float(tau[-1]), runs=[])
    for idx in range(len(Ls)):
        i, m = idx//4, md[idx]; nY, nB, nX, _ = specs[i]; L0, SB0 = sysl[i]; n = nY+nB+nX
        Y, B, X = blocks(nY, nB, nX)
        # deterministic comparison flow in slow time tau
        if m == 0 or m == 3:
            fW = lambda t, w: condYX(L0, w.reshape(nY, nX), nY, nB, nX).ravel()
        else:
            fW = lambda t, w: np.linalg.inv(setL(L0, w.reshape(nY, nX), None, nY, nB, nX))[np.ix_(Y, X)].ravel()
        sol = solve_ivp(fW, [0, tau[-1]], L0[np.ix_(Y, X)].ravel(), t_eval=tau, rtol=1e-9, atol=1e-12)
        Wode = sol.y.T.reshape(-1, nY, nX)
        Wk = W[idx, :, :nY, :nX]; LBk = LB[idx, :, :nB, :nB]
        n_ok = len(ks) if BRK[idx] < 0 else max(1, BRK[idx]//REC)
        rel_track = [np.linalg.norm(Wk[r] - Wode[r])/np.linalg.norm(L0[np.ix_(Y, X)]) for r in range(n_ok)]
        Wf = Wk[n_ok-1]; LBf = LBk[n_ok-1] if m == 0 else L0[np.ix_(B, B)]
        Lf = setL(L0, Wf, LBf, nY, nB, nX); Sf = np.linalg.inv(Lf)
        Ast_y = Sf[np.ix_(Y, B)] @ np.linalg.inv(Sf[np.ix_(B, B)]); Ast_x = Sf[np.ix_(X, B)] @ np.linalg.inv(Sf[np.ix_(B, B)])
        Iref = MI(setL(L0, np.zeros((nY, nX)), LBB_reg(L0, np.zeros((nY, nX)), SB0, nY, nB, nX), nY, nB, nX), nY, nB, nX)
        Wc = W_circ(L0, nY, nB, nX)
        # late-window averages (last 20%) to separate bias from fluctuation
        late = range(int(0.8*n_ok), n_ok)
        SBBlate = np.mean([np.linalg.inv(setL(L0, Wk[r], LBk[r] if m == 0 else L0[np.ix_(B, B)], nY, nB, nX))[np.ix_(B, B)] for r in late], 0)
        row = dict(sys=i, dims=(nY, nB, nX), sp_scale=specs[i][3], mode='HGRE'[m], broke_at=int(BRK[idx]), min_eig=float(MINEV[idx]),
                   gap0=gapD(L0, L0[np.ix_(Y, X)], nY, nB, nX), gap_final=gapD(L0, Wf, nY, nB, nX),
                   gap_ode_final=gapD(L0, Wode[n_ok-1], nY, nB, nX), W0norm=float(np.linalg.norm(L0[np.ix_(Y, X)])),
                   Wfinal_norm=float(np.linalg.norm(Wf)), max_rel_track_err=float(np.max(rel_track)),
                   final_rel_track_err=float(rel_track[-1]),
                   Ay_err=float(np.linalg.norm(AY[idx, n_ok-1, :nY, :nB] - Ast_y)/np.linalg.norm(Ast_y)),
                   Ax_err=float(np.linalg.norm(AX[idx, n_ok-1, :nX, :nB] - Ast_x)/np.linalg.norm(Ast_x)),
                   I_final=MI(Lf, nY, nB, nX), I_circ=Iref, I_init=MI(L0, nY, nB, nX),
                   SBB_dev_late=float(np.linalg.norm(SBBlate - SB0)/np.linalg.norm(SB0)),
                   SBB0_dev_init=float(np.linalg.norm(np.linalg.inv(L0)[np.ix_(B, B)] - SB0)/np.linalg.norm(SB0)),
                   LBB_reg_err=float(np.linalg.norm(LBf - LBB_reg(L0, Wf, SB0, nY, nB, nX))/np.linalg.norm(LBB_reg(L0, Wf, SB0, nY, nB, nX))) if m == 0 else None,
                   dist_to_Wcirc=float(np.linalg.norm(Wf - Wc)/np.linalg.norm(L0[np.ix_(Y, X)])),
                   gap_Wcirc=gapD(L0, Wc, nY, nB, nX), Wcirc_norm=float(np.linalg.norm(Wc)))
        res['runs'].append(row)
    json.dump(res, open('prop9_sa_check_%d_c%s.json' % (NSTEPS, os.environ.get('C0', '0.002')), 'w'), indent=1, default=float)
    print('wall %.0f s, tau_end %.2f' % (wall, tau[-1]))
    for r in res['runs']:
        print("sys%d %s sp=%.1f %s brk=%d mineig=%.3f gap %.2e->%.2e (ode %.2e, W° gap %.2e) |W|/|W0| %.3f track max %.3f fin %.3f "
              "Aerr %.3f/%.3f I/I° %.3f I_init/I° %.2f dWcirc %.3f SBBdev %.3f (init %.3f) LBBerr %s" % (
              r['sys'], r['dims'], r['sp_scale'], r['mode'], r['broke_at'], r['min_eig'], r['gap0'], r['gap_final'], r['gap_ode_final'],
              r['gap_Wcirc'], r['Wfinal_norm']/r['W0norm'], r['max_rel_track_err'], r['final_rel_track_err'], r['Ay_err'], r['Ax_err'],
              r['I_final']/r['I_circ'], r['I_init']/r['I_circ'], r['dist_to_Wcirc'], r['SBB_dev_late'], r['SBB0_dev_init'],
              None if r['LBB_reg_err'] is None else round(r['LBB_reg_err'], 4)))

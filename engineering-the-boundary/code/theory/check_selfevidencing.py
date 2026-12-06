"""
Checks for Proposition 5 'Self-evidencing implies tightening' and Corollary 3.
Gaussian setting of Thm 1(iv)/Lemma 4: z=(y,b,x) ~ N(0, Lambda^{-1}), blocks
Lambda_YY, Lambda_XX, Lambda_YB, Lambda_XB fixed, W = Lambda_YX controllable, Lambda_BB fixed or regulated.
Random systems: generator of code/implementable_tightening.py (3+3+3, A~N(0,0.45), shift 0.6, leak N(0,0.25)).
Part A  identity h(X|B) - Delta = h(X|B,Y) = const (also h(Y|B), h(Y,X|B)), over W and Lambda_BB
Part B  finite-difference gradients: grad h(X|B) = -Sigma_YX|B ; grad h(X,B) = grad[h(B)+Delta] = -Sigma_YX
Part C  flows on J_beta = h(X|B) + beta*h(B) with Lambda_BB fixed, beta in {0,.25,.5,.75,1}; and homeostatic tightening
Part D  admissibility of the beta=0 flow with Lambda_BB fixed (does Lambda(W(t)) stay PD?) incl. stressed systems,
        and the sufficient condition Lambda_BB > 2 exp(2 Delta_0) L^T D^{-1} L
Part E  non-Gaussian (binary, 2+2+2 Ising): H(X|B,Y) depends on J_YX; descent on H(X|B) vs on G
Usage: python check_selfevidencing.py   (writes check_selfevidencing.json)
"""
import json, itertools, numpy as np
nY = nB = nX = 3; Y = slice(0, 3); B = slice(3, 6); X = slice(6, 9); YX = np.r_[0:3, 6:9]
LOG2PIE = np.log(2 * np.pi * np.e)
def make_system(seed):
    rng = np.random.default_rng(seed)
    while True:
        A = rng.normal(0, 0.45, (9, 9)); L = 0.5 * (A + A.T)
        L += (abs(np.linalg.eigvalsh(L).min()) + 0.6) * np.eye(9)
        L[Y, X] += rng.normal(0, 0.25, (3, 3)); L[X, Y] = L[Y, X].T
        if np.linalg.eigvalsh(L).min() > 0.05: return L
ld = lambda M: np.linalg.slogdet(M)[1]
def setW(L, W, LBB=None):
    M = L.copy(); M[Y, X] = W; M[X, Y] = W.T
    if LBB is not None: M[B, B] = LBB
    return M
def P_of(L, W):
    P = np.zeros((6, 6)); P[:3, :3] = L[Y, Y]; P[3:, 3:] = L[X, X]; P[:3, 3:] = W; P[3:, :3] = W.T; return P
def Delta(L, W): return 0.5 * (ld(L[Y, Y]) + ld(L[X, X]) - ld(P_of(L, W)))
def hcond(S, a, c):   # h(A|C) from joint covariance S, index arrays
    a = np.asarray(a); c = np.asarray(c)
    if len(c) == 0: Sc = S[np.ix_(a, a)]
    else: Sc = S[np.ix_(a, a)] - S[np.ix_(a, c)] @ np.linalg.solve(S[np.ix_(c, c)], S[np.ix_(c, a)])
    return 0.5 * (len(a) * LOG2PIE + ld(Sc))
iY, iB, iX = np.arange(0, 3), np.arange(3, 6), np.arange(6, 9)
def MI(S, a, c): return hcond(S, a, []) - hcond(S, a, c)
def regulated_LBB(L, W, SB0):
    C = np.hstack([L[B, Y], L[B, X]]); return np.linalg.inv(SB0) + C @ np.linalg.solve(P_of(L, W), C.T)
def SYXcond(L, W): return np.linalg.inv(P_of(L, W))[:3, 3:]
def isPD(M): return np.linalg.eigvalsh(M).min() > 0
out = {}
# ---------------- Part A
devs = {"hX|B": [], "hY|B": [], "hYX|B": []}; consts = []; n_cfg = 0
for s in range(200):
    L0 = make_system(s); rng = np.random.default_rng(10_000 + s)
    cX = 0.5 * (nX * LOG2PIE - ld(L0[X, X])); cY = 0.5 * (nY * LOG2PIE - ld(L0[Y, Y]))
    cYX = 0.5 * ((nX + nY) * LOG2PIE - ld(L0[X, X]) - ld(L0[Y, Y]))
    k = 0
    while k < 10:
        W = L0[Y, X] * rng.uniform(-1.5, 1.5) + rng.normal(0, 0.2, (3, 3))
        LBB = L0[B, B] + rng.normal(0, 0.3) * np.eye(3) + 0.1 * (lambda R: R + R.T)(rng.normal(size=(3, 3)))
        Lm = setW(L0, W, LBB)
        if not isPD(Lm): continue
        S = np.linalg.inv(Lm); D = Delta(L0, W)
        devs["hX|B"].append(hcond(S, iX, iB) - D - cX); devs["hY|B"].append(hcond(S, iY, iB) - D - cY)
        k += 1; n_cfg += 1
out["A_identity"] = dict(n_systems=200, n_configs=n_cfg,
    max_abs_dev_hXgB_minus_Delta_minus_hXgBY=float(np.max(np.abs(devs["hX|B"]))),
    max_abs_dev_hYgB=float(np.max(np.abs(devs["hY|B"]))))
# h(Y,X|B) - Delta: Lemma 5 says Delta = h(YX|B) + c1 with c1 = .5 ld LYY + .5 ld LXX - (nY+nX)/2 ln 2pi e
# => h(YX|B) = Delta - c1 ; check separately
dev3 = []
for s in range(50):
    L0 = make_system(s); c1 = 0.5 * ld(L0[Y, Y]) + 0.5 * ld(L0[X, X]) - 3 * LOG2PIE
    rng = np.random.default_rng(20_000 + s)
    for _ in range(5):
        W = L0[Y, X] * rng.uniform(-1, 1); Lm = setW(L0, W)
        if not isPD(Lm): continue
        S = np.linalg.inv(Lm); dev3.append(hcond(S, np.r_[iY, iX], iB) - (Delta(L0, W) - c1))
out["A_identity"]["max_abs_dev_hYXgB_vs_Lemma5"] = float(np.max(np.abs(dev3)))
# ---------------- Part B gradients by central differences (Lambda_BB fixed)
def hXgB(L0, W): return hcond(np.linalg.inv(setW(L0, W)), iX, iB)
def hXB(L0, W): S = np.linalg.inv(setW(L0, W)); return hcond(S, np.r_[iB, iX], [])
def hB(L0, W): return hcond(np.linalg.inv(setW(L0, W)), iB, [])
def fd(f, L0, W, e=1e-6):
    G = np.zeros_like(W)
    for i in range(3):
        for j in range(3):
            E = np.zeros_like(W); E[i, j] = e; G[i, j] = (f(L0, W + E) - f(L0, W - E)) / (2 * e)
    return G
eB1 = eB2 = eB3 = 0.0
for s in range(50):
    L0 = make_system(s); W = L0[Y, X]; S = np.linalg.inv(L0)
    eB1 = max(eB1, np.abs(fd(hXgB, L0, W) + SYXcond(L0, W)).max())
    eB2 = max(eB2, np.abs(fd(hXB, L0, W) + S[Y, X]).max())
    gB = fd(hB, L0, W); eB3 = max(eB3, np.abs(gB + S[Y, B] @ np.linalg.solve(S[B, B], S[B, X])).max())
out["B_gradients"] = dict(n_systems=50, max_err_grad_hXgB_eq_minus_SigmaYXgB=float(eB1),
    max_err_grad_hXB_eq_minus_SigmaYX=float(eB2), max_err_grad_hB_eq_minus_SYB_SBBinv_SBX=float(eB3))
# ---------------- Part C flows
from scipy.integrate import solve_ivp
def flow(L0, beta, mode="fixed", T=400.0):
    """RK45 integration of dW/dt = (1-beta) Sigma_YX|B + beta Sigma_YX (Lambda_BB fixed), or of the
    tightening flow with the regulation of Thm 2(iv) (mode='homeo'). Admissibility checked on 400 output times."""
    LBB0 = L0[B, B].copy(); SB0 = np.linalg.inv(L0)[B, B]
    def f(t, w):
        W = w.reshape(3, 3); Sc = SYXcond(L0, W)
        if beta == 0: return Sc.ravel()
        S = np.linalg.inv(setW(L0, W)); return ((1 - beta) * Sc + beta * S[Y, X]).ravel()
    sol = solve_ivp(f, (0, T), L0[Y, X].ravel(), t_eval=np.linspace(0, T, 400), rtol=1e-9, atol=1e-12)
    evs = []
    for w in sol.y.T:
        W = w.reshape(3, 3); LBB = regulated_LBB(L0, W, SB0) if mode == "homeo" else LBB0
        evs.append(np.linalg.eigvalsh(setW(L0, W, LBB)).min())
    W = sol.y[:, -1].reshape(3, 3); LBB = regulated_LBB(L0, W, SB0) if mode == "homeo" else LBB0
    Lm = setW(L0, W, LBB); minev = float(min(evs))
    res = dict(Delta=Delta(L0, W), W=float(np.linalg.norm(W)), left_cone=bool(minev <= 0), min_eig=minev)
    if isPD(Lm):
        S = np.linalg.inv(Lm); res.update(I=MI(S, iY, iX), dSBB=float(np.linalg.norm(S[B, B] - SB0) / np.linalg.norm(SB0)))
    else: res.update(I=np.nan, dSBB=np.nan)
    return res
betas = [0.0, 0.25, 0.5, 0.75, 1.0]; NC = 200; C = {b: [] for b in betas}; CH = []; I0s = []; D0s = []
for s in range(NC):
    L0 = make_system(s); S0 = np.linalg.inv(L0); I0s.append(MI(S0, iY, iX)); D0s.append(Delta(L0, L0[Y, X]))
    for b in betas: C[b].append(flow(L0, b))
    CH.append(flow(L0, 0.0, "homeo"))
def summ(rows):
    D = np.array([r["Delta"] for r in rows]); I = np.array([r["I"] for r in rows]); dS = np.array([r["dSBB"] for r in rows])
    return dict(median_final_Delta=float(np.nanmedian(D)), max_final_Delta=float(np.nanmax(D)), min_final_Delta=float(np.nanmin(D)),
                n_exact_Delta_lt_1em8=int((D < 1e-8).sum()), median_final_I=float(np.nanmedian(I)),
                median_rel_drift_SigmaBB=float(np.nanmedian(dS)), n_left_cone=int(sum(r["left_cone"] for r in rows)))
out["C_flows"] = dict(n_systems=NC, median_I0=float(np.median(I0s)), median_Delta0=float(np.median(D0s)),
    **{f"beta={b}": summ(C[b]) for b in betas}, homeostatic_tightening=summ(CH))
# ---------------- Part D admissibility under stress: Lambda_BB lowered so that lambda_min(Lambda(W0)) = eps
def stressed(L0, eps):
    lo, hi = -50.0, 0.0   # shift LBB by c*I with c<0 until min eig = eps
    f = lambda c: np.linalg.eigvalsh(setW(L0, L0[Y, X], L0[B, B] + c * np.eye(3))).min() - eps
    if f(lo) > 0: return None
    for _ in range(100):
        m = 0.5 * (lo + hi)
        if f(m) > 0: hi = m
        else: lo = m
    M = L0.copy(); M[B, B] = L0[B, B] + hi * np.eye(3); return M
Dres = []; ncond = 0; nleft = 0; ncond_and_left = 0; nstress = 0
for s in range(NC):
    L0 = stressed(make_system(s), 1e-3)
    if L0 is None: continue
    nstress += 1; r = flow(L0, 0.0)
    Lc = np.hstack([L0[B, Y], L0[B, X]]); Dm = np.zeros((6, 6)); Dm[:3, :3] = L0[Y, Y]; Dm[3:, 3:] = L0[X, X]
    cond = isPD(L0[B, B] - 2 * np.exp(2 * Delta(L0, L0[Y, X])) * Lc @ np.linalg.solve(Dm, Lc.T))
    ncond += cond; nleft += r["left_cone"]; ncond_and_left += cond and r["left_cone"]
    Dres.append(r)
cond_unstressed = 0
for s in range(NC):
    L0 = make_system(s); Lc = np.hstack([L0[B, Y], L0[B, X]]); Dm = np.zeros((6, 6)); Dm[:3, :3] = L0[Y, Y]; Dm[3:, 3:] = L0[X, X]
    cond_unstressed += isPD(L0[B, B] - 2 * np.exp(2 * Delta(L0, L0[Y, X])) * Lc @ np.linalg.solve(Dm, Lc.T))
out["D_admissibility"] = dict(unstressed_n_left_cone_beta0=out["C_flows"]["beta=0.0"]["n_left_cone"],
    unstressed_n_sufficient_condition_holds=int(cond_unstressed),
    stressed_n_systems=nstress, stressed_n_left_cone_beta0=int(nleft),
    stressed_n_sufficient_condition_holds=int(ncond), stressed_n_condition_holds_but_left=int(ncond_and_left),
    stressed_median_final_Delta=float(np.median([r["Delta"] for r in Dres])))
# ---------------- Part E Ising 2+2+2 (y=0,1; b=2,3; x=4,5), p ∝ exp(sum_{i<j} J_ij s_i s_j + h.s)
iy, ib, ix = [0, 1], [2, 3], [4, 5]; cross = [(i, j) for i in iy for j in ix]
S6 = np.array(list(itertools.product([-1, 1], repeat=6)), float)
def joint(J, hv):
    e = 0.5 * np.einsum("ki,ij,kj->k", S6, J, S6) + S6 @ hv; p = np.exp(e - e.max()); return p / p.sum()
def H_of(p, keep):
    idx = (S6[:, keep] > 0).astype(int) @ (2 ** np.arange(len(keep)))
    m = np.bincount(idx, weights=p, minlength=2 ** len(keep)); m = m[m > 0]; return -(m * np.log(m)).sum()
def ent(J, hv):
    p = joint(J, hv)
    HB = H_of(p, ib); HXB = H_of(p, ib + ix); HYB = H_of(p, iy + ib); HYXB = H_of(p, iy + ib + ix)
    return dict(HXgB=HXB - HB, HXgBY=HYXB - HYB, G=HXB + HYB - HB - HYXB)
def grad(fun, J, hv, e=1e-5):
    g = []
    for (i, j) in cross:
        Jp = J.copy(); Jp[i, j] += e; Jp[j, i] += e; Jm = J.copy(); Jm[i, j] -= e; Jm[j, i] -= e
        g.append((fun(Jp, hv) - fun(Jm, hv)) / (2 * e))
    return np.array(g)
rng = np.random.default_rng(2026); systems = []
for _ in range(100):
    J = rng.normal(scale=0.4, size=(6, 6)); J = (J + J.T) / 2; np.fill_diagonal(J, 0); hv = rng.normal(scale=0.2, size=6)
    for i, j in cross: J[i, j] = J[j, i] = rng.choice([-1, 1]) * rng.uniform(0.5, 0.9)
    systems.append((J, hv))
dep = []; cosang = []; outcomes = {"HXgB": [], "G": []}
for J, hv in systems:
    gX = grad(lambda J, h: ent(J, h)["HXgB"], J, hv); gG = grad(lambda J, h: ent(J, h)["G"], J, hv)
    gN = grad(lambda J, h: ent(J, h)["HXgBY"], J, hv)
    dep.append(np.linalg.norm(gN)); cosang.append(gX @ gG / (np.linalg.norm(gX) * np.linalg.norm(gG)))
    for key in ["HXgB", "G"]:
        Jc = J.copy()
        for it in range(600):
            g = grad(lambda J, h: ent(J, h)[key], Jc, hv)
            for k, (i, j) in enumerate(cross): Jc[i, j] = Jc[j, i] = Jc[i, j] - 0.5 * g[k]
        e = ent(Jc, hv); outcomes[key].append(dict(WF=float(np.linalg.norm([Jc[i, j] for i, j in cross])), G=e["G"], HXgBY=e["HXgBY"]))
def oc(rows):
    WF = np.array([r["WF"] for r in rows]); G = np.array([r["G"] for r in rows])
    return dict(n_decoupled_WF_lt_0p05=int((WF < 0.05).sum()), n_couplings_grew_WF_gt_3=int((WF > 3).sum()),
                median_final_G=float(np.median(G)), max_final_G=float(G.max()))
out["E_ising"] = dict(n_systems=100, median_norm_grad_HXgBY=float(np.median(dep)), min_norm_grad_HXgBY=float(np.min(dep)),
    median_cos_grad_HXgB_vs_grad_G=float(np.median(cosang)), min_cos=float(np.min(cosang)),
    descent_on_HXgB=oc(outcomes["HXgB"]), descent_on_G=oc(outcomes["G"]), lr=0.5, steps=600)
json.dump(out, open("check_selfevidencing.json", "w"), indent=1)
print(json.dumps(out, indent=1))

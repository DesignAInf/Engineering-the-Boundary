"""
Checks for Theorem 4 'Exchange rate between tightening and redrawing', Corollary 4.
Part A  symmetric (gradient-diffusion, Thm 1(iv)) setting with boundary homeostasis, 200 random 3+3+3 systems
        (generator of code/implementable_tightening.py): closed form of I° (R_Y, R_X formula) vs direct,
        DPI bound, 4th-order approximation, distribution of the fraction of I(Y;X) destroyed by tightening.
Part B  symmetric setting, leak through ONE exterior unit (row 0 of W only), 200 systems: tightening vs redrawing;
        redrawing identities (exactness, h(B')-h(B)=h(Y_L|B), floor change = h(Y_L|B,X));
        task information for eta = leaking unit / eta = a non-leaking exterior unit; break-even exchange rate.
Part C  directed (sensory) setting X = A B + W Y_L + xi, 200 random systems with a task variable eta:
        I(eta;B) invariant; -I(eta;Y_L|X_W) <= D_eta <= I(eta;Y_L|X_0); D_Y = h(X_W)-h(X_0);
        Sim-6-type subset (Y_L independent of eta and B): D_eta <= 0.
Part D  Simulation 6 numbers (exact; key D_sim7, scripts sim7_*) and the informative-leak variant; decision rule of the criterion vs brute force.
Usage: python check_exchange_rate.py  (writes check_exchange_rate.json)
"""
import json, numpy as np
LOG2PIE = np.log(2 * np.pi * np.e); ld = lambda M: np.linalg.slogdet(np.atleast_2d(M))[1]
def hc(S, a, c=()):
    a = list(a); c = list(c); Saa = S[np.ix_(a, a)]
    if c: Saa = Saa - S[np.ix_(a, c)] @ np.linalg.solve(S[np.ix_(c, c)], S[np.ix_(c, a)])
    return 0.5 * (len(a) * LOG2PIE + ld(Saa))
def MI(S, a, b, c=()): return hc(S, a, c) - hc(S, a, list(b) + list(c))
q = lambda v: {k: float(np.quantile(v, p)) for k, p in [("min", 0), ("q05", .05), ("q25", .25), ("median", .5), ("q75", .75), ("q95", .95), ("max", 1)]}
iY, iB, iX = [0, 1, 2], [3, 4, 5], [6, 7, 8]; Y = slice(0, 3); B = slice(3, 6); X = slice(6, 9)
def make_system(seed, single_row=False):
    rng = np.random.default_rng(seed)
    while True:
        A = rng.normal(0, 0.45, (9, 9)); L = 0.5 * (A + A.T)
        L += (abs(np.linalg.eigvalsh(L).min()) + 0.6) * np.eye(9)
        if single_row:
            L[1:3, X] = 0; L[X, 1:3] = 0; L[0, X] += rng.normal(0, 0.25 * np.sqrt(3), 3); L[X, 0] = L[0, X]
        else:
            L[Y, X] += rng.normal(0, 0.25, (3, 3)); L[X, Y] = L[Y, X].T
        if np.linalg.eigvalsh(L).min() > 0.05: return L
def P_of(L, W):
    P = np.zeros((6, 6)); P[:3, :3] = L[Y, Y]; P[3:, 3:] = L[X, X]; P[:3, 3:] = W; P[3:, :3] = W.T; return P
def regulated(L, W, SB0):
    C = np.hstack([L[B, Y], L[B, X]]); M = L.copy(); M[Y, X] = W; M[X, Y] = W.T
    M[B, B] = np.linalg.inv(SB0) + C @ np.linalg.solve(P_of(L, W), C.T); return M
def sqrtm_psd(M):
    w, V = np.linalg.eigh(M); return V @ np.diag(np.sqrt(np.maximum(w, 0))) @ V.T
def I_closed(L, SB0):
    R = sqrtm_psd(SB0); RY = R @ L[B, Y] @ np.linalg.solve(L[Y, Y], L[Y, B]) @ R; RX = R @ L[B, X] @ np.linalg.solve(L[X, X], L[X, B]) @ R
    I3 = np.eye(3); val = 0.5 * (ld(I3 + RY) + ld(I3 + RX) - ld(I3 + RY + RX))
    global _sharp; _sharp = 0.5 * min(np.trace(RY @ RX @ np.linalg.inv(I3 + RX)), np.trace(RX @ RY @ np.linalg.inv(I3 + RY)))
    return val, 0.5 * np.trace(RY @ RX), 0.5 * ld(I3 + RY), 0.5 * ld(I3 + RX)
def I_closed_W(L, W, SB0):   # closed form of I(Y;X) under homeostasis at coupling W
    K = np.linalg.inv(P_of(L, W)); C = np.vstack([L[Y, B], L[X, B]]); S = K + K @ C @ SB0 @ C.T @ K
    return 0.5 * (ld(S[:3, :3]) + ld(S[3:, 3:]) - ld(K) - ld(np.eye(3) + SB0 @ C.T @ K @ C))
out = {}
# ---------------- Part A
ub4 = []; ubs = []; sharp_ratio = []; lbfrac = []; bott = []; fr = []; errs = []; err_cf = []; dpi_ok = 0; rel4 = []; I0s = []; Ios = []; dIYB = []; G0s = []
for s in range(200):
    L0 = make_system(s); S0 = np.linalg.inv(L0); SB0 = S0[B, B]
    I0 = MI(S0, iY, iX); err_cf.append(abs(I_closed_W(L0, L0[Y, X], SB0) - I0))
    LT = regulated(L0, np.zeros((3, 3)), SB0); ST = np.linalg.inv(LT); Io_dir = MI(ST, iY, iX)
    Io, Io4, IYB, IXB = I_closed(L0, SB0); errs.append(abs(Io - Io_dir)); dpi_ok += Io <= min(IYB, IXB) + 1e-12
    rel4.append(abs(Io4 - Io) / Io); ub4.append(Io <= Io4 + 1e-15); ubs.append(Io <= _sharp + 1e-15); sharp_ratio.append(Io / _sharp); lbfrac.append(1 - _sharp / I0); bott.append(Io / min(IYB, IXB)); fr.append((I0 - Io) / I0); I0s.append(I0); Ios.append(Io)
    dIYB.append(MI(S0, iY, iB) - MI(ST, iY, iB)); G0s.append(MI(S0, iY, iX, iB))
fr = np.array(fr)
out["A_symmetric_full_leak"] = dict(n_systems=200, max_err_closed_form_Io=float(max(errs)), max_err_closed_form_I_W=float(max(err_cf)),
    n_dpi_bound_holds=int(dpi_ok), fraction_destroyed=q(fr), n_fraction_gt_0p9=int((fr > .9).sum()), n_negative=int((fr < 0).sum()),
    I0=q(I0s), Io=q(Ios), G0=q(G0s), rel_err_4th_order=q(rel4), n_Io_le_half_tr_RYRX=int(sum(ub4)), n_Io_le_sharp_bound=int(sum(ubs)), Io_over_sharp_bound=q(sharp_ratio), fraction_destroyed_lower_bound_from_sharp=q(lbfrac), Io_over_min_IYB_IXB=q(bott), I_YB_lost_by_tightening=q(dIYB))
rng_adv = np.random.default_rng(0); viol = 0
for k in range(100000):
    n = rng_adv.integers(1, 5); A_ = rng_adv.normal(size=(n, n)) * rng_adv.exponential(2); B_ = rng_adv.normal(size=(n, n)) * rng_adv.exponential(2)
    RY = A_ @ A_.T; RX = B_ @ B_.T; I_ = np.eye(n); Io = 0.5 * (ld(I_ + RY) + ld(I_ + RX) - ld(I_ + RY + RX))
    viol += Io > 0.5 * np.trace(RY @ RX @ np.linalg.inv(I_ + RX)) + 1e-10
out["A_symmetric_full_leak"]["adversarial_PSD_pairs_tested"] = 100000; out["A_symmetric_full_leak"]["adversarial_violations_sharp_bound"] = int(viol)
# ---------------- Part B: single exterior endpoint, tightening vs redrawing
rows = []; idchk = []
for s in range(200):
    L0 = make_system(1000 + s, single_row=True); S0 = np.linalg.inv(L0); SB0 = S0[B, B]
    ST = np.linalg.inv(regulated(L0, np.zeros((3, 3)), SB0))
    G0 = MI(S0, iY, iX, iB); I0 = MI(S0, iY, iX); IT = MI(ST, iY, iX)
    # redrawing: omega' = (Y_R={1,2}, B'=(B,y0), X), same law S0
    Gp = MI(S0, [1, 2], iX, iB + [0]); dhB = hc(S0, iB + [0]) - hc(S0, iB); hL_B = hc(S0, [0], iB); hL_BX = hc(S0, [0], iB + iX)
    floor_old = hc(S0, iB) + G0; floor_new = hc(S0, iB + [0]) + Gp
    idchk.append(max(abs(Gp), abs(dhB - hL_B), abs(floor_new - floor_old - hL_BX)))
    r = dict(G0=G0, I0=I0, IT=IT, DT=I0 - IT, frac=(I0 - IT) / I0, hL_B=hL_B, hL_BX=hL_BX,
             # task information in the interior, eta = leaking unit y0 / eta = non-leaking y1
             Deta_leak=MI(S0, [0], iX) - MI(ST, [0], iX), Deta_other=MI(S0, [1], iX) - MI(ST, [1], iX),
             gainB_other=MI(S0, [1], [0], iB), gainB_other_direct=MI(S0, [1], iB + [0]) - MI(S0, [1], iB),
             IetaB_change_T_leak=MI(ST, [0], iB) - MI(S0, [0], iB), IetaB_change_T_other=MI(ST, [1], iB) - MI(S0, [1], iB))
    rows.append(r)
g = lambda k: np.array([r[k] for r in rows])
out["B_symmetric_single_leak"] = dict(n_systems=200, max_err_redrawing_identities=float(max(idchk)),
    G0=q(g("G0")), I0=q(g("I0")), fraction_I_destroyed_by_tightening=q(g("frac")),
    D_T_nats=q(g("DT")), breakeven_rate_nats_per_site=q(g("DT")),
    n_tighten_preferred_at_rate_0p05=int((g("DT") < 0.05).sum()), n_tighten_preferred_at_rate_0p01=int((g("DT") < 0.01).sum()),
    h_YL_given_B=q(g("hL_B")), floor_change_redrawing_h_YL_given_BX=q(g("hL_BX")),
    task_eta_leaking_unit_D_T=q(g("Deta_leak")), task_eta_nonleaking_unit_D_T=q(g("Deta_other")),
    n_Deta_other_negative=int((g("Deta_other") < 0).sum()),
    task_eta_nonleaking_unit_boundary_gain_by_redrawing=q(g("gainB_other")),
    max_err_gain_identity=float(np.abs(g("gainB_other") - g("gainB_other_direct")).max()),
    I_etaB_change_under_tightening_leak=q(g("IetaB_change_T_leak")))
# ---------------- Part C: directed setting
def directed(seed, sim7type=False):
    rng = np.random.default_rng(5000 + seed); ne, nYd, nBd, nXd = 2, 4, 3, 2
    F = rng.normal(0, 1, (nYd, ne)); Hm = rng.normal(0, 0.7, (nBd, nYd)); A = rng.normal(0, 0.7, (nXd, nBd)); Wl = rng.normal(0, 1.0, (nXd, 1))
    if sim7type: F[0] = 0; Hm[:, 0] = 0
    # z = (eta, Y, B, X0, XW): linear map of independent sources (eta, nY, nB, xi)
    d = ne + nYd + nBd + nXd; T = np.zeros((ne + nYd + nBd + 2 * nXd, d))
    T[:ne, :ne] = np.eye(ne); Ty = np.hstack([F, np.eye(nYd), np.zeros((nYd, nBd + nXd))]); T[ne:ne+nYd] = Ty
    Tb = Hm @ Ty + np.hstack([np.zeros((nBd, ne + nYd)), 0.5 * np.eye(nBd), np.zeros((nBd, nXd))]); T[ne+nYd:ne+nYd+nBd] = Tb
    Tx0 = A @ Tb + np.hstack([np.zeros((nXd, ne + nYd + nBd)), 0.5 * np.eye(nXd)]); T[ne+nYd+nBd:ne+nYd+nBd+nXd] = Tx0
    T[ne+nYd+nBd+nXd:] = Tx0 + Wl @ Ty[:1]
    S = T @ T.T; ie = [0, 1]; iy = list(range(2, 6)); ib = [6, 7, 8]; ix0 = [9, 10]; ixw = [11, 12]; iL = [2]
    D_eta = MI(S, ie, ixw) - MI(S, ie, ix0); up = MI(S, ie, iL, ix0); lo = -MI(S, ie, iL, ixw)
    D_Y = MI(S, iy, ixw) - MI(S, iy, ix0); D_Y_cf = hc(S, ixw) - hc(S, ix0)
    G0 = MI(S, iy, ixw, ib); GL = MI(S, iL, ixw, ib); Gp = MI(S, iy[1:], ixw, ib + iL)
    return dict(D_eta=D_eta, up=up, lo=lo, D_Y=D_Y, errDY=abs(D_Y - D_Y_cf), errG=abs(G0 - GL), Gp=abs(Gp),
                redraw_gain=MI(S, ie, ib + iL) - MI(S, ie, ib), redraw_gain_cf=MI(S, ie, iL, ib))
R = [directed(s) for s in range(200)]; R7 = [directed(s, True) for s in range(200)]
gd = lambda rr, k: np.array([r[k] for r in rr])
out["C_directed"] = dict(n_systems=200,
    n_bounds_hold=int(sum((r["lo"] - 1e-12 <= r["D_eta"] <= r["up"] + 1e-12) for r in R)),
    max_err_D_Y_closed_form=float(gd(R, "errDY").max()), max_err_G0_eq_I_YL_X_gB=float(gd(R, "errG").max()),
    max_abs_gap_after_redrawing=float(gd(R, "Gp").max()),
    max_err_redrawing_gain_identity=float(np.abs(gd(R, "redraw_gain") - gd(R, "redraw_gain_cf")).max()),
    D_eta=q(gd(R, "D_eta")), n_D_eta_positive=int((gd(R, "D_eta") > 1e-12).sum()), D_Y=q(gd(R, "D_Y")), n_D_Y_negative=int((gd(R, "D_Y") < 0).sum()),
    upper_bound_slack=q(gd(R, "up") - gd(R, "D_eta")),
    sim7type_n_systems=200, sim7type_max_D_eta=float(gd(R7, "D_eta").max()), sim7type_D_Y=q(gd(R7, "D_Y")),
    sim7type_max_upper_bound=float(gd(R7, "up").max()))
# ---------------- Part D: Simulation 7 exact numbers
def sim7(a_leak, w_eff, recruit=False):
    # variables: eta, y1, y2 (informative, sensed), y_l (leak site), x ; sources eta, n1, n2, nl, eps
    T = np.zeros((5, 5)); T[0, 0] = 1; T[1] = [1, 1, 0, 0, 0]; T[2] = [1, 0, 1, 0, 0]; T[3] = [a_leak, 0, 0, 1, 0]
    if recruit:  # ports on (y1, y_l); interior follows the ports, leak now inside the boundary
        T[4] = 0.5 * (T[1] + T[3]) + w_eff * T[3]; T[4, 4] = 0.5; S = T @ T.T   # Eq. (sim7world) of the paper with l in S
        return dict(G=MI(S, [2], [4], [1, 3]), IetaB=MI(S, [0], [1, 3]), IetaX=MI(S, [0], [4]))
    T[4] = 0.5 * (T[1] + T[2]) + w_eff * T[3]; T[4, 4] += 0.5; S = T @ T.T
    return dict(G=MI(S, [3], [4], [1, 2]), IetaB=MI(S, [0], [1, 2]), IetaX=MI(S, [0], [4]), IYX=MI(S, [1, 2, 3], [4]))
res = {}
for name, a in [("noninformative_leak", 0.0), ("informative_leak", 1.0)]:
    u = sim7(a, 0.6); t = sim7(a, 0.06); r = sim7(a, 0.6, recruit=True)
    res[name] = dict(unshielded=u, shielded=t, recruited=r,
                     D_T_task_interior=u["IetaX"] - t["IetaX"], D_T_task_boundary=u["IetaB"] - t["IetaB"], D_T_world=u["IYX"] - t["IYX"],
                     redraw_task_boundary_change=r["IetaB"] - u["IetaB"],
                     J_none=u["G"] - u["IetaB"], J_tighten=t["G"] - t["IetaB"], J_redraw=r["G"] - r["IetaB"])
out["D_sim7"] = res
# brute-force check of the decision rule on random (G0, D_T, dC, lambda, mu)
rng = np.random.default_rng(7); agree = 0; N = 100000
for _ in range(N):
    G0, DT, dC, lam, mu = rng.exponential(size=5)
    J = {"none": G0, "T": mu * DT, "R": lam * dC}     # J relative to the common terms
    best = min(J, key=J.get)
    rule = "T" if (DT < (lam / mu) * dC and mu * DT < G0) else ("R" if (lam * dC <= mu * DT and lam * dC < G0) else "none")
    agree += best == rule
out["D_rule_agreement"] = dict(n=N, agree=int(agree))
json.dump(out, open("check_exchange_rate.json", "w"), indent=1); print(json.dumps(out, indent=1))

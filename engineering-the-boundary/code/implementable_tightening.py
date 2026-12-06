"""
Implementable anti-Hebbian tightening, Proposition 8 (Simulation 2, homeostasis paragraph).

Sample paths of the OU diffusion dz = -Lambda z dt + sqrt(2) dB (Euler-Maruyama) with z=(y,b,x),
3 exterior (Y) + 3 boundary (B) + 3 interior (X) variables. Learning uses only local signals:
  fast   : LMS predictors  A_y <- A_y + a_t eps_y b^T,  A_x <- A_x + a_t eps_x b^T   (eps = endpoint - A b)
           running boundary covariance  S <- S + a_t (b b^T - S)
  middle : homeostatic regulator  Lambda_BB <- Lambda_BB + z_t (S - Sigma_B0)   (mode H only)
  slow   : couplings W = Lambda_YX:
           mode H : W <- W + e_t eps_y eps_x^T         (prediction-error anti-Hebbian; tracks Thm 2 ODE)
           mode N : W <- W + e_t y x^T, Lambda_BB fixed (raw anti-Hebbian = stochastic grad of h(B)+Delta; tracks Thm 3 ODE)
           mode E : W <- W + e_t eps_y eps_x^T, Lambda_BB fixed (control: right rule, no homeostasis)
Step sizes a_t = a0(1+t/t0)^-0.6, z_t = z0(1+t/t0)^-0.7, e_t = e0(1+t/t0)^-0.8 (per unit time; times dt per step).
Deterministic comparison flows are integrated in SA time tau(t) = int_0^t e_s ds.
"""
import numpy as np, json, sys, time
from numba import njit, prange
from scipy.linalg import solve_discrete_lyapunov

nY, nB, nX = 3, 3, 3
Y = slice(0, 3); B = slice(3, 6); X = slice(6, 9)
DT = 0.01; T_WARM = 500.0; T_RUN = 1.0e5; T_REC = 100.0
A0, Z0, E0, TT0 = 0.2, 0.1, 0.005, 2000.0
RA, RZ, RE = 0.6, 0.7, 0.8   # run 1 (sensitivity) used A0=0.1, RA=0.51, RZ=0.55, RE=0.6
SEEDS = list(range(8))

def make_system(seed):
    rng = np.random.default_rng(seed)
    while True:
        A = rng.normal(0, 0.45, (9, 9))
        L = 0.5 * (A + A.T)
        L += (abs(np.linalg.eigvalsh(L).min()) + 0.6) * np.eye(9)
        L[Y, X] += rng.normal(0, 0.25, (3, 3)); L[X, Y] = L[Y, X].T   # initial leak
        if np.linalg.eigvalsh(L).min() > 0.05:
            return L

def logdet(M): return np.linalg.slogdet(M)[1]
def Pmat(L, W):
    P = np.zeros((6, 6)); P[:3, :3] = L[Y, Y]; P[3:, 3:] = L[X, X]; P[:3, 3:] = W; P[3:, :3] = W.T; return P
def gap(L, W): return 0.5 * (logdet(L[Y, Y]) + logdet(L[X, X]) - logdet(Pmat(L, W)))
def mi_YX(S):
    idx = np.r_[0:3, 6:9]; return 0.5 * (logdet(S[Y, Y]) + logdet(S[X, X]) - logdet(S[np.ix_(idx, idx)]))
def regulated_LBB(L, W, SB0):
    P = Pmat(L, W); C = np.hstack([L[B, Y], L[B, X]])
    return np.linalg.inv(SB0) + C @ np.linalg.solve(P, C.T)
def with_blocks(L, W, LBB):
    M = L.copy(); M[Y, X] = W; M[X, Y] = W.T; M[B, B] = LBB; return M

# ---------------- deterministic flows (in SA time tau) ----------------
def ode_flow(L0, mode, tau_grid, dtau=0.005):
    SB0 = np.linalg.inv(L0)[B, B]; W = L0[Y, X].copy(); LBB0 = L0[B, B].copy()
    out = []; tau = 0.0; k = 0
    for tg in tau_grid:
        while tau < tg - 1e-12:
            h = min(dtau, tg - tau)
            def f(W):
                if mode == 'N':
                    return np.linalg.inv(with_blocks(L0, W, LBB0))[Y, X]
                return np.linalg.inv(Pmat(L0, W))[:3, 3:]        # Sigma_{YX|B}
            k1 = f(W); k2 = f(W + h/2*k1); k3 = f(W + h/2*k2); k4 = f(W + h*k3)
            W = W + h/6*(k1 + 2*k2 + 2*k3 + k4); tau += h
        LBB = regulated_LBB(L0, W, SB0) if mode == 'H' else LBB0
        out.append(metrics(L0, W, LBB, SB0))
    return np.array(out)

def metrics(L0, W, LBB, SB0):
    L = with_blocks(L0, W, LBB); ev = np.linalg.eigvalsh(L).min()
    if ev <= 0: return [gap(L0, W), np.nan, np.nan, ev]
    S = np.linalg.inv(L)
    return [gap(L0, W), mi_YX(S), np.linalg.norm(S[B, B] - SB0) / np.linalg.norm(SB0), ev]

# ---------------- stochastic implementation (numba) ----------------
@njit
def run_one(L0, SB0, mode, seed, dt, t_warm, t_run, t_rec, a0, z0, e0, t0, ra, rz, re):
    np.random.seed(seed)
    L = L0.copy()
    # stationary initial draw
    Lc = np.linalg.cholesky(np.linalg.inv(L))
    z = Lc @ np.random.standard_normal(9)
    Ay = np.zeros((3, 3)); Ax = np.zeros((3, 3)); S = np.eye(3)
    nrec = int(t_run / t_rec)
    recW = np.zeros((nrec, 3, 3)); recLBB = np.zeros((nrec, 3, 3)); recS = np.zeros((nrec, 3, 3))
    n_warm = int(t_warm / dt); n_run = int(t_run / dt); per = int(t_rec / dt)
    sq = np.sqrt(2.0 * dt); diverged = 0; r = 0
    for k in range(n_warm + n_run):
        # OU Euler-Maruyama step
        z = z - dt * (L @ z) + sq * np.random.standard_normal(9)
        y = z[0:3]; b = z[3:6]; x = z[6:9]
        if np.abs(z).max() > 1e6:
            diverged = 1; break
        t = (k - n_warm) * dt if k >= n_warm else 0.0
        a = a0 * (1.0 + t / t0) ** (-ra) * dt
        ey = y - Ay @ b; ex = x - Ax @ b
        Ay += a * np.outer(ey, b); Ax += a * np.outer(ex, b)
        S += a * (np.outer(b, b) - S)
        if k >= n_warm:
            zz = z0 * (1.0 + t / t0) ** (-rz) * dt
            ee = e0 * (1.0 + t / t0) ** (-re) * dt
            if mode == 0:      # H: regulator on
                D = zz * (S - SB0)
                for i in range(3):
                    for j in range(3):
                        L[3 + i, 3 + j] += 0.5 * (D[i, j] + D[j, i])
            if mode == 1:      # N: raw anti-Hebbian
                dW = ee * np.outer(y, x)
            else:              # H, E: prediction-error anti-Hebbian
                dW = ee * np.outer(ey, ex)
            for i in range(3):
                for j in range(3):
                    L[i, 6 + j] += dW[i, j]; L[6 + j, i] += dW[i, j]
            kk = k - n_warm
            if kk % per == 0:
                recW[r] = L[0:3, 6:9]; recLBB[r] = L[3:6, 3:6]; recS[r] = S; r += 1
    return recW, recLBB, recS, diverged

@njit(parallel=True)
def run_batch(Ls, SB0s, modes, seeds, dt, t_warm, t_run, t_rec, a0, z0, e0, t0, ra, rz, re):
    n = Ls.shape[0]; nrec = int(t_run / t_rec)
    RW = np.zeros((n, nrec, 3, 3)); RL = np.zeros((n, nrec, 3, 3)); RS = np.zeros((n, nrec, 3, 3)); DV = np.zeros(n, np.int64)
    for i in prange(n):
        a, b_, c, d = run_one(Ls[i], SB0s[i], modes[i], seeds[i], dt, t_warm, t_run, t_rec, a0, z0, e0, t0, ra, rz, re)
        RW[i] = a; RL[i] = b_; RS[i] = c; DV[i] = d
    return RW, RL, RS, DV

def tau_of_t(t): return E0 * TT0 / (1 - RE) * ((1 + t / TT0) ** (1 - RE) - 1)

def em_fixed_point(L0, mode, dtau=0.05, n=2000):
    """Fixed point of the averaged slow drift under the Euler-Maruyama chain's own stationary law (O(dt) bias check)."""
    SB0 = np.linalg.inv(L0)[B, B]; W = L0[Y, X].copy(); LBB0 = L0[B, B].copy()
    for _ in range(n):
        LBB = regulated_LBB(L0, W, SB0) if mode == 'H' else LBB0
        L = with_blocks(L0, W, LBB); F = np.eye(9) - DT * L
        Sd = solve_discrete_lyapunov(F, 2 * DT * np.eye(9))
        if mode == 'N': g = Sd[Y, X]
        else: g = Sd[Y, X] - Sd[Y, B] @ np.linalg.solve(Sd[B, B], Sd[B, X])
        W = W + dtau * g
        if np.abs(g).max() < 1e-12: break
    return W

if __name__ == '__main__':
    t_start = time.time()
    modes = {'H': 0, 'N': 1, 'E': 2}
    systems = [make_system(s) for s in SEEDS]
    Ls, SB0s, md, sd, lab = [], [], [], [], []
    for s, L0 in zip(SEEDS, systems):
        SB0 = np.linalg.inv(L0)[B, B]
        for m, code in modes.items():
            Ls.append(L0); SB0s.append(SB0); md.append(code); sd.append(1000 + s); lab.append((s, m))
    RW, RL, RS, DV = run_batch(np.array(Ls), np.array(SB0s), np.array(md), np.array(sd),
                               DT, T_WARM, T_RUN, T_REC, A0, Z0, E0, TT0, RA, RZ, RE)
    t_rec = np.arange(RW.shape[1]) * T_REC; taus = tau_of_t(t_rec)
    res = {'t': t_rec.tolist(), 'tau': taus.tolist(), 'runs': [], 'params': dict(DT=DT, T_WARM=T_WARM, T_RUN=T_RUN, A0=A0, Z0=Z0, E0=E0, T0=TT0, RA=RA, RZ=RZ, RE=RE, seeds=SEEDS, noise_seeds=[1000+s for s in SEEDS])}
    for i, (s, m) in enumerate(lab):
        L0 = systems[s]; SB0 = SB0s[i]
        sde = np.array([metrics(L0, RW[i, k], RL[i, k], SB0) for k in range(len(t_rec))])
        Sdev_emp = [float(np.linalg.norm(RS[i, k] - SB0) / np.linalg.norm(SB0)) for k in range(len(t_rec))]
        ode = ode_flow(L0, 'H' if m == 'H' else ('N' if m == 'N' else 'E'), taus)
        # E-mode ODE: W follows Thm 2 flow but Lambda_BB fixed -> metrics with LBB0
        if m == 'E':
            ode = ode_flow_E = ode
        res['runs'].append(dict(seed=s, mode=m, diverged=int(DV[i]), sde=sde.tolist(), ode=ode.tolist(), Sdev_emp=Sdev_emp,
                                W_final=RW[i, -1].tolist(), W0=L0[Y, X].tolist()))
    # exact-blanket reference I0 (Thm 2(iv)): I(Y;X) at W=0 with regulated Lambda_BB
    ref = []
    for s, L0 in zip(SEEDS, systems):
        SB0 = np.linalg.inv(L0)[B, B]; Z = np.zeros((3, 3))
        Lr = with_blocks(L0, Z, regulated_LBB(L0, Z, SB0)); Iref = mi_YX(np.linalg.inv(Lr))
        Wem_H = em_fixed_point(L0, 'H'); Wem_N = em_fixed_point(L0, 'N')
        ref.append(dict(seed=s, I_circ=Iref, gap0=gap(L0, L0[Y, X]), I_init=mi_YX(np.linalg.inv(L0)),
                        lam_min0=float(np.linalg.eigvalsh(L0).min()),
                        SB0_eigs=np.linalg.eigvalsh(SB0).tolist(),
                        gap_EMfix_H=gap(L0, Wem_H), gap_EMfix_N=gap(L0, Wem_N)))
    res['ref'] = ref
    res['wall_seconds'] = time.time() - t_start
    json.dump(res, open('implementable_tightening_results.json', 'w'))
    np.savez_compressed('implementable_tightening_records.npz', W=RW, LBB=RL, S=RS, t=t_rec, tau=taus, seeds=np.array([l[0] for l in lab]), modes=np.array([l[1] for l in lab]))
    print('done', res['wall_seconds'], 'diverged:', DV.tolist())

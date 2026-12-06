"""
Simulation 5 protocol (pavilion in random weather): option hooks around the model code/sim5_pavilion.py.

The model is code/sim5_pavilion.py of this repository, imported as `th`.
What this file adds (analysis hooks around the model):
  * run_main(): a verbatim copy of th.run() with option hooks only:
      moves=("p","s") | ("s",) shields-only | ("p",) ports-only
      rho_p, rho_s      screening factors (sensitivity study)
      perception="infer" | "oracle_src" (BEO, identical to th.run oracle_perception=True)
                 | "oracle_inflow" (BEI, Appendix B) | "oracle_inflow_cl" (BEI variant, see below)
      cl_gap_every      closed-loop weather-induced gap (discrete Lyapunov equation)
    With all hooks at their defaults run_main reproduces th.run bit for bit (checked in verify()).
  * closed_loop_gap(): stationary covariance of (temperatures, filter estimate) under the LQG loop.
  * BEI inflow oracle: each active source drives a noiseless copy of the lattice (current shields,
    no heaters); its net inflow into the ring, divided by the steady-state ring inflow of a unit
    source adjacent to the ring (no shields), replaces the inferred amplitude and is assigned to the
    source's nearest ring cell (as BEO does with the true amplitude).  Variant "oracle_inflow_cl":
    the copy also contains the agent's current LQR heaters with full-state feedback.
  * local search for an optimised fixed layout, the tau x kappa sweep, the sensitivity runs and
    the Occam study are in the driver sim5_driver.py.
"""
import os, sys
import numpy as np
from scipy.linalg import solve_discrete_lyapunov
sys.path.insert(0, os.environ.get("ETB_CODE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))  # code/
import sim5_pavilion as th
from sim5_pavilion import N, DT, SIG_BG, I_CELLS, RING, RING_SET, OUT_CELLS, OUT_SET, NEIGH, KCOND, C_INS

LAY = th.layout_candidates()[2]          # best fixed layout, as in sim5_run.py
T_MAIN = 6000

def world(seed, life, T=T_MAIN):
    rng = np.random.default_rng(10_000 + seed)
    srcs = th.make_sources(T, rate=1 / 300, life=life, rng=rng)
    return srcs, th.source_field(srcs, T)

# ------------------------------------------------------------------ closed-loop gap
def _gap_from_cov(S, ports):
    B = sorted(ports)
    X = sorted(set(I_CELLS) | (RING_SET - set(ports)))
    Y = OUT_CELLS
    def ld(ix): return np.linalg.slogdet(S[np.ix_(ix, ix)])[1]
    return 0.5 * (ld(Y + B) + ld(X + B) - ld(B) - ld(Y + B + X))

_CLB = {}
def closed_loop_gap(ctrl, ports, shields, active_src, extra_var=4.0):
    """weather-induced I(Y;X|B) of the temperatures under the stationary law of the closed LQG loop
    z=(T, xhat):  T' = A T - B F xhat + w,  xhat' = K H A T + ((I-KH)A - B F) xhat + K H w + K v,
    w ~ N(0, DT*Qn) with the same source convention as th.gap_diagnostic, v ~ N(0, 0.01^2)."""
    if not active_src: return 0.0
    A, Bm, H, K, F = ctrl["A"], ctrl["B"], ctrl["H"], ctrl["K"], ctrl["F"]
    KH = K @ H
    M = np.block([[A, -Bm @ F], [KH @ A, (np.eye(N) - KH) @ A - Bm @ F]])
    G1 = np.vstack([np.eye(N), KH]); G2 = np.vstack([np.zeros((N, K.shape[1])), K])
    Rv = np.eye(K.shape[1]) * 0.01 ** 2
    def gap(Qn):
        Q = G1 @ (DT * Qn) @ G1.T + G2 @ Rv @ G2.T
        S = solve_discrete_lyapunov(M, Q)
        return _gap_from_cov(S[:N, :N], ports)
    key = (tuple(sorted(ports)), tuple(sorted(shields)), id(ctrl))
    if key not in _CLB:
        if len(_CLB) > 20: _CLB.clear()
        _CLB[key] = gap(np.eye(N) * SIG_BG ** 2)
    Qn = np.eye(N) * SIG_BG ** 2
    for (c, a) in active_src: Qn[c, c] += extra_var * a ** 2 / 9.0
    return gap(Qn) - _CLB[key]

# ------------------------------------------------------------------ BEI inflow oracle
_EI = np.array([i for i in RING for j in NEIGH[i] if j in OUT_SET])
_EJ = np.array([j for i in RING for j in NEIGH[i] if j in OUT_SET])
def _edge_cond(shields):
    sh = set(shields)
    return np.array([KCOND * (C_INS if i in sh else 1.0) for i in _EI])
def ring_inflow(Tc, cond):
    return float(np.sum(cond * (Tc[_EJ] - Tc[_EI])))
def _unit_inflow():
    L0 = th.conduction_matrix([])
    e = np.zeros(N); e[th.idx(2, 5)] = 1.0          # exterior cell adjacent to ring cell (3,5)
    Tss = np.linalg.solve(-L0, e)
    return ring_inflow(Tss, _edge_cond([]))
UNIT_INFLOW = _unit_inflow()

# ------------------------------------------------------------------ run one agent
def run_main(kind, sources_on, T, layout, rng, kappa=2.0, H_str=400.0, beta_val=0.0045,
           window=50, forget=0.7, tau2=4.0, ring_only=False, gap_every=0, omega_size=None,
           max_leaks=4, decay=0.85, track_delay=False, srcs=None, oracle_perception=False, adapt_H=True,
           # ---- added hooks (defaults reproduce th.run)
           moves=("p", "s"), rho_p=None, rho_s=None, perception="infer", cl_gap_every=0):
    RHO_P = th.RHO_P if rho_p is None else rho_p
    RHO_S = th.RHO_S if rho_s is None else rho_s
    if oracle_perception: perception = "oracle_src"
    EXPK, NEAR_RING = th.EXPK, th.NEAR_RING
    ports, shields = list(layout[0]), list(layout[1])
    kp, ms = len(ports), len(shields)
    qn = np.full(len(OUT_CELLS), 0.05)
    ctrl = th.lqg(ports, shields, qn)
    Ttrue = np.zeros(N); xhat = np.zeros(N)
    cost = 0.0; ctrl_e = 0.0; moves_n = 0; viab = 0
    cand = list(RING) if ring_only else (OUT_CELLS + RING)
    nOm = len(cand) if omega_size is None else omega_size
    logprior_odds = np.log(2.0 / nOm)
    near = th.CAND_NEAR[tuple(cand)]
    def refresh(ctrl):
        sig = th.signatures(ctrl)[:, cand]
        Ws = ctrl["Sinv"] @ sig
        cvec = np.einsum("oc,oc->c", sig, Ws)
        return sig, Ws, cvec
    sig, Ws, cvec = refresh(ctrl)
    esum = np.zeros(len(ctrl["obs"])); cnt = 0
    eacc = np.zeros_like(esum); nacc = 0.0
    pw_bar = np.zeros(len(RING)); effort = np.zeros(kp)
    run_len = np.zeros(len(RING)); ep_sum = H_str / window; ep_n = 1.0
    gaps = []; cl_gaps = []; detections = []
    Lphys = {}
    def phys(sh):
        k = tuple(sorted(sh))
        if k not in Lphys: Lphys[k] = np.eye(N) + DT * th.conduction_matrix(sh)
        return Lphys[k]
    Aphys = phys(shields)
    bei = perception in ("oracle_inflow", "oracle_inflow_cl")
    if bei:
        starts = {}
        for si, (t0, t1, c, a) in enumerate(srcs): starts.setdefault(t0, []).append(si)
        copies = {}; cond = _edge_cond(shields)
    for t in range(T):
        u = -ctrl["F"] @ xhat
        ctrl_e += float(u @ u); effort += u ** 2
        inp = np.zeros(N)
        for (c, a) in sources_on[t]: inp[c] += a
        for k, p in enumerate(ports): inp[p] += u[k]
        Ttrue = Aphys @ Ttrue + DT * inp + SIG_BG * np.sqrt(DT) * rng.normal(size=N)
        if bei:   # noiseless per-source copies (no rng use)
            for si in starts.get(t, []): copies[si] = np.zeros(N)
            for si in list(copies):
                t0, t1, c, a = srcs[si]
                if t >= t1: del copies[si]; continue
                Tc = copies[si]; ic = np.zeros(N); ic[c] = a
                if perception == "oracle_inflow_cl":
                    uc = -ctrl["F"] @ Tc
                    for k, p in enumerate(ports): ic[p] += uc[k]
                copies[si] = Aphys @ Tc + DT * ic
        y = Ttrue[ctrl["obs"]] + 0.01 * rng.normal(size=len(ctrl["obs"]))
        xpred = ctrl["A"] @ xhat + ctrl["B"] @ u
        e = y - ctrl["H"] @ xpred
        xhat = xpred + ctrl["K"] @ e
        dev = Ttrue[I_CELLS]
        cost += float(np.mean(dev ** 2)); viab += float(abs(dev.mean()) < 0.3)
        if kind in ("PA", "BE"):
            esum += ctrl["Sinv"] @ e; cnt += 1
            if cnt == window:
                eacc = forget * eacc + esum; nacc = forget * nacc + cnt
                r = eacc.copy(); chosen = []; pw = np.zeros(len(RING))
                for _ in range(max_leaks):
                    z = sig.T @ r
                    nc = nacc * cvec
                    logbf = -0.5 * np.log1p(tau2 * nc) + 0.5 * (z ** 2 / nc) * (tau2 * nc / (1 + tau2 * nc))
                    if chosen: logbf[chosen] = -np.inf
                    j = int(np.argmax(logbf))
                    if logbf[j] + logprior_odds <= 0: break
                    d = z[j] / nc[j]
                    chosen.append(j); pw[near[j]] += d ** 2
                    r = r - nacc * Ws[:, j] * d
                if perception == "oracle_src":
                    pw = np.zeros(len(RING))
                    for (c_, a_) in sources_on[t]: pw[NEAR_RING[c_]] += a_ ** 2
                elif bei:
                    pw = np.zeros(len(RING))
                    for si, Tc in copies.items():
                        pw[NEAR_RING[srcs[si][2]]] += (ring_inflow(Tc, cond) / UNIT_INFLOW) ** 2
                if track_delay:
                    detections.append((t, [cand[j] for j in chosen]))
                eff = effort / cnt; effort[:] = 0
                pw_bar = np.maximum(pw, decay * pw_bar)
                active = pw > 1.0
                ended = (~active) & (run_len > 0)
                ep_sum += run_len[ended].sum(); ep_n += ended.sum()
                run_len = np.where(active, run_len + 1, 0)
                if adapt_H:
                    H_str = window * ep_sum / ep_n
                if kind == "PA":
                    top = {i for i in np.argsort(-pw_bar)[:3] if pw_bar[i] > 1.0}
                    qn_new = np.array([2.0 if NEAR_RING[o] in top else 0.05 for o in OUT_CELLS])
                    if not np.allclose(qn_new, qn):
                        qn = qn_new; ctrl = th.lqg(ports, shields, qn); sig, Ws, cvec = refresh(ctrl)
                        eacc[:] = 0; nacc = 0.0
                if kind == "BE":
                    infl = np.zeros(len(RING))
                    for rr in range(len(RING)):
                        infl[rr] = np.sum(pw_bar * EXPK[rr])
                    def E_of(P_, S_):
                        rho = np.ones(len(RING))
                        for c in P_: rho[RING.index(c)] *= RHO_P
                        for c in S_: rho[RING.index(c)] *= RHO_S
                        return float(np.sum(infl * rho))
                    nmove = 0
                    for _step in range(3):
                        Ecur = E_of(ports, shields); best = None
                        occupied = set(ports) | set(shields)
                        free = [cc for cc in RING if cc not in occupied]
                        for which in ("p", "s"):
                            if which not in moves: continue
                            lst = ports if which == "p" else shields
                            for i_old, old in enumerate(lst):
                                for tgt in free:
                                    P_ = list(ports); S_ = list(shields)
                                    if which == "p": P_[i_old] = tgt
                                    else: S_[i_old] = tgt
                                    g_ = H_str * beta_val * (Ecur - E_of(P_, S_)) - kappa
                                    if g_ > 0 and (best is None or g_ > best[0]):
                                        best = (g_, P_, S_)
                        if best is None: break
                        ports, shields = best[1], best[2]; nmove += 1
                    if nmove:
                        moves_n += nmove
                        ctrl = th.lqg(ports, shields, qn); Aphys = phys(shields); sig, Ws, cvec = refresh(ctrl)
                        eacc[:] = 0; nacc = 0.0; effort = np.zeros(kp)
                        if bei: cond = _edge_cond(shields)
                esum[:] = 0; cnt = 0
        if gap_every and t % gap_every == 0:
            gaps.append(th.gap_diagnostic(ports, shields, sources_on[t]))
        if cl_gap_every and t % cl_gap_every == 0:
            cl_gaps.append(closed_loop_gap(ctrl, ports, shields, sources_on[t]))
    return dict(cost=cost / T, ctrl=ctrl_e / T, moves=moves_n, viab=viab / T,
                gaps=gaps, cl_gaps=cl_gaps, ports=ports, shields=shields, detections=detections)

def verify(seeds=(0, 1), T=6000):
    """run_main with default hooks vs th.run: max abs differences."""
    out = {}
    for s in seeds:
        srcs, on = world(s, 1000, T)
        for k in ("FB", "PA", "BE"):
            for oracle in ([False, True] if k == "BE" else [False]):
                a = th.run(k, on, T, LAY, np.random.default_rng(s), kappa=2.0, gap_every=250, oracle_perception=oracle)
                b = run_main(k, on, T, LAY, np.random.default_rng(s), kappa=2.0, gap_every=250, oracle_perception=oracle)
                out[f"{k}{'O' if oracle else ''}_s{s}"] = dict(
                    d_cost=abs(a["cost"] - b["cost"]), d_ctrl=abs(a["ctrl"] - b["ctrl"]),
                    d_moves=abs(a["moves"] - b["moves"]), d_gap=float(np.max(np.abs(np.array(a["gaps"]) - np.array(b["gaps"])))),
                    same_layout=(a["ports"] == b["ports"] and a["shields"] == b["shields"]))
    return out

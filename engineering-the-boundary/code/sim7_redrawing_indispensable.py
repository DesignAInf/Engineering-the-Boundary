"""Simulation 6 of the paper (scripts keep the prefix sim7_): when redrawing is indispensable.

A closed detection-inversion-verification loop in a linear-Gaussian world in which
tightening (moving a shield) and redrawing (moving sensor ports, including recruiting
a leaking site into the boundary) are functionally distinct and complementary.

World (per step i.i.d.):  eta ~ N(0,1);  y_m = a_m eta + n_m, n_m ~ N(0,1), m = 0..M-1;
interior x = 0.5 * sum_{s in S} y_s + lam_eff * y_l + sd_x * n_x,
S = agent's two sensor ports (its sensory boundary B = y_S), l = leak site,
lam_eff = SH*LAM if the shield sits on l and the leak is shieldable, else LAM.
True per-step cost (nats) = -I(eta; y_S) + G(S, shield),  G = I(Y; X | B) exact,
plus C nats per port or shield move.

Strategies on the same world and noise: FB (fixed), TO (tightening only: shield),
RO (redrawing only: ports), BE (both; tries the shield first, verifies, falls back).

Run from code/sim6/:  python ../sim7_redrawing_indispensable.py   (writes sim7_results.json, sim7_runs.csv,
       sim7_grid.csv, sim7_timeline.json in the current directory; Simulation 6 files keep the prefix sim7_).
Figure: python code/figures/fig_sim6_loop.py  -> code/sim6/fig_sim6_loop.pdf/.png
"""
import os
import json, itertools, sys
import numpy as np
from multiprocessing import Pool
from scipy.stats import wilcoxon, t as tdist

# ---------------- parameters ----------------
M = 12          # peripheral sites
LAM = 0.6       # leak coupling
SH = 0.1        # shield factor (lam_eff = SH*LAM when the shield works)
SDX = 0.5       # interior noise s.d.
C = 1.0         # move cost (nats per port or shield move)
L = 300         # regime length (steps)
NREG = 20       # regimes per run
T = L * NREG    # steps per run
W = 40          # structural-perception window (steps)
H = 150         # anticipated tenure of a configuration (steps)
TAU = 0.05      # verification threshold on held-out predictive gap (nats/sample)
DINFO = 0.25    # verification tolerance on the information about eta (nats)
PHI = 0.7       # forgetting factor per window for structural statistics
NRUNS = 50      # runs per condition (main)
NGRID = 20      # runs per cell (phase diagram)
SEED = 7
STRATS = ["FB", "TO", "RO", "BE"]
def gthr(n):
    """leak detection threshold per sample: BIC penalty + prior log-odds over M-2 sites + ln 20"""
    return (0.5 * np.log(n) + np.log(M - 2) + np.log(20.0)) / n
GTHR = gthr(W)


def true_info(S, a):
    return 0.5 * np.log(1.0 + sum(a[s] ** 2 for s in S))


def true_gap(S, z, leak, shieldable):
    if leak in S:
        return 0.0
    lam = LAM * (SH if (z == leak and shieldable) else 1.0)
    return 0.5 * np.log(1.0 + lam ** 2 / SDX ** 2)   # Var(y_l | y_S) = 1 (l non-informative)


# ---------------- world ----------------
def make_world(rng, drift_q, p_sh):
    regs = []
    pair = tuple(sorted(rng.choice(M, 2, replace=False)))
    for r in range(NREG):
        if r > 0 and rng.random() < drift_q:
            while True:
                new = tuple(sorted(rng.choice(M, 2, replace=False)))
                if new != pair:
                    pair = new; break
        non = [m for m in range(M) if m not in pair]
        leak = int(rng.choice(non))
        shieldable = bool(rng.random() < p_sh)
        regs.append((pair, leak, shieldable))
    A = np.zeros((T, M)); leak_t = np.zeros(T, int); sh_t = np.zeros(T, bool)
    for r, (pair, leak, sh) in enumerate(regs):
        A[r * L:(r + 1) * L, list(pair)] = 1.0
        leak_t[r * L:(r + 1) * L] = leak; sh_t[r * L:(r + 1) * L] = sh
    eta = rng.standard_normal(T)
    Y = A * eta[:, None] + rng.standard_normal((T, M))
    nx = rng.standard_normal(T)
    return dict(regs=regs, A=A, leak=leak_t, sh=sh_t, Y=Y, nx=nx)


# ---------------- structural perception ----------------
def loadings2(Yw):
    """one-factor fit with known unit noise: top eigenpair of Cov - I"""
    Cw = np.cov(Yw.T) - np.eye(M)
    ev, V = np.linalg.eigh(Cw)
    return max(ev[-1], 0.0) * V[:, -1] ** 2


def loadings2_cov(Cy):
    ev, V = np.linalg.eigh(Cy - np.eye(M))
    return max(ev[-1], 0.0) * V[:, -1] ** 2


def leak_scan_cov(Cz, S):
    """partial correlation of x (index M) with each non-sensor site given the sensors,
    from a joint covariance of (y_0..y_{M-1}, x)"""
    S = list(S); best = (-1, 0.0, 0.0, 1.0, 1.0)
    for m in range(M):
        if m in S:
            continue
        idx = [M, m]; Sab = Cz[np.ix_(idx, S)]; Sbb = Cz[np.ix_(S, S)]
        Cc = Cz[np.ix_(idx, idx)] - Sab @ np.linalg.solve(Sbb, Sab.T)
        rho2 = Cc[0, 1] ** 2 / (Cc[0, 0] * Cc[1, 1])
        g = -0.5 * np.log(max(1 - rho2, 1e-9))
        if g > best[1]:
            lam = Cc[0, 1] / Cc[1, 1]
            best = (m, g, lam, Cc[0, 0] - Cc[0, 1] ** 2 / Cc[1, 1], Cc[1, 1])
    return best


PAIRS = list(itertools.combinations(range(M), 2))


def pair_posterior(Cy, n):
    """posterior over the informative pair P under y ~ N(0, I + 1_P 1_P^T), flat prior:
    log-lik(P) = const + (n/6)(C_ii + C_jj + 2 C_ij)"""
    sc = np.array([(n / 6.0) * (Cy[i, i] + Cy[j, j] + 2 * Cy[i, j]) for i, j in PAIRS])
    sc -= sc.max(); q = np.exp(sc); return q / q.sum()


def exp_info(S, q):
    """expected I(eta; y_S) under the pair posterior"""
    S = set(S)
    return float(sum(qi * 0.5 * np.log(1 + len(S & set(P))) for qi, P in zip(q, PAIRS)))


class EWStats:
    """exponentially forgotten first and second moments (forgetting PHI per window)"""
    def __init__(self, d):
        self.n = 0.0; self.s = np.zeros(d); self.ss = np.zeros((d, d))
    def add(self, Z):
        self.n = PHI * self.n + len(Z); self.s = PHI * self.s + Z.sum(0); self.ss = PHI * self.ss + Z.T @ Z
    def cov(self):
        mu = self.s / self.n
        return self.ss / self.n - np.outer(mu, mu)


def resid(x, Z):
    Z1 = np.column_stack([np.ones(len(x)), Z]) if Z.size else np.ones((len(x), 1))
    beta, *_ = np.linalg.lstsq(Z1, x, rcond=None)
    return x - Z1 @ beta


def leak_scan(Yw, xw, S):
    """partial correlation of x with each non-sensor site given the sensors"""
    rx = resid(xw, Yw[:, list(S)])
    best = (-1, 0.0, 0.0, 1.0, 1.0)
    for m in range(M):
        if m in S:
            continue
        rm = resid(Yw[:, m], Yw[:, list(S)])
        rho = np.dot(rx, rm) / np.sqrt(np.dot(rx, rx) * np.dot(rm, rm) + 1e-12)
        g = -0.5 * np.log(max(1 - rho ** 2, 1e-9))
        if g > best[1]:
            lam = np.dot(rx, rm) / np.dot(rm, rm)
            s2 = np.var(rx - lam * rm); vl = np.var(rm)
            best = (m, g, lam, s2, vl)
    return best


def heldout_gap(Yw, xw, S, K=4):
    """K-fold cross-validated predictive gain (nats/sample) of x from boundary + one exterior
    site (selected on the training folds) over boundary only: a held-out estimate of
    I(Y; X | B) under a Gaussian predictive, 0.5 ln(PRESS_B / PRESS_{B+site})"""
    n = len(xw); folds = np.array_split(np.arange(n), K); e0 = e1 = 0.0
    for te in folds:
        tr = np.setdiff1d(np.arange(n), te)
        m, *_ = leak_scan(Yw[tr], xw[tr], S)
        errs = []
        for cols in (list(S), list(S) + ([m] if m >= 0 else [])):
            Z = np.column_stack([np.ones(len(tr)), Yw[tr][:, cols]])
            b, *_ = np.linalg.lstsq(Z, xw[tr], rcond=None)
            Zt = np.column_stack([np.ones(len(te)), Yw[te][:, cols]])
            errs.append(np.sum((xw[te] - Zt @ b) ** 2))
        e0 += errs[0]; e1 += errs[1]
    return float(0.5 * np.log(e0 / e1))


# ---------------- agent ----------------
class Agent:
    def __init__(self, kind, S0):
        self.kind = kind; self.S = tuple(sorted(S0)); self.z = -1
        self.leak = None            # belief: dict(site, gun, gsh, status) status in {'unknown','ok','fail'}
        self.a, self.b = 1.0, 1.0   # Beta belief that a leak is shieldable
        self.pending = None
        self.moves = 0; self.nver = 0; self.nver_ok = 0; self.nfallback = 0
        self.nshield_try = 0; self.nshield_fail = 0
        self.log = []
        self.sy = EWStats(M)
        self.vstat = dict(shield_n=0, shield_ok=0, port_n=0, port_ok=0, port_fail_screen=0, port_fail_info=0)

    # estimated per-step cost of a configuration
    def chat(self, S, z, a2, shield_outcome=None):
        info = exp_info(S, a2)
        lk = self.leak
        if lk is None or lk["site"] in S:
            g = 0.0
        elif z == lk["site"]:
            st = shield_outcome or lk["status"]
            g = lk["gsh"] if st == "ok" else lk["gun"]
        else:
            g = lk["gun"]
        return -info + g

    def options(self, a2):
        marg = np.zeros(M)
        for qi, (i, j) in zip(a2, PAIRS):
            marg[i] += qi; marg[j] += qi
        K = set(np.argsort(marg)[-3:].tolist()) | set(self.S)
        if self.leak is not None:
            K.add(self.leak["site"])
        if self.kind in ("RO", "BE"):
            Ss = [tuple(sorted(p)) for p in itertools.combinations(sorted(K), 2)]
        else:
            Ss = [self.S]
        zs = [self.z]
        if self.kind in ("TO", "BE") and self.leak is not None and self.leak["status"] != "fail":
            zs.append(self.leak["site"])
        return Ss, sorted(set(zs))

    def plan(self, a2):
        Ss, zs = self.options(a2)
        pi = self.a / (self.a + self.b)
        best = None
        for S in Ss:
            for z in zs:
                mv = len(set(S) - set(self.S)) + (z != self.z)
                lk = self.leak
                uncertain = (lk is not None and z == lk["site"] and lk["site"] not in S
                             and lk["status"] == "unknown")
                if uncertain:
                    ok = self.chat(S, z, a2, "ok") * H
                    fb = min(self.chat(S2, z, a2, "fail") * (H - W) + C * len(set(S2) - set(S))
                             for S2 in Ss)
                    val = pi * ok + (1 - pi) * (self.chat(S, z, a2, "fail") * W + fb)
                else:
                    val = self.chat(S, z, a2) * H
                tot = val + C * mv
                if best is None or tot < best[0] - 1e-9:
                    best = (tot, S, z, mv)
        return best

    def update_leak(self, Yw, xw):
        """leak scan on the current window only (the law of x changes with every move and regime)"""
        m, g, lam, s2, vl = leak_scan_cov(np.cov(np.column_stack([Yw, xw]).T), self.S)
        if m >= 0 and g > gthr(len(xw)):
            if self.z == m:   # leak persists under the shield: shield fails on this site
                if self.leak is None or self.leak["site"] != m or self.leak["status"] != "fail":
                    self.leak = dict(site=m, gun=g, gsh=g, status="fail")
                else:
                    self.leak["gun"] = g
            elif self.leak is not None and self.leak["site"] == m:
                st = self.leak["status"]
                gsh = 0.5 * np.log(1 + (SH * lam) ** 2 * vl / s2)
                self.leak.update(gun=g, gsh=gsh if st != "fail" else g)
            else:
                gsh = 0.5 * np.log(1 + (SH * lam) ** 2 * vl / s2)
                self.leak = dict(site=m, gun=g, gsh=gsh, status="unknown")
        else:
            lk = self.leak
            if lk is not None and lk["site"] not in self.S and not (self.z == lk["site"] and lk["status"] == "ok"):
                if self.z == lk["site"] and lk["status"] == "unknown":
                    pass   # verification handles it
                else:
                    self.leak = None   # leak no longer seen where it was: belief cleared

    def verify(self, Yw, xw, a2):
        p = self.pending; self.pending = None
        gho = heldout_gap(Yw, xw, self.S)
        info = 0.5 * np.log(max(np.linalg.det(np.atleast_2d(np.cov(Yw[:, list(self.S)].T))), 1e-9))
        ok_screen = gho < TAU
        ok_info = info >= p["info_pred"] - DINFO
        res = dict(gho=gho, info=info, ok_screen=bool(ok_screen), ok_info=bool(ok_info))
        if p["shield_try"]:
            lk = self.leak
            if ok_screen:
                self.a += 1
                if lk is not None: lk["status"] = "ok"
            else:
                self.b += 1; self.nshield_fail += 1
                if lk is not None and lk["site"] == p["shield_site"]:
                    lk["status"] = "fail"; lk["gsh"] = lk["gun"]
                else:
                    self.leak = dict(site=p["shield_site"], gun=max(gho, GTHR), gsh=max(gho, GTHR), status="fail")
                res["shield_failed"] = True
        self.nver += 1; verified = bool(ok_screen and ok_info); self.nver_ok += verified
        vs = self.vstat
        if p["shield_try"]:
            vs["shield_n"] += 1; vs["shield_ok"] += int(ok_screen)
        else:
            vs["port_n"] += 1; vs["port_ok"] += int(verified)
            vs["port_fail_screen"] += int(not ok_screen); vs["port_fail_info"] += int(not ok_info)
        res["verified"] = verified
        return res

    def step_window(self, Yw, xw, w):
        ev = dict(w=w)
        if self.kind == "FB":
            return ev
        self.sy.add(Yw)
        a2 = pair_posterior(self.sy.cov(), self.sy.n)   # structural belief over informative pairs
        if self.pending is not None:
            ev["verify"] = self.verify(Yw, xw, a2)
        self.update_leak(Yw, xw)
        tot, S, z, mv = self.plan(a2)
        if mv > 0:
            shield_try = (z != self.z and self.leak is not None and z == self.leak["site"]
                          and self.leak["status"] == "unknown")
            recruit = self.leak is not None and self.leak["site"] in S and self.leak["site"] not in self.S
            if recruit and self.leak["status"] == "fail":
                self.nfallback += 1; ev["fallback"] = True
            if shield_try:
                self.nshield_try += 1
            ev["move"] = dict(S=list(map(int, S)), z=int(z), ports=int(len(set(S) - set(self.S))),
                              shield=int(z != self.z), recruit=bool(recruit), shield_try=bool(shield_try))
            self.moves += mv
            self.pending = dict(info_pred=exp_info(S, a2),
                                shield_try=shield_try, shield_site=int(z))
            self.S, self.z = S, z
        return ev


def run_agent(world, kind, keep_log=False):
    Y, nx, leak_t, sh_t, A = world["Y"], world["nx"], world["leak"], world["sh"], world["A"]
    S0 = world["regs"][0][0]
    ag = Agent(kind, S0)
    cost = np.zeros(T); gap = np.zeros(T); info = np.zeros(T)
    timeline = []
    for w in range(T // W):
        sl = slice(w * W, (w + 1) * W)
        S, z = ag.S, ag.z
        shielded = (leak_t[sl] == z) & sh_t[sl]
        lam_eff = LAM * np.where(shielded, SH, 1.0)
        Yw = Y[sl]
        xw = 0.5 * Yw[:, list(S)].sum(1) + lam_eff * Yw[np.arange(W), leak_t[sl]] + SDX * nx[sl]
        inS = np.isin(leak_t[sl], S)
        g = np.where(inS, 0.0, 0.5 * np.log(1 + lam_eff ** 2 / SDX ** 2))
        inf = 0.5 * np.log(1 + (A[sl][:, list(S)] ** 2).sum(1))
        gap[sl] = g; info[sl] = inf; cost[sl] = -inf + g
        ev = ag.step_window(Yw, xw, w)
        if keep_log:
            ev.update(S=list(map(int, S)), z=int(z), cost=float(cost[sl].mean()),
                      gap=float(g.mean()), info=float(inf.mean()))
            timeline.append(ev)
    net = (cost.sum() + C * ag.moves) / T
    out = dict(net=net, gap=gap.mean(), info=info.mean(), moves=ag.moves, nver=ag.nver,
               nver_ok=ag.nver_ok, nfallback=ag.nfallback, nshield_try=ag.nshield_try,
               nshield_fail=ag.nshield_fail, **ag.vstat)
    if keep_log:
        out["timeline"] = timeline
    return out


def oracle_cost(world):
    """per-step lower bound: best feasible configuration in each regime, no move costs"""
    c = 0.0
    for pair, leak, sh in world["regs"]:
        a = np.isin(np.arange(M), pair).astype(float)
        best = min(-true_info(S, a) + true_gap(S, z, leak, sh)
                   for S in itertools.combinations(range(M), 2) for z in [-1, leak])
        c += best * L
    return c / T


def one_run(args):
    cond, drift_q, p_sh, seed, strats = args
    rng = np.random.default_rng(seed)
    world = make_world(rng, drift_q, p_sh)
    res = {k: run_agent(world, k) for k in strats}
    return cond, drift_q, p_sh, seed, res, oracle_cost(world)


def ci95(d):
    d = np.asarray(d); n = len(d)
    h = tdist.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
    return float(d.mean()), float(d.mean() - h), float(d.mean() + h)


def main():
    conds = [(f"{'drifting' if q else 'static'}, p_sh={p}", q, p)
             for q in (0.0, 1.0) for p in (0.0, 0.5, 1.0)]
    jobs = [(name, q, p, SEED * 100000 + ci * 1000 + r, STRATS)
            for ci, (name, q, p) in enumerate(conds) for r in range(NRUNS)]
    grid_q = [0.0, 0.25, 0.5, 0.75, 1.0]; grid_p = [0.0, 0.25, 0.5, 0.75, 1.0]
    gjobs = [("grid", q, p, SEED * 1000000 + 7000 + iq * 100 + ip * 20 + r, ["TO", "RO", "BE"])
             for iq, q in enumerate(grid_q) for ip, p in enumerate(grid_p) for r in range(NGRID)]
    with Pool(int(os.environ.get("ETB_WORKERS", "3"))) as pool:
        main_res = pool.map(one_run, jobs)
        grid_res = pool.map(one_run, gjobs)

    # ---- main table ----
    rows = []; summary = {}
    for name, q, p in conds:
        R = [r for r in main_res if r[0] == name]
        net = {k: np.array([r[4][k]["net"] for r in R]) for k in STRATS}
        orc = np.array([r[5] for r in R])
        d = {}
        for k in STRATS:
            d[k] = dict(mean=ci95(net[k]), gap=float(np.mean([r[4][k]["gap"] for r in R])),
                        info=float(np.mean([r[4][k]["info"] for r in R])),
                        moves=float(np.mean([r[4][k]["moves"] for r in R])),
                        ver_frac=float(np.sum([r[4][k]["nver_ok"] for r in R]) / max(1, np.sum([r[4][k]["nver"] for r in R]))),
                        nver=float(np.mean([r[4][k]["nver"] for r in R])),
                        fallbacks=float(np.mean([r[4][k]["nfallback"] for r in R])),
                        shield_try=float(np.mean([r[4][k]["nshield_try"] for r in R])),
                        shield_fail=float(np.mean([r[4][k]["nshield_fail"] for r in R])),
                        vstat={f: int(np.sum([r[4][k][f] for r in R])) for f in
                               ("shield_n", "shield_ok", "port_n", "port_ok", "port_fail_screen", "port_fail_info")})
        pairs = {}
        for a_, b_ in [("RO", "TO"), ("BE", "TO"), ("BE", "RO"), ("TO", "FB"), ("RO", "FB"), ("BE", "FB")]:
            diff = net[a_] - net[b_]
            pv = float(wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
            pairs[f"{a_}-{b_}"] = dict(ci=ci95(diff), p=pv)
        summary[name] = dict(drift_q=q, p_sh=p, strat=d, pairs=pairs, oracle=ci95(orc))
        for r in R:
            for k in STRATS:
                rows.append([name, r[3], k] + [r[4][k][f] for f in ("net", "gap", "info", "moves", "nver", "nver_ok", "nfallback")])
    with open("sim7_runs.csv", "w") as f:
        f.write("condition,seed,strategy,net,gap,info,moves,nver,nver_ok,nfallback\n")
        for row in rows:
            f.write(f'"{row[0]}",' + ",".join(str(v) for v in row[1:]) + "\n")

    # ---- phase diagram ----
    grid = {}
    with open("sim7_grid.csv", "w") as f:
        f.write("drift_q,p_sh,seed,TO,RO,BE\n")
        for q in grid_q:
            for p in grid_p:
                R = [r for r in grid_res if r[1] == q and r[2] == p]
                net = {k: np.array([r[4][k]["net"] for r in R]) for k in ["TO", "RO", "BE"]}
                for r in R:
                    f.write(f"{q},{p},{r[3]},{r[4]['TO']['net']},{r[4]['RO']['net']},{r[4]['BE']['net']}\n")
                dRT = net["RO"] - net["TO"]
                best_single = np.minimum(net["RO"], net["TO"])
                dBE_TO = net["BE"] - net["TO"]; dBE_RO = net["BE"] - net["RO"]
                grid[f"{q},{p}"] = dict(RO_TO=ci95(dRT), p_RO_TO=float(wilcoxon(dRT).pvalue),
                                        BE_TO=ci95(dBE_TO), p_BE_TO=float(wilcoxon(dBE_TO).pvalue),
                                        BE_RO=ci95(dBE_RO), p_BE_RO=float(wilcoxon(dBE_RO).pvalue),
                                        BE_bestsingle=ci95(net["BE"] - best_single))

    # ---- representative run ----
    rng = np.random.default_rng(SEED * 100000 + 99)
    world = make_world(rng, 1.0, 0.5)
    tl = {k: run_agent(world, k, keep_log=True) for k in STRATS}
    timeline = dict(regs=[(list(map(int, p)), int(l), bool(s)) for p, l, s in world["regs"]],
                    agents={k: dict(net=v["net"], timeline=v["timeline"]) for k, v in tl.items()})

    # analytic per-regime costs (no moves, perfect perception)
    I2 = -0.5 * np.log(3); I1 = -0.5 * np.log(2)
    Gun = 0.5 * np.log(1 + LAM ** 2 / SDX ** 2); Gsh = 0.5 * np.log(1 + (SH * LAM) ** 2 / SDX ** 2)
    analytic = dict(info_two=float(-I2), info_one=float(-I1), G_unshielded=float(Gun), G_shielded=float(Gsh),
                    cost_pair_leak=float(I2 + Gun), cost_pair_shield=float(I2 + Gsh),
                    cost_recruit=float(I1), gain_shield=float(Gun - Gsh), gain_recruit=float(I2 + Gun - I1),
                    GTHR=float(GTHR))
    params = dict(M=M, LAM=LAM, SH=SH, SDX=SDX, C=C, L=L, NREG=NREG, T=T, W=W, H=H, TAU=TAU, DINFO=DINFO,
                  NRUNS=NRUNS, NGRID=NGRID, SEED=SEED)
    json.dump(dict(params=params, analytic=analytic, summary=summary, grid=grid), open("sim7_results.json", "w"), indent=1)
    json.dump(timeline, open("sim7_timeline.json", "w"))
    print(json.dumps(analytic, indent=1))
    for name in summary:
        s = summary[name]
        print(name, {k: round(s["strat"][k]["mean"][0], 4) for k in STRATS}, "oracle", round(s["oracle"][0], 4))


def verification_test(nwin=400, seed=0):
    """operating characteristics of the held-out gap statistic on synthetic windows"""
    rng = np.random.default_rng(seed); out = {}
    for lam, lab in [(LAM, "unshielded"), (SH * LAM, "shielded"), (0.0, "no leak")]:
        r = []
        for _ in range(nwin):
            eta = rng.standard_normal(W); Y = rng.standard_normal((W, M)); Y[:, [1, 5]] += eta[:, None]
            S = (1, 5); x = 0.5 * Y[:, list(S)].sum(1) + lam * Y[:, 3] + SDX * rng.standard_normal(W)
            r.append(heldout_gap(Y, x, S))
        r = np.array(r); out[lab] = dict(mean=float(r.mean()), frac_below_tau=float((r < TAU).mean()))
    print(json.dumps(out, indent=1)); return out


if __name__ == "__main__":
    if "--vtest" in sys.argv:
        verification_test()
    else:
        main()

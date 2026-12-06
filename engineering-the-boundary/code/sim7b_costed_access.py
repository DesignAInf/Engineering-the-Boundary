"""Simulation 6 (scripts keep the prefix sim7_), costed-access variant: structural observations outside the blanket are paid for.

Information access
  free, every step : the agent's own blanket channels y_S (two ported sites) and its interior x;
                     the agent knows its intrinsic interior noise sd_x (a model of its own interior).
  costed           : any site outside S is observed only if the agent probes it, for one whole
                     window of W steps, at kappa_obs nats per probed site per window (same units
                     as the task cost).  Probes are chosen at the end of a window for the next one.
  kappa_obs = 0    : free-access limit; the agent then observes every site (the free-access closed loop of sim7_redrawing_indispensable.py).
Detection, inversion and verification use only acquired data:
  - informative pair: Bayesian posterior over the 66 pairs from the data actually observed
    (exact marginal likelihood of the observed sub-vector under y ~ N(0, I + 1_P 1_P^T)),
    with forgetting PHI per window;
  - leak existence (free): interior residual G_free = 0.5 ln(s^2 / sd_x^2), s^2 the unbiased residual
    variance of x given y_S on the current window (by Prop. surcharge the gap is surprise the agent
    feels in its own interior);
  - leak location (costed): partial correlation of x with each PROBED site given y_S;
  - verification (free): G_free < TAU_FREE for screening; 0.5 ln det Cov(y_S) for information.
Probe allocation: greedy expected value of information per unit cost (one-window look-ahead, a probe
treated as revealing the role of the probed site), with a Thompson-style sequential-search fallback.

Run from code/sim6/: python ../sim7b_costed_access.py [--quick | --breakeven]
Outputs (current directory): sim7b_results.json, sim7b_runs.csv, sim7b_grid.csv, sim7b_timeline.json;
--breakeven writes sim7b_breakeven.json only. Figure: python code/figures/fig_sim6_costed.py -> code/sim6/fig_sim6_costed.pdf/.png
"""
import json, sys, os, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from multiprocessing import Pool
from scipy.stats import wilcoxon, t as tdist
from sim7_redrawing_indispensable import (make_world, M, LAM, SH, SDX, C, L, NREG, T, W, H, PHI,
                                          DINFO, gthr)

KAPPAS = [0.0, 0.5, 2.0, 8.0]          # kappa_obs, nats per probed site per window
KGRID = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
TAU_FREE = 0.2                         # threshold on the free interior-residual gap (nats/sample)
NRUNS = 30
NGRID = 12
NPROC = int(os.environ.get("ETB_WORKERS", "3"))   # worker processes
SEED = 7
STRATS = ["FB", "TO", "RO", "BE"]
PAIRS = list(itertools.combinations(range(M), 2))
MEM = np.zeros((len(PAIRS), M))
for k, (i, j) in enumerate(PAIRS):
    MEM[k, i] = MEM[k, j] = 1.0
F3 = 0.5 * np.log(np.array([1.0, 2.0, 3.0]))   # 0.5 ln(1+k), k informative sites sensed


def exp_info(S, q):
    return float(q @ F3[MEM[:, list(S)].sum(1).astype(int)])


def pair_ll(Yw, O):
    """log-likelihood of the observed sub-vector y_O of one window under each pair hypothesis,
    relative to the all-null model (exact Gaussian marginals)"""
    n = len(Yw); O = sorted(O)
    m2 = np.zeros(M); m2[O] = (Yw[:, O] ** 2).mean(0)
    obs = np.zeros(M, bool); obs[O] = True
    ll = np.zeros(len(PAIRS))
    for k, (i, j) in enumerate(PAIRS):
        oi, oj = obs[i], obs[j]
        if oi and oj:
            mij = np.mean(Yw[:, i] * Yw[:, j])
            ll[k] = n * (-0.5 * np.log(3) + (m2[i] + m2[j] + 2 * mij) / 6.0)
        elif oi or oj:
            s = i if oi else j
            ll[k] = n * (-0.5 * np.log(2) + m2[s] / 4.0)
    return ll


def free_gap(Yw, xw, S):
    Z = np.column_stack([np.ones(len(xw)), Yw[:, list(S)]])
    b, *_ = np.linalg.lstsq(Z, xw, rcond=None)
    s2 = np.sum((xw - Z @ b) ** 2) / (len(xw) - Z.shape[1])
    return float(0.5 * np.log(max(s2, 1e-9) / SDX ** 2)), float(s2)


def seq_search_value(gain, K, t, kobs):
    """expected net value of a sequential one-site-per-window search among K candidate sites
    containing t targets, when finding a target at probe k yields gain*(H - k*W) - C (zero if
    negative) and each probe costs kobs; the search stops once a find could no longer pay"""
    if K <= 0 or t <= 0:
        return -np.inf
    kmax = int(min(K - t + 1, np.floor((H - C / max(gain, 1e-12)) / W)))
    if kmax < 1:
        return -np.inf
    v = 0.0; surv = 1.0                               # surv = P(N >= k)
    for k in range(1, kmax + 1):
        p_hit = t / (K - k + 1)                       # P(N = k | N >= k)
        v += surv * (p_hit * (gain * (H - k * W) - C) - kobs)
        surv *= 1 - p_hit
    return v


class Agent:
    def __init__(self, kind, S0, kobs, rng):
        self.kind, self.kobs, self.rng = kind, kobs, rng
        self.S = tuple(sorted(int(s) for s in S0)); self.z = -1
        self.LL = np.zeros(len(PAIRS))
        self.leak = None; self.cleared = set(); self.alarm = False; self.gfree = 0.0
        self.a, self.b = 1.0, 1.0
        self.pending = None; self.probes = []
        self.moves = 0; self.nprobe = 0
        self.vs = dict(shield_n=0, shield_ok=0, port_n=0, port_ok=0)
        self.nfallback = 0; self.nthompson = 0

    # ---------- beliefs ----------
    def q(self):
        l = self.LL - self.LL.max(); p = np.exp(l); return p / p.sum()

    def chat(self, S, z, q, outcome=None):
        info = exp_info(S, q); lk = self.leak
        if lk is None or lk["site"] in S:
            g = 0.0
        elif z == lk["site"]:
            st = outcome or lk["status"]
            g = lk["gsh"] if st == "ok" else lk["gun"]
        else:
            g = lk["gun"]
        return -info + g

    def options(self, q):
        marg = q @ MEM
        K = set(np.argsort(marg)[-3:].tolist()) | set(self.S)
        if self.leak is not None:
            K.add(self.leak["site"])
        Ss = [tuple(sorted(p)) for p in itertools.combinations(sorted(K), 2)] if self.kind in ("RO", "BE") else [self.S]
        zs = [self.z]
        if self.kind in ("TO", "BE") and self.leak is not None and self.leak["status"] != "fail":
            zs.append(self.leak["site"])
        return Ss, sorted(set(zs))

    def plan(self, q):
        Ss, zs = self.options(q); pi = self.a / (self.a + self.b); best = None
        for S in Ss:
            for z in zs:
                mv = len(set(S) - set(self.S)) + (z != self.z); lk = self.leak
                unc = lk is not None and z == lk["site"] and lk["site"] not in S and lk["status"] == "unknown"
                if unc:
                    ok = self.chat(S, z, q, "ok") * H
                    fb = min(self.chat(S2, z, q, "fail") * (H - W) + C * len(set(S2) - set(S)) for S2 in Ss)
                    val = pi * ok + (1 - pi) * (self.chat(S, z, q, "fail") * W + fb)
                else:
                    val = self.chat(S, z, q) * H
                tot = val + C * mv
                if best is None or tot < best[0] - 1e-9:
                    best = (tot, S, z, mv)
        return best

    # ---------- probe allocation ----------
    def leak_value(self, q):
        """value of locating an unlocated leak of size gfree, by the operations the agent has"""
        g = self.gfree; pi = self.a / (self.a + self.b); v = 0.0
        if self.kind in ("TO", "BE"):
            v = max(v, H * pi * g * (1 - SH ** 2) - C)
        if self.kind in ("RO", "BE"):
            I0 = exp_info(self.S, q)
            loss = min(I0 - float(q @ F3[MEM[:, [s]].sum(1).astype(int)]) for s in self.S)   # info lost by giving up one port
            v = max(v, H * (g - loss) - C)
        return max(v, 0.0)

    def choose_probes(self, q):
        cand = [m for m in range(M) if m not in self.S]
        if self.kind == "FB":
            return []
        if self.kobs == 0.0:
            return cand
        # pair search: value of learning that site m is informative = improvement of the best plan
        # under the posterior conditioned on m in P (planner-based, includes move costs and leaks)
        Vm = np.zeros(M)
        if self.kind in ("RO", "BE"):
            J0 = self.plan(q)[0]; marg = q @ MEM
            for m in cand:
                if marg[m] > 1e-3:
                    qm = q * MEM[:, m]; qm = qm / qm.sum()
                    Vm[m] = max(0.0, J0 - self.plan(qm)[0])
        Vl = self.leak_value(q) if (self.alarm and self.leak is None) else 0.0
        lc = [m for m in cand if m not in self.cleared]
        ql = {m: 1.0 / len(lc) for m in lc} if (Vl > 0 and lc) else {}
        A = []
        while True:
            best = (0.0, None)
            free_of_A = (MEM[:, A].sum(1) == 0) if A else np.ones(len(PAIRS), bool)
            for m in cand:
                if m in A:
                    continue
                gain = ql.get(m, 0.0) * Vl + Vm[m] * float(q @ (MEM[:, m] * free_of_A))
                if gain - self.kobs > best[0]:
                    best = (gain - self.kobs, m)
            if best[1] is None:
                break
            A.append(best[1])
        if not A:   # Thompson-style sequential-search fallback
            if Vl > 0 and lc and seq_search_value((Vl + C) / H, len(lc), 1, self.kobs) > 0:
                A = [int(self.rng.choice(lc))]; self.nthompson += 1
            elif Vm.max() > 0:
                marg = (q @ MEM); pm = np.array([marg[m] for m in cand]); vm = np.array([Vm[m] for m in cand])
                n_inf = float(pm.sum())
                # sequential search: expected number of probes to find a valuable informative site
                gain = (float(pm @ vm) / max(n_inf, 1e-12) + C) / H
                if n_inf > 1e-6 and seq_search_value(gain, len(cand), max(1, int(round(n_inf))), self.kobs) > 0:
                    P = PAIRS[int(self.rng.choice(len(PAIRS), p=q))]
                    out = [s for s in P if s not in self.S and Vm[s] > 0]
                    if out:
                        A = [int(self.rng.choice(out))]; self.nthompson += 1
        return A

    # ---------- one window ----------
    def step_window(self, Yw, xw, w):
        ev = dict(w=w, probes=list(self.probes))
        if self.kind == "FB":
            return ev
        O = sorted(set(self.S) | set(self.probes))
        self.LL = PHI * self.LL + pair_ll(Yw, O)
        q = self.q()
        self.gfree, _ = free_gap(Yw, xw, self.S)
        self.alarm = self.gfree > TAU_FREE
        info_obs = 0.5 * np.log(max(np.linalg.det(np.cov(Yw[:, list(self.S)].T)), 1e-9))
        # verification (free data only)
        if self.pending is not None:
            p = self.pending; self.pending = None
            ok_screen = not self.alarm; ok_info = info_obs >= p["info_pred"] - DINFO
            if p["shield_try"]:
                self.vs["shield_n"] += 1; self.vs["shield_ok"] += int(ok_screen)
                if ok_screen:
                    self.a += 1
                    if self.leak is not None: self.leak["status"] = "ok"
                else:
                    self.b += 1
                    if self.leak is not None: self.leak["status"] = "fail"; self.leak["gsh"] = self.leak["gun"]
                ev["verify"] = dict(kind="shield", ok=bool(ok_screen))
            else:
                ok = ok_info and (ok_screen or not p["target_leak"])
                self.vs["port_n"] += 1; self.vs["port_ok"] += int(ok)
                ev["verify"] = dict(kind="port", ok=bool(ok))
        # leak belief maintenance
        lk = self.leak
        if not self.alarm:
            self.cleared = set()
            if lk is not None and lk["site"] not in self.S and not (self.z == lk["site"] and lk["status"] == "ok"):
                self.leak = None
        else:
            if lk is not None and (lk["site"] in self.S or (self.z == lk["site"] and lk["status"] == "ok")):
                self.leak = None; self.cleared = set()          # the leak has moved
            elif lk is not None and self.z == lk["site"] and lk["status"] == "unknown":
                lk["status"] = "fail"; lk["gsh"] = lk["gun"]; self.b += 1
            elif lk is not None:
                lk["gun"] = self.gfree
        # leak localisation from probed sites
        pr = [m for m in self.probes if m not in self.S]
        if self.alarm and pr:
            Zs = np.column_stack([np.ones(len(xw)), Yw[:, list(self.S)]])
            rx = xw - Zs @ np.linalg.lstsq(Zs, xw, rcond=None)[0]
            best = (-1, 0.0)
            for mm in pr:
                rm = Yw[:, mm] - Zs @ np.linalg.lstsq(Zs, Yw[:, mm], rcond=None)[0]
                rho = rx @ rm / np.sqrt((rx @ rx) * (rm @ rm) + 1e-12)
                g = -0.5 * np.log(max(1 - rho ** 2, 1e-9))
                if g > best[1]:
                    lam = (rx @ rm) / (rm @ rm); s2 = np.var(rx - lam * rm); vl = np.var(rm)
                    best = (mm, g, lam, s2, vl)
            lk = self.leak
            if best[0] >= 0 and best[1] > gthr(len(xw)):
                mm, g, lam, s2, vl = best
                if lk is None or lk["site"] != mm:
                    self.leak = dict(site=int(mm), gun=self.gfree, gsh=0.5 * np.log(1 + (SH * lam) ** 2 * vl / s2),
                                     status="unknown", w=w)
                    ev["located"] = int(mm)
            elif lk is not None and lk["site"] in pr:
                self.leak = None                                  # probed, no longer leaking there
            self.cleared |= set(m for m in pr if self.leak is None or m != self.leak["site"])
        # an unscreened structural belief is held for the anticipated tenure only
        lk = self.leak
        if lk is not None and lk["site"] not in self.S and not (self.z == lk["site"] and lk["status"] == "ok") \
                and (w - lk.get("w", w)) * W > H:
            self.leak = None; self.cleared = set()
        # inversion
        tot, S, z, mv = self.plan(q)
        if mv > 0:
            lk = self.leak
            shield_try = (z != self.z and lk is not None and z == lk["site"] and lk["status"] == "unknown")
            recruit = lk is not None and lk["site"] in S and lk["site"] not in self.S
            if recruit and lk["status"] == "fail":
                self.nfallback += 1; ev["fallback"] = True
            ev["move"] = dict(S=list(S), z=int(z), shield_try=bool(shield_try), recruit=bool(recruit))
            self.moves += mv
            self.pending = dict(info_pred=exp_info(S, q), shield_try=shield_try, target_leak=bool(recruit))
            self.S, self.z = S, z
        # probes for the next window
        self.probes = self.choose_probes(q)
        self.nprobe += len(self.probes)
        return ev


def run_agent(world, kind, kobs, seed, keep_log=False):
    Y, nx, leak_t, sh_t, A = world["Y"], world["nx"], world["leak"], world["sh"], world["A"]
    ag = Agent(kind, world["regs"][0][0], kobs, np.random.default_rng(seed))
    cost = np.zeros(T); gap = np.zeros(T); info = np.zeros(T); tl = []
    for w in range(T // W):
        sl = slice(w * W, (w + 1) * W); S, z = ag.S, ag.z
        lam_eff = LAM * np.where((leak_t[sl] == z) & sh_t[sl], SH, 1.0)
        Yw = Y[sl]
        xw = 0.5 * Yw[:, list(S)].sum(1) + lam_eff * Yw[np.arange(W), leak_t[sl]] + SDX * nx[sl]
        g = np.where(np.isin(leak_t[sl], S), 0.0, 0.5 * np.log(1 + lam_eff ** 2 / SDX ** 2))
        inf = 0.5 * np.log(1 + (A[sl][:, list(S)] ** 2).sum(1))
        gap[sl] = g; info[sl] = inf; cost[sl] = -inf + g
        ev = ag.step_window(Yw, xw, w)
        if keep_log:
            ev.update(S=list(map(int, S)), z=int(z), cost=float(cost[sl].mean())); tl.append(ev)
    # delays, measured per regime from its start, on the true cost
    rep, rec = [], []
    for r, (pair, leak, sh) in enumerate(world["regs"]):
        sl = slice(r * L, (r + 1) * L)
        can_fix = kind in ("RO", "BE") or (kind == "TO" and sh)
        if r > 0 and can_fix:
            idx = np.where(gap[sl] <= 0.01)[0]; rep.append(idx[0] if len(idx) else L)
        if r > 0 and kind in ("RO", "BE") and tuple(pair) != tuple(world["regs"][r - 1][0]):
            idx = np.where(info[sl] >= 0.5 * np.log(2) - 1e-9)[0]; rec.append(idx[0] if len(idx) else L)
    obs_cost = kobs * ag.nprobe
    out = dict(net=(cost.sum() + C * ag.moves + obs_cost) / T, task=(cost.sum() + C * ag.moves) / T,
               obs=obs_cost / T, gap=gap.mean(), info=info.mean(), moves=ag.moves,
               probes_per_window=ag.nprobe / (T // W), nfallback=ag.nfallback, nthompson=ag.nthompson,
               leak_delay=float(np.mean(rep)) if rep else np.nan,
               leak_unrepaired=float(np.mean(np.array(rep) >= L)) if rep else np.nan,
               info_delay=float(np.mean(rec)) if rec else np.nan, **ag.vs)
    if keep_log:
        out["timeline"] = tl
    return out


def one_run(args):
    cond, q_drift, p_sh, seed, kobs, strats = args
    world = make_world(np.random.default_rng(seed), q_drift, p_sh)
    return cond, q_drift, p_sh, seed, kobs, {k: run_agent(world, k, kobs, seed + 17 * i) for i, k in enumerate(strats)}


def ci95(d):
    d = np.asarray(d, float); n = len(d); h = tdist.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
    return [float(d.mean()), float(d.mean() - h), float(d.mean() + h)]


def wp(d):
    d = np.asarray(d); return float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0


def main(quick=False):
    nr = 4 if quick else NRUNS; ng = 3 if quick else NGRID
    conds = [(f"{'drifting' if q else 'static'}, p_sh={p}", q, p) for q in (0.0, 1.0) for p in (0.0, 0.5, 1.0)]
    jobs = [(name, q, p, SEED * 100000 + ci * 1000 + r, k, STRATS)
            for k in KAPPAS for ci, (name, q, p) in enumerate(conds) for r in range(nr)]
    gq = [0.0, 0.5, 1.0]
    gjobs = [("grid", q, 0.5, SEED * 1000000 + 9000 + iq * 100 + r, k, ["TO", "RO", "BE"])
             for k in KGRID for iq, q in enumerate(gq) for r in range(ng)]
    with Pool(NPROC) as pool:
        res = pool.map(one_run, jobs, chunksize=2)
        gres = pool.map(one_run, gjobs, chunksize=2)
    fields = ["net", "task", "obs", "gap", "info", "moves", "probes_per_window", "nfallback", "nthompson",
              "leak_delay", "leak_unrepaired", "info_delay", "shield_n", "shield_ok", "port_n", "port_ok"]
    with open("sim7b_runs.csv", "w") as f:
        f.write("kappa_obs,condition,seed,strategy," + ",".join(fields) + "\n")
        for r in res:
            for k in STRATS:
                f.write(f'{r[4]},"{r[0]}",{r[3]},{k},' + ",".join(str(r[5][k][x]) for x in fields) + "\n")
    summ = {}
    for k in KAPPAS:
        for name, q, p in conds:
            R = [r for r in res if r[0] == name and r[4] == k]
            net = {s: np.array([r[5][s]["net"] for r in R]) for s in STRATS}
            d = {}
            for s in STRATS:
                g = lambda f: [r[5][s][f] for r in R]
                d[s] = dict(net=ci95(net[s]), task=float(np.mean(g("task"))), obs=float(np.mean(g("obs"))),
                            probes_per_window=float(np.mean(g("probes_per_window"))), moves=float(np.mean(g("moves"))),
                            leak_delay=float(np.nanmean(g("leak_delay"))) if s != "FB" else None,
                            leak_unrepaired=float(np.nanmean(g("leak_unrepaired"))) if s != "FB" else None,
                            info_delay=float(np.nanmean(g("info_delay"))) if (s in ("RO", "BE") and q > 0) else None,
                            shield_pass=float(np.sum(g("shield_ok")) / max(1, np.sum(g("shield_n")))),
                            port_pass=float(np.sum(g("port_ok")) / max(1, np.sum(g("port_n")))),
                            nfallback=float(np.mean(g("nfallback"))), nthompson=float(np.mean(g("nthompson"))))
            pairs = {f"{a}-{b}": dict(ci=ci95(net[a] - net[b]), p=wp(net[a] - net[b]))
                     for a, b in [("BE", "RO"), ("BE", "TO"), ("RO", "TO"), ("RO", "FB"), ("TO", "FB"), ("BE", "FB")]}
            summ[f"{k}|{name}"] = dict(kappa=k, cond=name, drift=q, p_sh=p, strat=d, pairs=pairs)
    grid = {}
    with open("sim7b_grid.csv", "w") as f:
        f.write("kappa_obs,drift_q,seed,TO,RO,BE\n")
        for k in KGRID:
            for q in gq:
                R = [r for r in gres if r[4] == k and r[1] == q]
                net = {s: np.array([r[5][s]["net"] for r in R]) for s in ["TO", "RO", "BE"]}
                for r in R:
                    f.write(f"{k},{q},{r[3]},{r[5]['TO']['net']},{r[5]['RO']['net']},{r[5]['BE']['net']}\n")
                grid[f"{k},{q}"] = {f"{a}-{b}": dict(ci=ci95(net[a] - net[b]), p=wp(net[a] - net[b]))
                                    for a, b in [("BE", "RO"), ("BE", "TO"), ("RO", "TO")]}
                grid[f"{k},{q}"]["probes"] = {s: float(np.mean([r[5][s]["probes_per_window"] for r in R])) for s in ["TO", "RO", "BE"]}
                grid[f"{k},{q}"]["net"] = {s: ci95(net[s]) for s in ["TO", "RO", "BE"]}
    # representative run (same world as Figure sim7c): drifting, p_sh = 0.5
    world = make_world(np.random.default_rng(SEED * 100000 + 99), 1.0, 0.5)
    tl = {k: run_agent(world, "BE", k, 99, keep_log=True) for k in (0.0, 8.0)}
    json.dump({str(k): dict(net=v["net"], timeline=v["timeline"]) for k, v in tl.items()},
              open("sim7b_timeline.json", "w"))
    params = dict(KAPPAS=KAPPAS, KGRID=KGRID, TAU_FREE=TAU_FREE, NRUNS=nr, NGRID=ng, SEED=SEED, M=M, LAM=LAM,
                  SH=SH, SDX=SDX, C=C, L=L, NREG=NREG, W=W, H=H, PHI=PHI, DINFO=DINFO)
    json.dump(dict(params=params, summary=summ, grid=grid), open("sim7b_results.json", "w"), indent=1)
    for key, s in summ.items():
        print(key, {k: round(s["strat"][k]["net"][0], 3) for k in STRATS},
              {k: round(s["strat"][k]["probes_per_window"], 2) for k in ["TO", "RO", "BE"]})


def break_even():
    """critical probe price kappa* at which a sequential search stops paying (V_seq = 0), and the
    one-window parallel VOI threshold (t/K)(gH - C), for the structural repairs of Simulation 7"""
    from scipy.optimize import brentq
    I2, I1 = 0.5 * np.log(3), 0.5 * np.log(2)
    Gun = 0.5 * np.log(1 + LAM ** 2 / SDX ** 2); Gsh = 0.5 * np.log(1 + (SH * LAM) ** 2 / SDX ** 2)
    cases = {"recruit leak (redraw)": (Gun - (I2 - I1), 10, 1),
             "shield leak, pi=0.5 (tighten)": (0.5 * (Gun - Gsh), 10, 1),
             "shield leak, pi=1 (tighten)": (Gun - Gsh, 10, 1),
             "find an informative site after drift, none held (redraw)": (I1, 10, 2),
             "find the second informative site (redraw)": (I2 - I1, 10, 1)}
    out = {}
    for k, (g, K, t) in cases.items():
        f = lambda kap: seq_search_value(g, K, t, kap)
        ks = brentq(f, 1e-6, 200.0) if f(1e-6) > 0 else 0.0
        out[k] = dict(gain_per_step=float(g), K=K, targets=t, kappa_star_sequential=float(ks),
                      kappa_star_parallel=float((t / K) * (g * H - C)))
    print(json.dumps(out, indent=1)); return out


if __name__ == "__main__":
    if "--breakeven" in sys.argv:
        json.dump(break_even(), open("sim7b_breakeven.json", "w"), indent=1)
    else:
        main(quick="--quick" in sys.argv)

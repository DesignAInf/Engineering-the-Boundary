"""
Simulation 4, strengthened baselines (extends sim4_baselines.py).

Part 0  validation of the re-implemented agent module (sim4_agents_reimpl.py) on the main condition
        of Simulation 4 (L=200, kappa=1, T=4000, world rng 1000+s, agent rng s, s=0..24: 25 validation worlds).
Part 1  main condition, TUNED vs TUNED. Forgetting rate of IG and IG-E, hazard of BE and
        hazard of the BOCPD selector chosen on 16 held-out tuning worlds; test on 50 fresh worlds.
Part 2  switching volatility. Epochs of E=3000 steps alternate between slow (L=1000) and fast
        (L=50) regime switching (T=12000, 4 epochs of 3000 steps, random initial phase). Every fixed-parameter learner is
        tuned on 12 held-out worlds of the same type and tested on 50 fresh worlds against
          BE-H   blanket engineering with hierarchical inference of the hazard: a bank of
                 membership filters, one per hazard hypothesis h_k, mixed by Bayesian model
                 averaging with a fixed-share (HMM) meta-prior rho on switches of hypothesis;
          BOC    BOCPD channel-reliability selector without a membership variable (Adams & MacKay
                 2007, constant hazard, Beta(1.1,0.9) prior on accuracy; implemented exactly by the
                 equivalent forward recursion of the reset model on a 40-node accuracy grid);
          BOC-H  the same with the hazard inferred as in BE-H (control: hierarchical volatility
                 inference without a membership variable);
          D-UCB / SW-UCB  discounted / sliding-window UCB over the 28 pairs (Garivier & Moulines
                 2011), cost-aware with the same tenure, perception through the PA machinery;
          epoch-oracle versions (-EO) of BE, IG, IG-E, BOC that use the per-epoch-type best
                 parameter (they are told the epoch type: an upper reference, not an agent).
Seeds: tuning worlds default_rng(OFF+s), agents default_rng(OFF2+s), disjoint from the test seeds.
Usage: python sim4_strengthened.py <outdir> [--quick]
"""
import json, sys, time, os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from multiprocessing import Pool
from scipy import stats
import sim4_agents_reimpl as A
import sim4_baselines as SB
from sim4_agents_reimpl import (K, M, KSENS, INF, PAIRS, A_INF, B, W0, HSTRUCT, I_INF, H,
                                  make_world, channel_lik, i_iota, viability, _act)

PI, PJ = SB.PI, SB.PJ
TH, LG, HG = SB.TH_GRID, SB._LG, SB._HG
_pr = TH ** (SB.A0 - 1) * (1 - TH) ** (SB.B0 - 1); PRIOR_TH = _pr / _pr.sum()   # Beta(1.1, 0.9) on grid
HGRID = np.array([0.0003, 0.001, 0.003, 0.01, 0.03, 0.1])                        # hazard hypotheses
RHO = 1 / 2000                                                                   # meta-hazard (a priori)

# ----------------------------------------------------------------------------- worlds
E_EPOCH, L_SLOW, L_FAST, T_SW, KAP = 3000, 1000.0, 50.0, 12000, 1.0
L_MAIN, T_MAIN = 200.0, 4000
QUICK = os.environ.get("SIM4_QUICK") == "1"          # smoke test only
if QUICK: E_EPOCH, T_SW, T_MAIN = 300, 1200, 400


def epochs_of(T, rng):
    """0 = slow, 1 = fast; alternating epochs of E_EPOCH steps, random initial phase."""
    ph = int(rng.integers(2))
    return ((np.arange(T) // E_EPOCH + ph) % 2).astype(int)


def world(cond, split, s):
    off = dict(main=dict(tune=100000, test=300000), sw=dict(tune=500000, test=700000))[cond][split]
    rng = np.random.default_rng(off + s)
    if cond == "main":
        ep = np.zeros(T_MAIN, int); eta, reg, obs = make_world(T_MAIN, L_MAIN, rng)
    else:
        ep = epochs_of(T_SW, rng); eta, reg, obs = make_world(T_SW, np.where(ep == 0, L_SLOW, L_FAST), rng)
    return eta, reg, obs, ep, np.random.default_rng(off + 100000 + s)


# ----------------------------------------------------------------------------- new agents
def _pair_select(val, S, kappa, hs):
    inS = np.zeros(M, bool); inS[list(S)] = True
    G = -hs * (val[PI] + val[PJ]) + kappa * ((~inS[PI]).astype(int) + (~inS[PJ]).astype(int))
    cur = PAIRS.index(tuple(sorted(S))); j = int(np.argmin(G))
    return PAIRS[j] if G[j] < G[cur] - 1e-9 else S


def _fs_prior(pi, rho):
    N = len(pi); return (1 - rho) * pi + rho * (1 - pi) / (N - 1)


def run_beh(eta, reg, obs, kappa, rng, hgrid=HGRID, rho=RHO, hs=HSTRUCT, beta=A.BETA, log_pi=False):
    """BE with hierarchical inference of the hazard (bank of membership filters + fixed share)."""
    T = len(eta); N = len(hgrid); hk = np.asarray(hgrid)[:, None]
    q = np.full(K, 1.0 / K); W = np.full((N, M), W0); pi = np.full(N, 1.0 / N); S = INF[0]
    rew = np.zeros(T); surpr = np.zeros(T); adds = 0; correctS = np.zeros(T); Slog = np.zeros((T, KSENS), int)
    lmix = np.zeros(T); lexp = np.zeros((T, N)); pilog = np.zeros((T, N)) if log_pi else None
    for t in range(T):
        pred = B.T @ q
        W = (1 - hk) * W + hk * W0
        if t > 0: pi = _fs_prior(pi, rho)
        wbar = pi @ W
        val = wbar * I_INF + (beta / hs) * i_iota(wbar, pred)
        newS = _pair_select(val, S, kappa, hs)
        adds += len(set(newS) - set(S)); S = tuple(newS); Slog[t] = S; Sl = list(S)
        correctS[t] = set(S) == set(INF[reg[t]])
        Ao = A_INF[obs[t, Sl], :]                                        # (2, K)
        lbar = wbar[Sl, None] * Ao + (1 - wbar[Sl, None]) / K
        qs = pred * lbar.prod(0); qs /= qs.sum()
        surpr[t] = -np.log(max(qs[eta[t]], 1e-12))
        act = _act(qs, rng); r = int(act == eta[t]); rew[t] = r
        lr = np.full(K, 1.0 - r); lr[act] = r
        post = qs * lr; post = post / post.sum() if post.sum() > 0 else qs
        Lk = W[:, Sl, None] * Ao[None] + (1 - W[:, Sl, None]) / K        # (N, 2, K)
        ev = (pred * lr * Lk.prod(1)).sum(1)                             # p_k(o_S, r | past)
        lexp[t] = np.log(np.maximum(ev, 1e-300)); lmix[t] = np.log(max(pi @ ev, 1e-300))
        pi = pi * ev; pi /= pi.sum()
        for i, m in enumerate(Sl):
            loo = pred * lr * Lk[:, 1 - i, :]                            # (N, K)
            z = loo.sum(1); ok = z > 0
            p_inf = (loo / np.where(ok, z, 1)[:, None]) @ A_INF[obs[t, m], :]
            wm = W[:, m]; nw = wm * p_inf / (wm * p_inf + (1 - wm) / K)
            W[:, m] = np.where(ok, nw, wm)
        if log_pi: pilog[t] = pi
        q = post
    return dict(reward=rew, surprisal=surpr, adds=adds, correctS=correctS, S=Slog,
                net=(rew.sum() - kappa * adds) / T, lmix=lmix, lexp=lexp, pilog=pilog)


def run_boc(eta, reg, obs, kappa, rng, hz=0.01, hgrid=None, rho=RHO, hs=HSTRUCT, log_pi=False):
    """BOCPD channel-reliability selector (no membership variable). hgrid given -> BOC-H."""
    T = len(eta); hg = np.atleast_1d(hz if hgrid is None else hgrid).astype(float); N = len(hg)
    hk = hg[:, None, None]
    q = np.full(K, 1.0 / K); P = np.tile(PRIOR_TH, (N, M, 1)); pi = np.full(N, 1.0 / N); S = INF[0]
    rew = np.zeros(T); surpr = np.zeros(T); adds = 0; correctS = np.zeros(T); Slog = np.zeros((T, KSENS), int)
    pilog = np.zeros((T, N)) if log_pi else None
    for t in range(T):
        pred = B.T @ q
        hz_t = hk if np.ndim(hz) == 0 or hgrid is not None else np.asarray(hz)[t]
        P = (1 - hz_t) * P + hz_t * PRIOR_TH                             # changepoint: reset to prior
        if t > 0 and N > 1: pi = _fs_prior(pi, rho)
        Pbar = np.tensordot(pi, P, 1)                                    # (M, 40)
        Ig = H(np.einsum('goe,e->go', LG, pred)) - HG @ pred             # I(eta; o | theta) on grid
        newS = _pair_select(Pbar @ Ig, S, kappa, hs)
        adds += len(set(newS) - set(S)); S = tuple(newS); Slog[t] = S; Sl = list(S)
        correctS[t] = set(S) == set(INF[reg[t]])
        thk = P[:, Sl, :] @ TH                                           # (N, 2) predictive accuracies
        thb = pi @ thk
        o_S = obs[t, Sl]
        def lik(th):   # th (..., 2) -> (..., 2, K)
            L_ = np.repeat(((1 - th) / (K - 1))[..., None], K, -1)
            for i in range(2): L_[..., i, o_S[i]] = th[..., i]
            return L_
        lbar = lik(thb)
        qs = pred * lbar.prod(0); qs /= qs.sum()
        surpr[t] = -np.log(max(qs[eta[t]], 1e-12))
        act = _act(qs, rng); r = int(act == eta[t]); rew[t] = r
        lr = np.full(K, 1.0 - r); lr[act] = r
        post = qs * lr; post = post / post.sum() if post.sum() > 0 else qs
        Lk = lik(thk)                                                    # (N, 2, K)
        if N > 1:
            ev = (pred * lr * Lk.prod(1)).sum(1); pi = pi * ev; pi /= pi.sum()
        for i, m in enumerate(Sl):
            loo = pred * lr * Lk[:, 1 - i, :]; z = loo.sum(1, keepdims=True)
            c = (loo / np.where(z > 0, z, 1))[:, obs[t, m]]              # P(report m correct), (N,)
            lt = TH[None, :] * c[:, None] + (1 - TH[None, :]) * (1 - c[:, None]) / (K - 1)
            Pm = P[:, m, :] * lt; P[:, m, :] = Pm / Pm.sum(1, keepdims=True)
        if log_pi: pilog[t] = pi
        q = post
    return dict(reward=rew, surprisal=surpr, adds=adds, correctS=correctS, S=Slog,
                net=(rew.sum() - kappa * adds) / T, pilog=pilog)


def run_ucb(eta, reg, obs, kappa, rng, kind="D", gam=0.995, tau=500, xi=0.1, hs=HSTRUCT):
    """Discounted (kind D) or sliding-window (kind SW) UCB over the 28 pairs on the reward,
    cost-aware: argmax_P hs*(mean_P + bonus_P) - kappa*|P \\ S|; perception as PA."""
    T = len(eta); NP = len(PAIRS); q = np.full(K, 1.0 / K); w = np.full(M, W0); S = INF[0]
    Nn = np.zeros(NP); Xs = np.zeros(NP); buf = np.full(tau, -1, int); bufr = np.zeros(tau)
    rew = np.zeros(T); surpr = np.zeros(T); adds = 0; correctS = np.zeros(T); Slog = np.zeros((T, KSENS), int)
    addmat = np.array([[len(set(P) - set(Q)) for P in PAIRS] for Q in PAIRS])
    for t in range(T):
        pred = B.T @ q
        w = (1 - A.HAZ) * w + A.HAZ * W0
        cur = PAIRS.index(tuple(sorted(S)))
        ntot = Nn.sum()
        with np.errstate(divide="ignore", invalid="ignore"):
            mu = np.where(Nn > 0, Xs / Nn, 0.0)
            if kind == "D":
                bonus = 2 * np.sqrt(xi * np.log(max(ntot, 1.0)) / Nn)
            else:
                bonus = np.sqrt(xi * np.log(max(min(t, tau), 1)) / Nn)
            bonus = np.where(Nn > 0, bonus, 1e6)
        score = hs * (mu + bonus) - kappa * addmat[cur]
        j = int(np.argmax(score)); newS = PAIRS[j]
        adds += len(set(newS) - set(S)); S = tuple(newS); Slog[t] = S
        correctS[t] = set(S) == set(INF[reg[t]])
        liks = {m: channel_lik(obs[t, m], w[m]) for m in S}
        qs = pred.copy()
        for m in S: qs = qs * liks[m]
        qs /= qs.sum()
        surpr[t] = -np.log(max(qs[eta[t]], 1e-12))
        act = _act(qs, rng); r = int(act == eta[t]); rew[t] = r
        if kind == "D":
            Nn *= gam; Xs *= gam; Nn[j] += 1; Xs[j] += r
        else:
            k = t % tau
            if buf[k] >= 0: Nn[buf[k]] -= 1; Xs[buf[k]] -= bufr[k]
            buf[k] = j; bufr[k] = r; Nn[j] += 1; Xs[j] += r
        lr = np.full(K, 1.0 - r); lr[act] = r
        post = qs * lr; post = post / post.sum() if post.sum() > 0 else qs
        A._loo_update(w, S, liks, pred, lr, obs[t])
        q = post
    return dict(reward=rew, surprisal=surpr, adds=adds, correctS=correctS, S=Slog,
                net=(rew.sum() - kappa * adds) / T)


# ----------------------------------------------------------------------------- metrics
def metrics(r, reg, ep, kappa):
    T = len(reg); S = r["S"]
    prev = np.vstack([np.array(INF[0])[None], S[:-1]])
    addt = np.array([len(set(S[t]) - set(prev[t])) for t in range(T)])
    netstep = r["reward"] - kappa * addt
    ad = SB.adaptation(reg, r["correctS"])
    ch = np.where(np.diff(reg) != 0)[0] + 1
    cS = r["correctS"]
    dep = np.zeros(T, bool); dep[1:] = (cS[:-1] > 0) & (cS[1:] == 0) & (reg[1:] == reg[:-1])
    out = dict(net=float(r["net"]), reward=float(r["reward"].mean()), surprisal=float(r["surprisal"].mean()),
               viab=viability(r["reward"]), adds=int(r["adds"]), correctS=float(cS.mean()))
    for e, nm in ((0, "slow"), (1, "fast")):
        msk = ep == e
        if not msk.any(): continue
        sel = ep[ch] == e if len(ch) else np.zeros(0, bool)
        dS = np.array(ad["dS"])[sel]; sl = np.array(ad["seglen"])[sel]
        miss = np.where(np.isfinite(dS), np.minimum(dS, sl), sl)
        out.update({f"net_{nm}": float(netstep[msk].mean()), f"correctS_{nm}": float(cS[msk].mean()),
                    f"surpr_{nm}": float(r["surprisal"][msk].mean()),
                    f"adds_per1k_{nm}": float(1000 * addt[msk].mean()),
                    f"falsedep_per1k_{nm}": float(1000 * dep[msk].mean()),
                    f"nchg_{nm}": int(sel.sum()), f"acq_frac_{nm}": float(np.mean(np.isfinite(dS))) if len(dS) else np.nan,
                    f"delay_med_{nm}": float(np.median(dS[np.isfinite(dS)])) if np.isfinite(dS).any() else np.nan,
                    f"missteps_{nm}": float(miss.mean()) if len(miss) else np.nan})
    out["_dS"] = [float(x) for x in ad["dS"]]; out["_dSep"] = [int(ep[c]) for c in ch]
    return out


def run_spec(spec):
    """spec = (cond, split, seed, agent, params-dict)."""
    cond, split, s, ag, par = spec
    eta, reg, obs, ep, arng = world(cond, split, s)
    kap = KAP
    def arr(pair):      # (slow value, fast value) -> per-step array
        return np.where(ep == 0, pair[0], pair[1])
    t0 = time.time(); extra = {}
    if ag in ("FB", "PA", "OR"):
        r = A.run_agent(ag, eta, reg, obs, kap, arng)
    elif ag == "BE":
        h = arr(par["eo"]) if "eo" in par else par.get("h", A.HAZ)
        r = A.run_agent("BE", eta, reg, obs, kap, arng, haz=h)
    elif ag in ("IG", "IGE"):
        h = arr(par["eo"]) if "eo" in par else par["h"]
        r = SB.run_ig(eta, reg, obs, kap, arng, haz=h, tenure_avg=(ag == "IGE"))
    elif ag == "BOC":
        h = arr(par["eo"]) if "eo" in par else par["h"]
        r = run_boc(eta, reg, obs, kap, arng, hz=h)
    elif ag == "BOCH":
        r = run_boc(eta, reg, obs, kap, arng, hgrid=HGRID, rho=par.get("rho", RHO), log_pi=par.get("log", False))
        if par.get("log"): extra["pilog"] = r["pilog"][::20].tolist()
    elif ag == "BEH":
        rho = par.get("rho", RHO)
        r = run_beh(eta, reg, obs, kap, arng, rho=rho, log_pi=par.get("log", False))
        if par.get("log"): extra["pilog"] = r["pilog"][::20].tolist()
        # fixed-share regret check (pathwise): mixture log-loss vs best expert and best per-epoch expert
        Lmix = -r["lmix"].sum(); Lk = -r["lexp"].sum(0); N = len(HGRID); T = len(eta)
        bounds = np.where(np.diff(ep) != 0)[0] + 1; segs = np.split(np.arange(T), bounds); sw = len(segs) - 1
        Lseg = sum(float((-r["lexp"][sg]).sum(0).min()) for sg in segs)
        pen0 = np.log(N) + (T - 1) * -np.log(1 - rho)
        pens = np.log(N) + sw * np.log((N - 1) / rho) + (T - sw - 1) * -np.log(1 - rho)
        extra["fs"] = dict(Lmix=float(Lmix), Lbest=float(Lk.min()), kbest=int(Lk.argmin()), Lseg=Lseg, n_sw=sw,
                           bound_best=float(Lk.min() + pen0), bound_seg=float(Lseg + pens),
                           Lk=[float(x) for x in Lk])
    elif ag in ("DUCB", "SWUCB"):
        r = run_ucb(eta, reg, obs, kap, arng, kind="D" if ag == "DUCB" else "SW",
                    gam=par.get("g", 0.995), tau=int(par.get("tau", 500)), xi=par["xi"])
    else:
        raise ValueError(ag)
    out = metrics(r, reg, ep, kap); out["secs"] = time.time() - t0; out.update(extra)
    return (cond, split, s, ag, json.dumps(par, sort_keys=True), out)


def validate_seed(s):
    """main condition of Simulation 4, FB/PA/RND/BE/OR agents, seeds of sim4_run.py."""
    rng = np.random.default_rng(1000 + s); eta, reg, obs = make_world(4000, 200, rng)
    o = {}; be = A.run_agent("BE", eta, reg, obs, 1.0, np.random.default_rng(s)); o["BE"] = be["net"]
    o["BE_adds"] = be["adds"]; o["BE_correctS"] = float(be["correctS"].mean())
    o["BE_surpr"] = float(be["surprisal"].mean())
    sw = be["adds"] / KSENS / 4000
    for a in ("FB", "PA", "RND", "OR"):
        o[a] = A.run_agent(a, eta, reg, obs, 1.0, np.random.default_rng(s), sw_rate=sw)["net"]
    o["IG"] = SB.run_ig(eta, reg, obs, 1.0, np.random.default_rng(s))["net"]
    o["IGE"] = SB.run_ig(eta, reg, obs, 1.0, np.random.default_rng(s), tenure_avg=True)["net"]
    o["BE0"] = A.run_agent("BE", eta, reg, obs, 1.0, np.random.default_rng(s), beta=0.0)["net"]
    return o


# ----------------------------------------------------------------------------- driver
NPROC = int(os.environ.get("ETB_WORKERS", "3"))   # worker processes
N_VAL, N_TUNE_MAIN, N_TUNE_SW, N_TEST, N_RHO = 25, 16, 12, 50, 20
if QUICK: N_VAL, N_TUNE_MAIN, N_TUNE_SW, N_TEST, N_RHO = 2, 2, 2, 3, 2
G_BE_MAIN = [0.001, 0.002, 0.003, 0.005, 0.01, 0.03]
G_IG = [0.01, 0.03, 0.05, 0.1, 0.15, 0.2]
G_BOC = [0.001, 0.003, 0.01, 0.03, 0.1]
G_BE_SW = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02]
G_BOC_SW = [0.0003, 0.001, 0.003, 0.01, 0.03]
G_DUCB = [dict(g=0.99, xi=0.01), dict(g=0.995, xi=0.01), dict(g=0.999, xi=0.01), dict(g=0.995, xi=0.1)]
G_SWUCB = [dict(tau=200, xi=0.01), dict(tau=500, xi=0.01), dict(tau=1000, xi=0.01), dict(tau=500, xi=0.1)]
COST = dict(BEH=1.6, BOCH=1.7, BOC=1.4, IGE=1.5, IG=1.2, BE=1.0, DUCB=0.7, SWUCB=0.7, PA=0.8, FB=0.6, OR=0.6)


def pool_run(specs, tag):
    specs = sorted(specs, key=lambda x: -COST[x[3]] * (T_SW if x[0] == "sw" else T_MAIN))
    t0 = time.time(); out = []
    with Pool(NPROC) as p:
        for i, r in enumerate(p.imap_unordered(run_spec, specs, chunksize=1)):
            out.append(r)
            if (i + 1) % max(1, len(specs) // 10) == 0:
                print(f"[{tag}] {i + 1}/{len(specs)} {time.time() - t0:.0f}s", flush=True)
    return out


def cached(OUT, name, fn):
    f = os.path.join(OUT, f"phase_{name}.json")
    if os.path.exists(f): return json.load(open(f))
    t0 = time.time(); r = fn(); json.dump(r, open(f, "w"), default=float)
    print(f"phase {name} done in {time.time() - t0:.0f}s", flush=True)
    return json.load(open(f))


def table(rows):
    """rows -> {agent|par: {seed: metrics}}"""
    d = {}
    for cond, split, s, ag, par, o in rows:
        d.setdefault(f"{ag}|{par}", {})[int(s)] = o
    return d


def mean_of(tab, key, m="net"):
    v = [o[m] for o in tab[key].values() if o.get(m) is not None and np.isfinite(o[m])]
    return float(np.mean(v)) if v else np.nan


def best(tab, ag, grid, m="net"):
    keys = [f"{ag}|{json.dumps(p, sort_keys=True)}" for p in grid]
    vals = [mean_of(tab, k, m) for k in keys]
    i = int(np.nanargmax(vals)); return grid[i], {k.split("|")[1]: v for k, v in zip(keys, vals)}


def paired(tab, a, b, m="net", lower_better=False):
    sa, sb = tab[a], tab[b]; ss = sorted(set(sa) & set(sb))
    x = np.array([sa[s][m] for s in ss], float); y = np.array([sb[s][m] for s in ss], float)
    ok = np.isfinite(x) & np.isfinite(y); d = (x - y)[ok]
    wt = stats.wilcoxon(d) if np.any(d != 0) else None
    tq = stats.t.ppf(0.975, len(d) - 1) if len(d) > 1 else np.nan
    return dict(mean_a=float(x[ok].mean()), mean_b=float(y[ok].mean()), diff=float(d.mean()),
                ci95=float(tq * d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else np.nan,
                p_wilcoxon=float(wt.pvalue) if wt else 1.0,
                n_a_better=int(((d < 0) if lower_better else (d > 0)).sum()), n=int(len(d)))


def summarise_tab(tab, metrics_list):
    out = {}
    for k, runs in tab.items():
        out[k] = {}
        for m in metrics_list:
            v = np.array([o.get(m, np.nan) for o in runs.values()], float); v = v[np.isfinite(v)]
            if len(v) == 0: continue
            out[k][m] = [float(v.mean()), float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0, int(len(v))]
    return out


def pooled_delays(tab, key):
    res = {}
    for e, nm in ((0, "slow"), (1, "fast"), (None, "all")):
        d = np.array([x for o in tab[key].values() for x, ee in zip(o["_dS"], o["_dSep"]) if e is None or ee == e], float)
        if len(d) == 0: continue
        f = d[np.isfinite(d)]
        res[nm] = dict(n_changes=int(len(d)), frac_acquired=float(len(f) / len(d)),
                       median=float(np.median(f)) if len(f) else np.nan,
                       q25=float(np.percentile(f, 25)) if len(f) else np.nan,
                       q75=float(np.percentile(f, 75)) if len(f) else np.nan)
    return res


def J(p): return json.dumps(p, sort_keys=True)


def main(OUT):
    os.makedirs(OUT, exist_ok=True); T0 = time.time(); R = {}
    # ---- Part 0: validation of the re-implementation (seeds of sim4_run.py)
    def _val():
        with Pool(NPROC) as p: return p.map(validate_seed, range(N_VAL))
    val = cached(OUT, "validation", _val)
    R["validation"] = dict(n_seeds=N_VAL, means={k: float(np.mean([v[k] for v in val])) for k in val[0]},
                           reference_value=dict(BE=0.845, PA=0.679, RND=0.664, FB=0.482, OR=0.924, IG=0.786, IGE=0.803,
                                            BE0=0.845, BE_adds=241, BE_correctS=0.897, BE_surpr=0.265))
    print("validation", {k: round(v, 3) for k, v in R["validation"]["means"].items()}, flush=True)

    # ---- Part 1: main condition, tuned vs tuned
    gm = dict(BE=[dict(h=h) for h in G_BE_MAIN], IG=[dict(h=h) for h in G_IG], IGE=[dict(h=h) for h in G_IG],
              BOC=[dict(h=h) for h in G_BOC])
    tune_m = table(cached(OUT, "main_tune", lambda: pool_run(
        [("main", "tune", s, ag, p) for ag, g in gm.items() for p in g for s in range(N_TUNE_MAIN)], "main_tune")))
    bm = {ag: best(tune_m, ag, g) for ag, g in gm.items()}
    print("main tuned best", {a: v[0] for a, v in bm.items()}, flush=True)
    test_specs = [("FB", {}), ("PA", {}), ("OR", {}), ("BE", dict(h=0.01)), ("IG", dict(h=0.01)), ("IGE", dict(h=0.01)),
                  ("BEH", {}), ("BOCH", {})]
    for ag in ("BE", "IG", "IGE", "BOC"):
        if (ag, bm[ag][0]) not in test_specs: test_specs.append((ag, bm[ag][0]))
    test_m = table(cached(OUT, "main_test", lambda: pool_run(
        [("main", "test", s, ag, p) for ag, p in test_specs for s in range(N_TEST)], "main_test")))
    key = {f"{ag}*": f"{ag}|{J(bm[ag][0])}" for ag in bm}
    key.update({"BE-H": "BEH|{}", "BOC-H": "BOCH|{}", "BE(0.01)": "BE|" + J(dict(h=0.01)),
                "IG(0.01)": "IG|" + J(dict(h=0.01)), "IGE(0.01)": "IGE|" + J(dict(h=0.01)),
                "FB": "FB|{}", "PA": "PA|{}", "OR": "OR|{}"})
    mets = ["net", "reward", "surprisal", "viab", "adds", "correctS", "net_slow", "missteps_slow", "acq_frac_slow",
            "delay_med_slow", "falsedep_per1k_slow"]
    summ = summarise_tab(test_m, mets)
    comps = {}
    for a, b in [("BE*", "IG*"), ("BE*", "IGE*"), ("BE*", "BOC*"), ("BE-H", "IG*"), ("BE-H", "IGE*"), ("BE-H", "BE*"),
                 ("BE-H", "BOC*"), ("BE-H", "BOC-H"), ("BE(0.01)", "IG(0.01)"), ("BE(0.01)", "IGE(0.01)"), ("BE*", "BE(0.01)"),
                 ("IG*", "IG(0.01)"), ("BOC-H", "BOC*")]:
        comps[f"{a} - {b}"] = dict(net=paired(test_m, key[a], key[b]),
                                   surprisal=paired(test_m, key[a], key[b], "surprisal", lower_better=True))
    R["main"] = dict(tuning=dict(best={a: v[0] for a, v in bm.items()}, curves={a: v[1] for a, v in bm.items()},
                                 n_worlds=N_TUNE_MAIN, T=T_MAIN, L=L_MAIN, kappa=KAP),
                     test=dict(n_worlds=N_TEST, keys=key, summary={a: summ[k] for a, k in key.items()},
                               comparisons=comps, delays={a: pooled_delays(test_m, k) for a, k in key.items()}))
    for c, v in comps.items(): print("main", c, {k: round(x, 4) if isinstance(x, float) else x for k, x in v["net"].items()}, flush=True)

    # ---- Part 2: switching volatility
    gs = dict(BE=[dict(h=h) for h in G_BE_SW], IG=[dict(h=h) for h in G_IG], IGE=[dict(h=h) for h in G_IG],
              BOC=[dict(h=h) for h in G_BOC_SW], DUCB=G_DUCB, SWUCB=G_SWUCB)
    tune_s = table(cached(OUT, "sw_tune", lambda: pool_run(
        [("sw", "tune", s, ag, p) for ag, g in gs.items() for p in g for s in range(N_TUNE_SW)], "sw_tune")))
    bs = {ag: best(tune_s, ag, g) for ag, g in gs.items()}
    eo = {}
    for ag in ("BE", "IG", "IGE", "BOC"):
        ps, cs = best(tune_s, ag, gs[ag], "net_slow"); pf, cf = best(tune_s, ag, gs[ag], "net_fast")
        eo[ag] = dict(slow=ps, fast=pf, curve_slow=cs, curve_fast=cf)
    print("sw tuned best", {a: v[0] for a, v in bs.items()}, "epoch-best", {a: (v["slow"], v["fast"]) for a, v in eo.items()}, flush=True)
    sp = [("FB", {}), ("PA", {}), ("OR", {}), ("BEH", {}), ("BOCH", {})]
    for ag in gs: sp.append((ag, bs[ag][0]))
    for ag in ("BE", "IGE"): sp.append((ag, dict(eo=[eo[ag]["slow"]["h"], eo[ag]["fast"]["h"]])))
    specs = [("sw", "test", s, ag, p) for ag, p in sp for s in range(N_TEST)]
    specs += [("sw", "test", s, "BEH", dict(rho=r)) for r in (1e-4, 1e-3) for s in range(N_RHO)]
    specs += [("sw", "test", 0, "BEH", dict(log=True)), ("sw", "test", 0, "BOCH", dict(log=True))]
    test_s = table(cached(OUT, "sw_test", lambda: pool_run(specs, "sw_test")))
    keys = {f"{ag}*": f"{ag}|{J(bs[ag][0])}" for ag in gs}
    keys.update({"BE-H": "BEH|{}", "BOC-H": "BOCH|{}", "FB": "FB|{}", "PA": "PA|{}", "OR": "OR|{}",
                 "BE-EO": "BE|" + J(dict(eo=[eo["BE"]["slow"]["h"], eo["BE"]["fast"]["h"]])),
                 "IGE-EO": "IGE|" + J(dict(eo=[eo["IGE"]["slow"]["h"], eo["IGE"]["fast"]["h"]])),
                 "BE-H(rho=1e-4)": "BEH|" + J(dict(rho=1e-4)), "BE-H(rho=1e-3)": "BEH|" + J(dict(rho=1e-3))})
    mets_s = ["net", "reward", "surprisal", "viab", "adds", "correctS"] + [f"{m}_{e}" for e in ("slow", "fast") for m in
              ("net", "correctS", "surpr", "adds_per1k", "falsedep_per1k", "acq_frac", "delay_med", "missteps")]
    summ_s = summarise_tab(test_s, mets_s)
    comps_s = {}
    pairs_s = [("BE-H", b) for b in ("IG*", "IGE*", "BOC*", "BOC-H", "BE*", "DUCB*", "SWUCB*", "PA", "BE-EO", "IGE-EO")]
    pairs_s += [("BE*", "IG*"), ("BE*", "IGE*"), ("BE*", "BOC*"), ("BOC-H", "BOC*"), ("BOC-H", "IGE*"), ("BE-EO", "BE*"),
                ("IGE-EO", "IGE*"), ("BE-H(rho=1e-4)", "BE-H"), ("BE-H(rho=1e-3)", "BE-H")]
    for a, b in pairs_s:
        comps_s[f"{a} - {b}"] = {m: paired(test_s, keys[a], keys[b], m, lower_better=m.startswith(("surpr", "missteps", "falsedep")))
                                 for m in ("net", "net_slow", "net_fast", "surprisal", "missteps_fast", "missteps_slow", "falsedep_per1k_slow")}
    fs = [o["fs"] for k, runs in test_s.items() if k == "BEH|{}" for o in runs.values()]
    fsum = dict(n=len(fs), bound_seg_holds=int(sum(f["Lmix"] <= f["bound_seg"] + 1e-6 for f in fs)),
                bound_best_holds=int(sum(f["Lmix"] <= f["bound_best"] + 1e-6 for f in fs)),
                mean_Lmix_minus_Lseg_per_step=float(np.mean([(f["Lmix"] - f["Lseg"]) / T_SW for f in fs])),
                mean_Lmix_minus_Lbest_per_step=float(np.mean([(f["Lmix"] - f["Lbest"]) / T_SW for f in fs])),
                mean_bound_slack_seg_per_step=float(np.mean([(f["bound_seg"] - f["Lseg"]) / T_SW for f in fs])),
                kbest_counts=np.bincount([f["kbest"] for f in fs], minlength=len(HGRID)).tolist(),
                mean_Lk_minus_Lseg_per_step=[float(np.mean([(f["Lk"][k] - f["Lseg"]) / T_SW for f in fs])) for k in range(len(HGRID))])
    log_pi = {nm: test_s[k][0].get("pilog") for nm, k in (("BEH", "BEH|" + J(dict(log=True))), ("BOCH", "BOCH|" + J(dict(log=True))))}
    eta, reg, obs, ep0, _ = world("sw", "test", 0)
    R["switching"] = dict(
        design=dict(E_epoch=E_EPOCH, L_slow=L_SLOW, L_fast=L_FAST, T=T_SW, kappa=KAP, HGRID=HGRID.tolist(), RHO=RHO,
                    n_tune=N_TUNE_SW, n_test=N_TEST, n_rho=N_RHO,
                    true_role_change_rate=dict(slow=0.5 / L_SLOW, fast=0.5 / L_FAST)),
        tuning=dict(best={a: v[0] for a, v in bs.items()}, curves={a: v[1] for a, v in bs.items()}, epoch_best=eo,
                    curves_by_epoch={ag: {e: {J(p): mean_of(tune_s, f"{ag}|{J(p)}", f"net_{e}") for p in gs[ag]}
                                          for e in ("slow", "fast")} for ag in gs}),
        test=dict(keys=keys, summary={a: summ_s.get(k, {}) for a, k in keys.items()}, comparisons=comps_s,
                  delays={a: pooled_delays(test_s, k) for a, k in keys.items() if not a.startswith("BE-H(")},
                  fixed_share=fsum, example=dict(epochs=ep0[::20].tolist(), reg=reg[::20].tolist(), pilog=log_pi)))
    for c, v in comps_s.items(): print("sw", c, {m: (round(x["diff"], 4), round(x["ci95"], 4), "%.2g" % x["p_wilcoxon"], x["n_a_better"]) for m, x in v.items()}, flush=True)
    print("fixed share", fsum, flush=True)
    R["params"] = dict(seeds="world default_rng(OFF+s), agent default_rng(OFF+100000+s); OFF main tune 100000, main test 300000, "
                             "sw tune 500000, sw test 700000; validation as sim4_run.py (1000+s, s)",
                       grids=dict(G_BE_MAIN=G_BE_MAIN, G_IG=G_IG, G_BOC=G_BOC, G_BE_SW=G_BE_SW, G_BOC_SW=G_BOC_SW,
                                  G_DUCB=G_DUCB, G_SWUCB=G_SWUCB), HSTRUCT=HSTRUCT, BETA=A.BETA, W0=W0,
                       elapsed_s=time.time() - T0)
    json.dump(R, open(os.path.join(OUT, "sim4_strengthened.json"), "w"), indent=1, default=float)
    print("done", round(time.time() - T0), "s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "out_sim4s")

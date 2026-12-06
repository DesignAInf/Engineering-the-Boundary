"""
Simulation 4: adaptive-sensor-selection baselines without an explicit
representation of blanket membership.

  IG    Bayesian information-gain sensor selection. Per-channel accuracy theta_m
        ~ Beta(a_m, b_m) (o_m = eta with prob. theta_m, otherwise uniform over the
        other K-1 values), exponential forgetting towards the prior at rate HAZ
        (= BE's hazard 0.01). Blanket chosen by maximising the expected
        information gain about eta over the anticipated tenure HSTRUCT=50,
        H * I(eta; o_P) (joint MI of the pair under the posterior-predictive
        likelihood), minus kappa per newly wired channel (cost-aware: switch only
        if the gain exceeds the re-wiring cost). No latent informative/noise
        membership variable, no structural-epistemic term.
  TS    discounted Thompson sampling (Raj & Kalyani 2017) over the 28 channel
        pairs on the reward signal; discount gamma; made cost-aware by choosing
        argmax_P  H*theta~_P - kappa*|P \\ S|. Perception through the chosen
        blanket uses the PA machinery (adaptive precision w_m with hazard).
  IGE   as IG, but a channel is valued by its information averaged over the accuracy
        posterior, E_{theta~Beta}[I(eta; o_m | theta)] (40-node quadrature), summed over
        the pair: information-gain selection that integrates over channel quality
        rather than plugging in its mean (still no membership variable, no beta term).
  BE0   the paper's BE agent with beta = 0 (structural-epistemic term removed):
        an ablation that isolates the contribution of the second term of Eq. (forage).

FB, PA, RND, BE, OR are the agents of sim4_agents_reimpl.py (independent re-implementation of the reference
module code/sim4_foraging_agents.py, checked by sim4_validate.py), run on the
same world realisations (world rng 1000+s, agent rng s) as in sim4_run.py.
"""
import json, sys, time, os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from multiprocessing import Pool
from scipy import stats
import sim4_agents_reimpl as A
from sim4_agents_reimpl import (K, M, KSENS, INF, PAIRS, A_INF, B, GAMMA, HAZ, W0,
                                  HSTRUCT, H, make_world, channel_lik, efe_actions,
                                  run_agent, viability)

PI = np.array([p[0] for p in PAIRS]); PJ = np.array([p[1] for p in PAIRS])
PRIOR_ACC = W0 * A_INF[0, 0] + (1 - W0) / K        # 0.55: same prior predictive as BE
A0, B0 = 2 * PRIOR_ACC, 2 * (1 - PRIOR_ACC)       # Beta prior, strength 2


def acc_lik(o, th):
    """p(o | eta) for a channel with accuracy th (vector over eta)."""
    l = np.full(K, (1 - th) / (K - 1)); l[o] = th; return l


TH_GRID = (np.arange(40) + 0.5) / 40                 # quadrature nodes for theta
_LG = np.full((len(TH_GRID), K, K), 0.0)
for _i, _th in enumerate(TH_GRID):
    _LG[_i] = (1 - _th) / (K - 1); np.fill_diagonal(_LG[_i], _th)
_HG = H(np.transpose(_LG, (0, 2, 1)))                 # H(o|eta) per node, per eta


def run_ig(eta, reg, obs, kappa, rng, Hs=HSTRUCT, haz=HAZ, tenure_avg=False):
    T = len(eta); q = np.full(K, 1.0 / K)
    a = np.full(M, A0); b = np.full(M, B0); S = INF[0]
    rew = np.zeros(T); surpr = np.zeros(T); adds = 0; correctS = np.zeros(T)
    Slog = np.zeros((T, KSENS), int)
    for t in range(T):
        pred = B.T @ q
        hz_t = haz[t] if np.ndim(haz) else haz             # scalar, or per-step array (switching worlds)
        a = (1 - hz_t) * a + hz_t * A0; b = (1 - hz_t) * b + hz_t * B0
        th = a / (a + b)                                    # posterior-predictive accuracy
        # likelihood matrices Lm[o, eta] for all channels
        Lm = (1 - th)[:, None, None] / (K - 1) * np.ones((M, K, K))
        idx = np.arange(K); Lm[:, idx, idx] = th[:, None]
        Hcond = (pred[None, :] * H(np.transpose(Lm, (0, 2, 1)))).sum(1)   # H(o_m|eta), per m
        joint = np.einsum('pae,pbe,e->pab', Lm[PI], Lm[PJ], pred).reshape(len(PAIRS), -1)
        MI = H(joint) - Hcond[PI] - Hcond[PJ]               # I(eta; o_i, o_j) per pair
        if tenure_avg:   # IG-E: E_{theta ~ Beta}[ I(eta; o_m | theta) ], additive over the pair
            Ig = H(np.einsum('goe,e->go', _LG, pred)) - _HG @ pred          # I(theta) on grid
            lw = (a[:, None] - 1) * np.log(TH_GRID) + (b[:, None] - 1) * np.log(1 - TH_GRID)
            wq = np.exp(lw - lw.max(1, keepdims=True)); wq /= wq.sum(1, keepdims=True)
            EI = wq @ Ig
            MI = EI[PI] + EI[PJ]
        added = np.array([len(set(P) - set(S)) for P in PAIRS])
        G = -Hs * MI + kappa * added
        cur = PAIRS.index(tuple(sorted(S)))
        j = int(np.argmin(G))
        newS = PAIRS[j] if G[j] < G[cur] - 1e-9 else S
        adds += len(set(newS) - set(S)); S = tuple(newS); Slog[t] = S
        correctS[t] = set(S) == set(INF[reg[t]])
        liks = {m: acc_lik(obs[t, m], th[m]) for m in S}
        qs = pred.copy()
        for m in S: qs = qs * liks[m]
        qs /= qs.sum()
        surpr[t] = -np.log(max(qs[eta[t]], 1e-12))
        Ga = efe_actions(qs); p = np.exp(-GAMMA * (Ga - Ga.min())); p /= p.sum()
        act = rng.choice(K, p=p); r = int(act == eta[t]); rew[t] = r
        lr = np.full(K, 1.0 - r, float); lr[act] = r
        post = qs * lr; post = post / post.sum() if post.sum() > 0 else qs
        for m in S:                                         # soft-count Beta update (leave-one-out)
            loo = pred * lr
            for n in S:
                if n != m: loo = loo * liks[n]
            if loo.sum() == 0: continue
            loo /= loo.sum(); c = loo[obs[t, m]]             # P(report m was correct)
            a[m] += c; b[m] += 1 - c
        q = post
    return dict(reward=rew, surprisal=surpr, adds=adds, correctS=correctS, S=Slog,
                net=(rew.sum() - kappa * adds) / T)


def run_ts(eta, reg, obs, kappa, rng, gam=1 - HAZ, Hs=HSTRUCT):
    T = len(eta); q = np.full(K, 1.0 / K); w = np.full(M, W0); S = INF[0]
    Sa = np.zeros(len(PAIRS)); Fa = np.zeros(len(PAIRS))
    rew = np.zeros(T); surpr = np.zeros(T); adds = 0; correctS = np.zeros(T)
    Slog = np.zeros((T, KSENS), int)
    added_from = {}
    for t in range(T):
        pred = B.T @ q
        w = (1 - HAZ) * w + HAZ * W0
        th = rng.beta(Sa + 1.0, Fa + 1.0)
        key = tuple(sorted(S))
        if key not in added_from:
            added_from[key] = np.array([len(set(P) - set(S)) for P in PAIRS])
        score = Hs * th - kappa * added_from[key]
        j = int(np.argmax(score)); newS = PAIRS[j]
        adds += len(set(newS) - set(S)); S = tuple(newS); Slog[t] = S
        correctS[t] = set(S) == set(INF[reg[t]])
        liks = {m: channel_lik(obs[t, m], w[m]) for m in S}
        qs = pred.copy()
        for m in S: qs = qs * liks[m]
        qs /= qs.sum()
        surpr[t] = -np.log(max(qs[eta[t]], 1e-12))
        Ga = efe_actions(qs); p = np.exp(-GAMMA * (Ga - Ga.min())); p /= p.sum()
        act = rng.choice(K, p=p); r = int(act == eta[t]); rew[t] = r
        Sa *= gam; Fa *= gam; Sa[j] += r; Fa[j] += 1 - r       # discounted TS update
        lr = np.full(K, 1.0 - r, float); lr[act] = r
        post = qs * lr; post = post / post.sum() if post.sum() > 0 else qs
        for m in S:
            loo = pred * lr
            for n in S:
                if n != m: loo = loo * liks[n]
            if loo.sum() == 0: continue
            loo /= loo.sum(); p_inf = (A_INF[obs[t, m], :] * loo).sum()
            w[m] = w[m] * p_inf / (w[m] * p_inf + (1 - w[m]) / K)
        q = post
    return dict(reward=rew, surprisal=surpr, adds=adds, correctS=correctS, S=Slog,
                net=(rew.sum() - kappa * adds) / T)


def run_be_beta(beta, eta, reg, obs, kappa, rng):
    old = A.BETA; A.BETA = beta
    try:
        return run_agent("BE", eta, reg, obs, kappa, rng)
    finally:
        A.BETA = old


def adaptation(reg, correctS, w=None):
    """Delays after each regime change: steps until the blanket equals the new
    informative pair (censored at the next change -> NaN), and (if w given) steps
    until w_m of the first / both old informative channels drops below 0.5."""
    ch = np.where(np.diff(reg) != 0)[0] + 1
    ends = list(ch[1:]) + [len(reg)]
    dS, dw1, dw2 = [], [], []
    for c, e in zip(ch, ends):
        hit = np.where(correctS[c:e] > 0)[0]
        dS.append(float(hit[0]) if len(hit) else np.nan)
        if w is not None:
            old = INF[reg[c - 1]]
            below = w[c:e][:, list(old)] < 0.5
            f1 = np.where(below.any(1))[0]; f2 = np.where(below.all(1))[0]
            dw1.append(float(f1[0]) if len(f1) else np.nan)
            dw2.append(float(f2[0]) if len(f2) else np.nan)
    return dict(dS=dS, dw1=dw1, dw2=dw2, seglen=[float(e - c) for c, e in zip(ch, ends)])


def censored_median(d, seglen):
    """Median delay treating censored episodes as +inf (conservative)."""
    v = np.array([x if np.isfinite(x) else np.inf for x in d])
    return float(np.median(v)) if len(v) else np.nan


L_MAIN, K_MAIN, T_MAIN, NSEED = 200, 1.0, 4000, 50
TS_GAMMAS = (0.99, 0.995, 0.999)
MAIN_AG = ["FB", "PA", "RND", "BE", "OR", "IG", "IGE", "BE0"] + [f"TS{g}" for g in TS_GAMMAS]


def summarise(r, reg, w=None):
    ad = adaptation(reg, r["correctS"], w)
    return dict(net=r["net"], reward=float(r["reward"].mean()),
                surprisal=float(r["surprisal"].mean()), viab=float(viability(r["reward"])),
                adds=r["adds"], correctS=float(r["correctS"].mean()),
                adapt_med=censored_median(ad["dS"], ad["seglen"]),
                adapt_frac=float(np.mean(np.isfinite(ad["dS"]))) if ad["dS"] else np.nan,
                _ad=ad)


def one_seed(s):
    rng = np.random.default_rng(1000 + s)
    eta, reg, obs = make_world(T_MAIN, L_MAIN, rng)
    out = {}
    be = run_agent("BE", eta, reg, obs, K_MAIN, np.random.default_rng(s))
    sw = be["adds"] / KSENS / T_MAIN
    out["BE"] = summarise(be, reg, be["w"])
    for a in ["FB", "PA", "RND", "OR"]:
        out[a] = summarise(run_agent(a, eta, reg, obs, K_MAIN, np.random.default_rng(s), sw_rate=sw), reg)
    out["IG"] = summarise(run_ig(eta, reg, obs, K_MAIN, np.random.default_rng(s)), reg)
    out["IGE"] = summarise(run_ig(eta, reg, obs, K_MAIN, np.random.default_rng(s), tenure_avg=True), reg)
    out["BE0"] = summarise(run_be_beta(0.0, eta, reg, obs, K_MAIN, np.random.default_rng(s)), reg)
    for g in TS_GAMMAS:
        out[f"TS{g}"] = summarise(run_ts(eta, reg, obs, K_MAIN, np.random.default_rng(s), gam=g), reg)
    return out


PH_L = [50, 200, 1000, np.inf]; PH_K = [0.0, 1.0, 3.0, 10.0]; PH_NS = 12; PH_T = 3000


def phase_cell(args):
    L, kap, s = args
    rng = np.random.default_rng(1000 + s)
    eta, reg, obs = make_world(PH_T, L, rng)
    res = {}
    res["BE"] = run_agent("BE", eta, reg, obs, kap, np.random.default_rng(s))
    res["PA"] = run_agent("PA", eta, reg, obs, kap, np.random.default_rng(s))
    res["IG"] = run_ig(eta, reg, obs, kap, np.random.default_rng(s))
    res["IGE"] = run_ig(eta, reg, obs, kap, np.random.default_rng(s), tenure_avg=True)
    res["BE0"] = run_be_beta(0.0, eta, reg, obs, kap, np.random.default_rng(s))
    return (str(L), kap, s, {a: dict(net=r["net"], correctS=float(r["correctS"].mean()),
                                     adds=r["adds"]) for a, r in res.items()})


SENS_HAZ = (0.003, 0.03, 0.1); SENS_NS = 12


def sens_seed(s):
    """Forgetting-rate sensitivity of IG / IGE in the main condition (BE unchanged)."""
    rng = np.random.default_rng(1000 + s)
    eta, reg, obs = make_world(T_MAIN, L_MAIN, rng)
    out = {"BE": run_agent("BE", eta, reg, obs, K_MAIN, np.random.default_rng(s))["net"]}
    for hz in SENS_HAZ:
        out[f"IG_h{hz}"] = run_ig(eta, reg, obs, K_MAIN, np.random.default_rng(s), haz=hz)["net"]
        out[f"IGE_h{hz}"] = run_ig(eta, reg, obs, K_MAIN, np.random.default_rng(s), haz=hz, tenure_avg=True)["net"]
    return out


def run_be_haz(hz, eta, reg, obs, kappa, rng):
    old = A.HAZ; A.HAZ = hz
    try:
        return run_agent("BE", eta, reg, obs, kappa, rng)
    finally:
        A.HAZ = old


def extra_sens_seed(s):
    """BE with its own volatility hazard changed, main condition (same 12 seeds)."""
    rng = np.random.default_rng(1000 + s)
    eta, reg, obs = make_world(T_MAIN, L_MAIN, rng)
    return {f"BE_h{hz}": run_be_haz(hz, eta, reg, obs, K_MAIN, np.random.default_rng(s))["net"]
            for hz in SENS_HAZ}


def extra_phase_cell(args):
    """Phase grid for IG with a fast forgetting rate (0.1) and BE with hazard 0.1."""
    L, kap, s = args
    rng = np.random.default_rng(1000 + s)
    eta, reg, obs = make_world(PH_T, L, rng)
    return (str(L), kap, s,
            run_agent("BE", eta, reg, obs, kap, np.random.default_rng(s))["net"],
            run_ig(eta, reg, obs, kap, np.random.default_rng(s), haz=0.1)["net"],
            run_be_haz(0.1, eta, reg, obs, kap, np.random.default_rng(s))["net"])


def extra(OUT):
    with Pool(int(os.environ.get("ETB_WORKERS", "3"))) as pool:
        es = pool.map(extra_sens_seed, range(SENS_NS))
        ec = pool.map(extra_phase_cell, [(L, k, s) for L in PH_L for k in PH_K for s in range(PH_NS)])
    res = dict(be_haz={k: float(np.mean([r[k] for r in es])) for k in es[0]}, grid={})
    for k in es[0]: print("BEhaz", k, round(res["be_haz"][k], 4))
    for L in PH_L:
        for k in PH_K:
            rows = [c for c in ec if c[0] == str(L) and c[1] == k]
            be, ig, beh = (np.array([r[i] for r in rows]) for i in (3, 4, 5))
            d = be - ig; wt = stats.wilcoxon(d) if np.any(d != 0) else None
            d2 = beh - ig; wt2 = stats.wilcoxon(d2) if np.any(d2 != 0) else None
            g = dict(BE=float(be.mean()), IG01=float(ig.mean()), BEh01=float(beh.mean()),
                     BE_minus_IG01=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(len(d))),
                     p=float(wt.pvalue) if wt else 1.0,
                     BEh01_minus_IG01=float(d2.mean()), se2=float(d2.std(ddof=1) / np.sqrt(len(d2))),
                     p2=float(wt2.pvalue) if wt2 else 1.0)
            res["grid"][f"{L}|{k}"] = g
            print("xgrid", L, k, {a_: round(v, 3) for a_, v in g.items()})
    json.dump(res, open(os.path.join(OUT, "sim4_baselines_extra.json"), "w"), indent=1)


if __name__ == "__main__" and "--extra" in sys.argv:
    extra(sys.argv[1]); sys.exit(0)

if __name__ == "__main__":
    OUT = sys.argv[1] if len(sys.argv) > 1 else "."
    t0 = time.time()
    with Pool(int(os.environ.get("ETB_WORKERS", "3"))) as pool:
        main = pool.map(one_seed, range(NSEED))
        sens = pool.map(sens_seed, range(SENS_NS))
        cells = pool.map(phase_cell, [(L, k, s) for L in PH_L for k in PH_K for s in range(PH_NS)])
    print("elapsed", round(time.time() - t0, 1))
    metrics = ["net", "reward", "surprisal", "viab", "adds", "correctS", "adapt_med", "adapt_frac"]
    summ = {}
    for a in MAIN_AG:
        summ[a] = {}
        for m in metrics:
            v = np.array([r[a][m] for r in main], float)
            fin = v[np.isfinite(v)]
            summ[a][m] = (float(np.mean(fin)) if m != "adapt_med" else float(np.median(v)),
                          float(1.96 * fin.std(ddof=1) / np.sqrt(len(fin))) if len(fin) > 1 else np.nan,
                          int(len(fin)))
        print(a, {m: tuple(round(x, 3) for x in summ[a][m][:2]) for m in metrics})
    tests = {}
    for b in [x for x in MAIN_AG if x != "BE"]:
        for m in ["net", "reward", "surprisal", "viab", "correctS", "adapt_med"]:
            x = np.array([r["BE"][m] for r in main], float); y = np.array([r[b][m] for r in main], float)
            d = x - y
            ok = np.isfinite(d)
            if m == "adapt_med":   # inf-inf -> nan; compare with inf replaced by a large value
                x2 = np.where(np.isfinite(x), x, 1e6); y2 = np.where(np.isfinite(y), y, 1e6); d = x2 - y2; ok = np.ones(len(d), bool)
            dd = d[ok]
            wt = stats.wilcoxon(dd) if np.any(dd != 0) else None
            tests[f"BE-{b}:{m}"] = dict(mean=float(np.mean(dd)) if m != "adapt_med" else float(np.median(dd)),
                                        ci=float(1.96 * dd.std(ddof=1) / np.sqrt(len(dd))) if m != "adapt_med" else None,
                                        p=float(wt.pvalue) if wt else 1.0, frac_BE_better=float(
                                            ((dd > 0) if m in ("net", "reward", "viab", "correctS") else (dd < 0)).mean()),
                                        n=int(len(dd)))
    for k_, v in tests.items():
        if k_.split("-")[1].split(":")[0] in ("IG", "IGE", "BE0", "PA", "TS0.99", "TS0.995", "TS0.999"):
            print(k_, {a: (round(b_, 5) if isinstance(b_, float) else b_) for a, b_ in v.items()})
    # pooled adaptation-delay distributions
    pooled = {}
    for a in MAIN_AG:
        dS = np.concatenate([r[a]["_ad"]["dS"] for r in main]); fin = dS[np.isfinite(dS)]
        pooled[a] = dict(n_changes=int(len(dS)), n_adapted=int(len(fin)),
                         mean_adapted=float(fin.mean()), median_adapted=float(np.median(fin)),
                         q25=float(np.percentile(fin, 25)), q75=float(np.percentile(fin, 75)),
                         median_censored_inf=censored_median(dS, None))
    for key in ["dw1", "dw2"]:
        d = np.concatenate([r["BE"]["_ad"][key] for r in main]); fin = d[np.isfinite(d)]
        pooled[f"BE_{key}"] = dict(n=int(len(d)), n_reached=int(len(fin)), mean=float(fin.mean()),
                                   median=float(np.median(fin)), q25=float(np.percentile(fin, 25)),
                                   q75=float(np.percentile(fin, 75)))
    seg = np.concatenate([r["BE"]["_ad"]["seglen"] for r in main])
    pooled["regime_lengths"] = dict(n=int(len(seg)), mean=float(seg.mean()), median=float(np.median(seg)))
    for k_, v in pooled.items():
        print("pooled", k_, {a: (round(b_, 2) if isinstance(b_, float) else b_) for a, b_ in v.items()})
    # phase grid
    grid = {}
    for L in PH_L:
        for k in PH_K:
            rows = [c[3] for c in cells if c[0] == str(L) and c[1] == k]
            g = {}
            for a in ["BE", "PA", "IG", "IGE", "BE0"]:
                v = np.array([r[a]["net"] for r in rows]); g[a] = float(v.mean())
                g[a + "_correctS"] = float(np.mean([r[a]["correctS"] for r in rows]))
                g[a + "_adds"] = float(np.mean([r[a]["adds"] for r in rows]))
            for a in ["IG", "IGE", "PA", "BE0"]:
                d = np.array([r["BE"]["net"] - r[a]["net"] for r in rows])
                wt = stats.wilcoxon(d) if np.any(d != 0) else None
                g[f"BE-{a}"] = float(d.mean()); g[f"BE-{a}_se"] = float(d.std(ddof=1) / np.sqrt(len(d)))
                g[f"BE-{a}_p"] = float(wt.pvalue) if wt else 1.0
                g[f"BE-{a}_nBEbetter"] = int((d > 0).sum())
            grid[f"{L}|{k}"] = g
            print("grid", L, k, {a: round(g[a], 3) for a in ["BE", "IG", "IGE", "PA", "BE0", "BE-IG", "BE-IG_se", "BE-IG_p", "BE-IGE", "BE-BE0"]})
    sens_summ = {}
    for k_ in sens[0]:
        v = np.array([r[k_] for r in sens]); d = np.array([r["BE"] - r[k_] for r in sens])
        sens_summ[k_] = dict(net=float(v.mean()), BE_minus=float(d.mean()),
                             BE_minus_ci=float(1.96 * d.std(ddof=1) / np.sqrt(len(d))) if k_ != "BE" else 0.0,
                             n_BE_better=int((d > 0).sum()))
        print("sens", k_, {a: round(b_, 3) for a, b_ in sens_summ[k_].items()})
    delays = {a: [x for r in main for x in r[a]["_ad"]["dS"]] for a in MAIN_AG}
    delays["BE_dw1"] = [x for r in main for x in r["BE"]["_ad"]["dw1"]]
    delays["BE_dw2"] = [x for r in main for x in r["BE"]["_ad"]["dw2"]]
    delays["seglen"] = [x for r in main for x in r["BE"]["_ad"]["seglen"]]
    for r in main:
        for a in r: r[a].pop("_ad")
    json.dump(dict(summary=summ, tests=tests, sensitivity=sens_summ, delays=delays, pooled=pooled, grid=grid,
                   per_run={a: {m: [r[a][m] for r in main] for m in metrics} for a in MAIN_AG},
                   params=dict(K=K, M=M, HAZ=HAZ, W0=W0, BETA=A.BETA, HSTRUCT=HSTRUCT,
                               PRIOR_ACC=PRIOR_ACC, A0=A0, B0=B0, TS_GAMMAS=TS_GAMMAS,
                               L_MAIN=L_MAIN, K_MAIN=K_MAIN, T_MAIN=T_MAIN, NSEED=NSEED,
                               PH_L=[str(x) for x in PH_L], PH_K=PH_K, PH_NS=PH_NS, PH_T=PH_T,
                               seeds="world rng default_rng(1000+s), agent rng default_rng(s), s=0..N-1")),
              open(os.path.join(OUT, "sim4_baselines.json"), "w"), indent=1, default=float)
    print("done")

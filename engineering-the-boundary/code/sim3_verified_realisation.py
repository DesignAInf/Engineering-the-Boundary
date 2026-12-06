"""
Simulation 3: verified realisation of a target blanket.

Applies the verified-realisation criterion (neutral-prior classification, held-out
predictive gap, calibrated blanket-violation test) to the 16 shielding and 4 recruiting
options of Simulation 3, using the Simulation 3 code of this repository
(code/sim3_inversion.py, code/mini_dmbd.py), and re-runs the
cost-sensitive inversion with the new realisation term.

Usage:  python sim3_verified_realisation.py [--no-dmbd]     (ETB_CODE overrides the location of code/)
Outputs (in ./out): sim3_vr_results.json, sim3_vr_summary.json
"""
import os, sys, json, itertools, time
import numpy as np
CODE = os.environ.get("ETB_CODE", os.path.dirname(os.path.abspath(__file__)))   # code/ of this repository
sys.path.insert(0, CODE)
os.environ.setdefault("ETB_RESDIR", "/tmp/etb_res"); os.environ.setdefault("ETB_FIGDIR", "/tmp/etb_fig")
from sim3_inversion import gen, true_cmi, fit_logq, LEAKERS, nS, nB, nZ   # Simulation 3 code of this repository
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"); os.makedirs(OUT, exist_ok=True)

T_TRAIN, T_HOLD = 2000, 2000
TRAIN_SEEDS = list(range(10))            # seeds 0-2 are the paper's three data sets
HOLD_OFFSET = 1000                       # held-out data: independent seed 1000+s
H = 1000.0                               # anticipated tenure (paper)
KAPPAS = [1, 5, 10, 20, 50, 100, 200, 500]
N_SURR = 200                             # circular-shift surrogates for the violation test
ALPHA = 0.01
LAB0 = np.array([0] * nS + [1] * nB + [2] * nZ)

def options():
    opts = [(tuple(S), ()) for k in range(5) for S in itertools.combinations(range(4), k)]
    opts += [((), R) for R in [(3,), (2, 3), (1, 2, 3), (0, 1, 2, 3)]]
    return opts

def target_of(R):
    t = LAB0.copy(); t[list(R)] = 1; return t

def blocks(lab):
    return [np.where(lab == k)[0] for k in (0, 1, 2)]

def ld(S, ix):
    return np.linalg.slogdet(S[np.ix_(ix, ix)])[1]

def cmi_cov(S, lab):
    """Gaussian I(Y;X|B) from a covariance matrix (Y=env, B=boundary, X=object readouts)."""
    Y, B, X = blocks(lab)
    YB, XB, YBX = np.r_[Y, B], np.r_[X, B], np.r_[Y, B, X]
    return 0.5 * (ld(S, YB) + ld(S, XB) - ld(S, B) - ld(S, YBX))

def constrained_cov(S, lab):
    """MLE covariance of the omega-respecting Gaussian model p(b)p(y|b)p(x|b)."""
    Y, B, X = blocks(lab)
    St = S.copy()
    M = S[np.ix_(Y, B)] @ np.linalg.solve(S[np.ix_(B, B)], S[np.ix_(B, X)])
    St[np.ix_(Y, X)] = M; St[np.ix_(X, Y)] = M.T
    return St

def mean_ll(Z, mu, S):
    L = np.linalg.cholesky(S); E = np.linalg.solve(L, (Z - mu).T)
    return float(-0.5 * (E ** 2).sum(0).mean() - np.log(np.diag(L)).sum() - 0.5 * Z.shape[1] * np.log(2 * np.pi))

def heldout_gap(Ztr, Zho, lab):
    """held-out predictive gap: mean held-out log-lik of the unconstrained Gaussian fitted on
    training data minus that of the omega-constrained Gaussian fitted on the same data."""
    mu = Ztr.mean(0); S = np.cov(Ztr.T, bias=True)
    return mean_ll(Zho, mu, S) - mean_ll(Zho, mu, constrained_cov(S, lab))

def nparams_constrained(lab):
    Y, B, X = blocks(lab); d = len(lab)
    return d + d * (d + 1) // 2 - len(Y) * len(X)

def neutral_posterior(Ztr):
    """posterior over Omega_f = {s,b,z}^4 on the four candidate (leaking) elements, the other
    32 labels fixed at their designed values; uniform (neutral) prior; BIC evidence."""
    n = Ztr.shape[0]; S = np.cov(Ztr.T, bias=True)
    cands, logev = [], []
    for labs in itertools.product((0, 1, 2), repeat=4):
        lab = LAB0.copy(); lab[LEAKERS] = labs
        if min(len(b) for b in blocks(lab)) == 0: continue
        g = cmi_cov(S, lab)
        logev.append(-n * g - 0.5 * nparams_constrained(lab) * np.log(n))   # up to a constant common to all
        cands.append(tuple(labs))
    logev = np.array(logev); lp = logev - logev.max(); lp -= np.log(np.exp(lp).sum())
    return cands, lp

def violation_test(Ztr, lab, rng, n_surr=N_SURR):
    """LR statistic 2n*G_hat for H0: Y indep X | B, with a threshold calibrated by circular-shift
    surrogates of the object residuals (preserves autocorrelation, enforces H0)."""
    n = Ztr.shape[0]; Y, B, X = blocks(lab)
    S = np.cov(Ztr.T, bias=True); stat = 2 * n * cmi_cov(S, lab)
    Zc = Ztr - Ztr.mean(0)
    beta = np.linalg.lstsq(Zc[:, B], Zc[:, X], rcond=None)[0]
    fit, res = Zc[:, B] @ beta, Zc[:, X] - Zc[:, B] @ beta
    null = []
    for _ in range(n_surr):
        tau = rng.integers(n // 10, 9 * n // 10)
        Zs = Zc.copy(); Zs[:, X] = fit + np.roll(res, tau, axis=0)
        null.append(2 * n * cmi_cov(np.cov(Zs.T, bias=True), lab))
    null = np.array(null)
    thr = float(np.quantile(null, 1 - ALPHA)); p = float((1 + (null >= stat).sum()) / (n_surr + 1))
    return float(stat), thr, p

def element_tests(Ztr, Zho, lab, rng, n_surr=100):
    """per-element held-out CMI I(e; X | B) for each environment element and surrogate p-value."""
    Y, B, X = blocks(lab); out = []
    S_ho = np.cov(Zho.T, bias=True); n = Zho.shape[0]
    Zc = Zho - Zho.mean(0)
    beta = np.linalg.lstsq(Zc[:, B], Zc[:, X], rcond=None)[0]
    fit, res = Zc[:, B] @ beta, Zc[:, X] - Zc[:, B] @ beta
    surr = [np.roll(res, rng.integers(n // 10, 9 * n // 10), axis=0) for _ in range(n_surr)]
    def ecmi(S, e):
        return 0.5 * (ld(S, np.r_[[e], B]) + ld(S, np.r_[X, B]) - ld(S, B) - ld(S, np.r_[[e], B, X]))
    for e in Y:
        st = ecmi(S_ho, e)
        nl = []
        for r_ in surr:
            Zs = Zc.copy(); Zs[:, X] = fit + r_; nl.append(ecmi(np.cov(Zs.T, bias=True), e))
        out.append((int(e), float(st), float((1 + (np.array(nl) >= st).sum()) / (n_surr + 1))))
    return out

def evaluate(opt, seed):
    S_, R = opt
    lab = target_of(R)
    Ztr, _ = gen(shield=S_, T=T_TRAIN, seed=seed)
    Zho, _ = gen(shield=S_, T=T_HOLD, seed=HOLD_OFFSET + seed)
    rng = np.random.default_rng(7000 + seed)
    cands, lp = neutral_posterior(Ztr)
    tgt = tuple(lab[LEAKERS]); i_t = cands.index(tgt); i_map = int(np.argmax(lp))
    stat, thr, p = violation_test(Ztr, lab, rng)
    et = element_tests(Ztr, Zho, lab, rng) if seed < 3 else None
    return dict(shield=list(S_), relabel=list(R), seed=seed, G_true=float(true_cmi(S_, relabel=R)),
                G_heldout_pred=heldout_gap(Ztr, Zho, lab),
                G_heldout_plugin=float(cmi_cov(np.cov(Zho.T, bias=True), lab)),
                G_train_plugin=float(cmi_cov(np.cov(Ztr.T, bias=True), lab)),
                logq0_target=float(lp[i_t]), map_labels=list(cands[i_map]), map_is_target=bool(i_map == i_t),
                LR=stat, LR_thr=thr, LR_p=p, reject=bool(stat > thr), element_tests=et)

def convergence(opts_sel, Ts=(500, 2000, 8000, 32000, 128000), reps=5):
    out = []
    for opt in opts_sel:
        lab = target_of(opt[1]); G = float(true_cmi(opt[0], relabel=opt[1]))
        for T in Ts:
            v = [heldout_gap(gen(shield=opt[0], T=T, seed=50000 + r)[0], gen(shield=opt[0], T=T, seed=60000 + r)[0], lab)
                 for r in range(reps)]
            out.append(dict(shield=list(opt[0]), relabel=list(opt[1]), T=T, G_true=G, mean=float(np.mean(v)), sd=float(np.std(v, ddof=1))))
            print("conv", opt, T, G, np.mean(v), flush=True)
    return out

def select(score, opts):
    ch = []
    for kap in KAPPAS:
        J = {o: H * score[o] + kap * (len(o[0]) + len(o[1])) for o in opts}
        b = min(J, key=J.get); ch.append((kap, b))
    return ch

if __name__ == "__main__":
    t0 = time.time(); opts = options()
    from multiprocessing import Pool
    jobs = [(o, s) for o in opts for s in TRAIN_SEEDS]
    with Pool(int(os.environ.get("ETB_WORKERS", "3"))) as pool:
        res = pool.starmap(evaluate, jobs)
        dmbd = None
        if "--no-dmbd" not in sys.argv:          # re-run the paper's detector for the breach statistic
            dmbd = pool.map(fit_logq, [(o[0], o[1], s) for o in opts for s in range(3)])
    conv = convergence([((), ()), ((0, 1, 2, 3), ()), ((), (0, 1, 2, 3))])
    json.dump(dict(results=res, dmbd=dmbd, convergence=conv), open(os.path.join(OUT, "sim3_vr_results.json"), "w"), indent=0)
    # ---------------- summary
    def m(key, o, seeds=TRAIN_SEEDS):
        return float(np.mean([r[key] for r in res if (tuple(r["shield"]), tuple(r["relabel"])) == o and r["seed"] in seeds]))
    Gt = {o: m("G_true", o) for o in opts}
    Gp = {o: m("G_heldout_pred", o) for o in opts}
    Gq = {o: m("G_heldout_plugin", o) for o in opts}
    Gp3 = {o: m("G_heldout_pred", o, [0, 1, 2]) for o in opts}
    br = {o: float(np.mean([d["breach"] for d in dmbd if (tuple(d["shield"]), tuple(d["relabel"])) == o])) for o in opts} if dmbd else None
    from scipy.stats import pearsonr, spearmanr
    sh = [o for o in opts if not o[1]]; rc = [o for o in opts if o[1]]
    def corr(a, b, oo):
        x = [a[o] for o in oo]; y = [b[o] for o in oo]
        return dict(pearson=float(pearsonr(x, y)[0]), spearman=float(spearmanr(x, y)[0]))
    summ = dict(
        corr_pred_shield=corr(Gt, Gp, sh), corr_pred_all=corr(Gt, Gp, opts), corr_plugin_all=corr(Gt, Gq, opts),
        corr_pred3_all=corr(Gt, Gp3, opts),
        corr_breach_shield=corr(Gt, br, sh) if br else None, corr_breach_all=corr(Gt, br, opts) if br else None,
        table={str(o): dict(G_true=Gt[o], G_pred=Gp[o], G_pred_sd=float(np.std([r["G_heldout_pred"] for r in res if (tuple(r["shield"]), tuple(r["relabel"])) == o], ddof=1)),
                            G_plugin=Gq[o], breach=br[o] if br else None,
                            q0_target_mean=float(np.mean([np.exp(r["logq0_target"]) for r in res if (tuple(r["shield"]), tuple(r["relabel"])) == o])),
                            map_is_target_frac=float(np.mean([r["map_is_target"] for r in res if (tuple(r["shield"]), tuple(r["relabel"])) == o])),
                            map_labels_seed0=[r["map_labels"] for r in res if (tuple(r["shield"]), tuple(r["relabel"])) == o and r["seed"] == 0][0],
                            reject_frac=float(np.mean([r["reject"] for r in res if (tuple(r["shield"]), tuple(r["relabel"])) == o])),
                            LR_mean=m("LR", o), LR_thr_mean=m("LR_thr", o)) for o in opts},
        choice_true=[(k, str(b), Gt[b]) for k, b in select(Gt, opts)],
        choice_pred=[(k, str(b), Gt[b]) for k, b in select(Gp, opts)],
        choice_pred3=[(k, str(b), Gt[b]) for k, b in select(Gp3, opts)],
        choice_breach=[(k, str(b), Gt[b]) for k, b in select(br, opts)] if br else None,
        time_s=time.time() - t0)
    json.dump(summ, open(os.path.join(OUT, "sim3_vr_summary.json"), "w"), indent=1)
    print("done %.0f s" % (time.time() - t0))

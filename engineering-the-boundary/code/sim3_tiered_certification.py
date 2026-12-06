"""
Simulation 3: three-tier certification of a target blanket
(non-rejection / approximate equivalence at margin delta / asymptotic exactness).

Certification statistics (Gaussian model class, independent samples z_1..z_m):
  G_plug   plug-in conditional mutual information I(Y;X|B) from the MLE covariance
  c_m      exact bias of G_plug for i.i.d. Gaussian samples (Wishart identity; independent of Sigma)
  G_u      = G_plug - c_m                       (exactly unbiased)
  sigma^2  = sum_i rho_i^2 (squared partial canonical correlations) = Var[log p(x|b,y) - log p(x|b)]
  UCB      = G_u + z_{1-alpha} * sigma_hat / sqrt(m)
  LR test  Bartlett-corrected Wilks test of Sigma_{YX.B} = 0
Verdicts: E (exact, asymptotic): UCB < delta_m = sqrt(d_Y d_X ln m)/m;
          A (delta-equivalent):  UCB < delta;
          N (not rejected, unverified): test does not reject but UCB >= delta;
          V (violation detected): test rejects and UCB >= delta.
Certification data are drawn from the repository generator (sim3_inversion.py), either as a
thinned chain (exact k-step transition of the latent dynamics) or as i.i.d. stationary draws.
Usage: python sim3_tiered_certification.py     (ETB_CODE overrides the location of code/)
Outputs: out/sim3_tiered.json
"""
import os, sys, json, itertools, time
import numpy as np
from scipy.special import digamma
from scipy.stats import norm, chi2
from scipy.linalg import solve_discrete_lyapunov
from scipy.optimize import brentq
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.environ.get("ETB_CODE", HERE)   # code/ of this repository
sys.path.insert(0, CODE)
os.environ.setdefault("ETB_RESDIR", "/tmp/etb_res"); os.environ.setdefault("ETB_FIGDIR", "/tmp/etb_fig")
from sim3_inversion import true_cmi, EPS, LEAKERS, nS, nB, nZ       # Simulation 3 code of this repository
OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
ALPHA = 0.05; M_CERT = 4000; K_THIN = 100
LAB0 = np.array([0] * nS + [1] * nB + [2] * nZ)

# ------------------------------------------------------------------ system (same construction as gen/true_cmi)
def system(shield=(), eps=EPS):
    D = 6; A = np.zeros((D, D))
    A[:2, :2] = [[0.95, 0.1], [-0.1, 0.95]]; A[2:4, 2:4] = [[0.9, 0.05], [-0.05, 0.9]]
    A[4:, 4:] = [[0.93, -0.15], [0.15, 0.93]]
    rs = np.random.default_rng(12345)
    A[2:4, :2] = 0.08 * rs.normal(size=(2, 2)); A[:2, 2:4] = 0.08 * rs.normal(size=(2, 2))
    A[2:4, 4:] = 0.08 * rs.normal(size=(2, 2)); A[4:, 2:4] = 0.08 * rs.normal(size=(2, 2))
    rho = np.abs(np.linalg.eigvals(A)).max()
    if rho > 0.97: A *= 0.97 / rho
    C = rs.normal(size=(len(LAB0), 2)); Gz = rs.normal(size=(4, 2))
    Hm = np.zeros((len(LAB0), D))
    for i, l in enumerate(LAB0): Hm[i, 2 * l:2 * l + 2] = C[i]
    for k in LEAKERS:
        if k not in shield: Hm[k, 4:] += eps[k] * Gz[k]
    Q = 0.09 * np.eye(D); Sx = solve_discrete_lyapunov(A, Q)
    return A, Q, Sx, Hm

def readout_cov(shield=(), eps=EPS):
    A, Q, Sx, Hm = system(shield, eps); return Hm @ Sx @ Hm.T + 0.25 * np.eye(len(LAB0))

def blocks(lab): return [np.where(lab == k)[0] for k in (0, 1, 2)]
def target_of(R): t = LAB0.copy(); t[list(R)] = 1; return t

def cmi_cov(S, lab):
    Y, B, X = blocks(lab); ld = lambda ix: np.linalg.slogdet(S[np.ix_(ix, ix)])[1]
    return 0.5 * (ld(np.r_[Y, B]) + ld(np.r_[X, B]) - ld(B) - ld(np.r_[Y, B, X]))

# ------------------------------------------------------------------ samplers
def sample_thinned(rng, shield, eps, m, k, R):
    """R independent certification samples of size m from the generator's latent chain observed every
    k steps (exact k-step transition x_{t+k} = A^k x_t + eta, eta ~ N(0, Sigma_k)); k=None: i.i.d. stationary."""
    A, Q, Sx, Hm = system(shield, eps); D = 6
    Lx = np.linalg.cholesky(Sx)
    x = rng.normal(size=(R, D)) @ Lx.T                      # stationary start
    X = np.empty((R, m, D))
    if k is None:
        X = rng.normal(size=(R, m, D)) @ Lx.T
    else:
        Ak = np.linalg.matrix_power(A, k); Sk = Sx - Ak @ Sx @ Ak.T; Lk = np.linalg.cholesky(Sk + 1e-15 * np.eye(D))
        for t in range(m):
            x = x @ Ak.T + rng.normal(size=(R, D)) @ Lk.T; X[:, t] = x
    return X @ Hm.T + 0.5 * rng.normal(size=(R, m, len(LAB0)))

def sample_gauss(rng, S, m, R):
    L = np.linalg.cholesky(S); return rng.normal(size=(R, m, S.shape[0])) @ L.T

# ------------------------------------------------------------------ certification statistics
def kappa_bias(p, m):
    """E[ln det Sigma_hat] - ln det Sigma for the MLE covariance (divisor m, mean estimated), any Sigma."""
    return p * np.log(2.0 / m) + digamma((m - np.arange(1, p + 1)) / 2.0).sum()

def bias_const(dY, dB, dX, m):
    return 0.5 * (kappa_bias(dY + dB, m) + kappa_bias(dX + dB, m) - kappa_bias(dB, m) - kappa_bias(dY + dB + dX, m))

def certify(Z, lab, delta, alpha=ALPHA):
    m = Z.shape[0]; Y, B, X = blocks(lab); dY, dB, dX = len(Y), len(B), len(X)
    S = np.cov(Z.T, bias=True)
    def pc(I, J): return S[np.ix_(I, J)] - S[np.ix_(I, B)] @ np.linalg.solve(S[np.ix_(B, B)], S[np.ix_(B, J)])
    Syy, Sxx, Syx = pc(Y, Y), pc(X, X), pc(Y, X)
    Mx = np.linalg.solve(Syy, Syx) @ np.linalg.solve(Sxx, Syx.T)         # eigenvalues = rho_i^2
    r2 = np.clip(np.real(np.linalg.eigvals(Mx)), 0, 1 - 1e-12)
    Gp = -0.5 * np.log1p(-r2).sum(); Gu = Gp - bias_const(dY, dB, dX, m)
    sig = np.sqrt(r2.sum()); z = norm.ppf(1 - alpha)
    ucb = Gu + z * sig / np.sqrt(m)
    k = dY * dX; Tb = (m - 1 - dB - (dY + dX + 1) / 2.0) * 2 * Gp; reject = Tb > chi2.ppf(1 - alpha, k)
    dm = np.sqrt(k * np.log(m)) / m
    tier = "E" if ucb < dm else ("A" if ucb < delta else ("N" if not reject else "V"))
    return dict(G_plug=float(Gp), G_u=float(Gu), sigma=float(sig), ucb=float(ucb), T=float(Tb), reject=bool(reject),
                delta_m=float(dm), tier=tier, ucb_bonf=float(Gu + norm.ppf(1 - alpha / 20) * sig / np.sqrt(m)))

def options():
    o = [(tuple(S_), ()) for k in range(5) for S_ in itertools.combinations(range(4), k)]
    return o + [((), R) for R in [(3,), (2, 3), (1, 2, 3), (0, 1, 2, 3)]]

if __name__ == "__main__":
    t0 = time.time(); res = {}
    opts = options()
    # 0. system check against the repository's true_cmi
    res["max_abs_err_vs_repo_true_cmi"] = float(max(abs(cmi_cov(readout_cov(o[0]), target_of(o[1])) - true_cmi(o[0], relabel=o[1])) for o in opts))
    print("system check", res["max_abs_err_vs_repo_true_cmi"], flush=True)
    # 1. exact unbiasedness and variance formula (i.i.d., shield-all readout law)
    rng = np.random.default_rng(1)
    S1 = readout_cov((0, 1, 2, 3)); G1 = cmi_cov(S1, LAB0); out = []
    for m in (500, 2000, 8000):
        Zs = sample_gauss(rng, S1, m, 400); v = [certify(Zs[r], LAB0, 0.05) for r in range(400)]
        Ys, B, Xs = blocks(LAB0)
        out.append(dict(m=m, G=G1, mean_Gu=float(np.mean([x["G_u"] for x in v])), se_mean=float(np.std([x["G_u"] for x in v]) / 20),
                        mean_Gplug=float(np.mean([x["G_plug"] for x in v])), sd_Gu=float(np.std([x["G_u"] for x in v])),
                        mean_sigma_over_sqrtm=float(np.mean([x["sigma"] for x in v]) / np.sqrt(m))))
        print("unbiasedness", out[-1], flush=True)
    res["unbiasedness_check"] = out
    # population sigma^2 for shield-all
    def sigma2_pop(S, lab):
        Y, B, X = blocks(lab)
        def pc(I, J): return S[np.ix_(I, J)] - S[np.ix_(I, B)] @ np.linalg.solve(S[np.ix_(B, B)], S[np.ix_(B, J)])
        return float(np.trace(np.linalg.solve(pc(Y, Y), pc(Y, X)) @ np.linalg.solve(pc(X, X), pc(X, Y))))
    res["sigma2_shield_all"] = sigma2_pop(S1, LAB0)
    # 2. per-option certification (thinned chain, k=100, m=4000, 10 replicates per option)
    per = []
    for i, o in enumerate(opts):
        lab = target_of(o[1]); rng = np.random.default_rng(20000 + i)
        Zs = sample_thinned(rng, o[0], EPS, M_CERT, K_THIN, 10)
        for r in range(10):
            c05 = certify(Zs[r], lab, 0.05); c10 = certify(Zs[r], lab, 0.10)
            per.append(dict(shield=list(o[0]), relabel=list(o[1]), rep=r, G_true=float(true_cmi(o[0], relabel=o[1])),
                            sigma_pop=float(np.sqrt(sigma2_pop(readout_cov(o[0]), lab))), **c05, tier10=c10["tier"]))
        print("option", o, np.mean([p["ucb"] for p in per[-10:]]), [p["tier"] for p in per[-10:]], flush=True)
    res["per_option"] = per
    # 3. calibration on the repository generator family: single leak on element 2, others shielded
    def eps_for(G):
        f = lambda e: true_cmi((0, 1, 3), eps=np.array([0, 0, e, 0.0])) - G
        return brentq(f, 0.0, 0.8)
    cal = []
    configs = []
    for dl in (0.05, 0.10):
        e = eps_for(dl)
        for k in (K_THIN, 10, None): configs.append(dict(name=f"size_delta{dl}", G=dl, eps2=e, k=k, deltas=[dl]))
    configs += [dict(name="power_floor", G=None, eps2=0.0, k=K_THIN, deltas=[0.05, 0.10]),
                dict(name="power_floor", G=None, eps2=0.0, k=None, deltas=[0.05, 0.10])]
    R = 2000
    for j, cf in enumerate(configs):
        eps = np.array([0, 0, cf["eps2"], 0.0]); Gtrue = float(true_cmi((0, 1, 3), eps=eps))
        rng = np.random.default_rng(30000 + j); rows = []
        for ch in range(R // 250):
            Zs = sample_thinned(rng, (0, 1, 3), eps, M_CERT, cf["k"], 250)
            for r in range(250): rows.append([certify(Zs[r], LAB0, d) for d in cf["deltas"]])
            del Zs
        entry = dict(name=cf["name"], G_true=Gtrue, eps2=cf["eps2"], k=cf["k"], R=R)
        for a, d in enumerate(cf["deltas"]):
            entry[f"P_ucb_lt_{d}"] = float(np.mean([x[a]["ucb"] < d for x in rows]))
        entry["P_reject"] = float(np.mean([x[0]["reject"] for x in rows])); entry["P_exact_tier"] = float(np.mean([x[0]["tier"] == "E" for x in rows]))
        entry["mean_ucb"] = float(np.mean([x[0]["ucb"] for x in rows])); entry["mean_Gu"] = float(np.mean([x[0]["G_u"] for x in rows]))
        entry["sd_Gu"] = float(np.std([x[0]["G_u"] for x in rows])); entry["mean_sigma_over_sqrtm"] = float(np.mean([x[0]["sigma"] for x in rows]) / np.sqrt(M_CERT))
        cal.append(entry); print("cal", entry, flush=True)
    # power at G = 0: the exact-blanket law closest to the shield-all readouts (M-projection), i.i.d.
    Y, B, X = blocks(LAB0); S0 = S1.copy()
    Mx = S1[np.ix_(Y, B)] @ np.linalg.solve(S1[np.ix_(B, B)], S1[np.ix_(B, X)]); S0[np.ix_(Y, X)] = Mx; S0[np.ix_(X, Y)] = Mx.T
    rng = np.random.default_rng(39999); rows = []
    for ch in range(R // 250):
        Zs = sample_gauss(rng, S0, M_CERT, 250); rows += [certify(Zs[r], LAB0, 0.05) for r in range(250)]; del Zs
    cal.append(dict(name="power_G0", G_true=float(cmi_cov(S0, LAB0)), k=None, R=R, **{"P_ucb_lt_0.05": float(np.mean([x["ucb"] < 0.05 for x in rows])),
               "P_reject": float(np.mean([x["reject"] for x in rows])), "P_exact_tier": float(np.mean([x["tier"] == "E" for x in rows])),
               "mean_ucb": float(np.mean([x["ucb"] for x in rows])), "delta_m": rows[0]["delta_m"]}))
    print("cal", cal[-1], flush=True)
    res["calibration"] = cal
    # 4. exactness-tier consistency: Sigma(t) = S0 + t (S1 - S0)
    def G_of_t(t): return cmi_cov(S0 + t * (S1 - S0), LAB0)
    ex = []
    for Gt in (0.0, 0.002, 0.01):
        t = 0.0 if Gt == 0 else brentq(lambda s: G_of_t(s) - Gt, 1e-9, 1.0); St = S0 + t * (S1 - S0)
        for m in (1000, 4000, 16000, 64000):
            rng = np.random.default_rng(int(40000 + 1000 * Gt * 1000 + m)); hits = []; Rr = 200
            for ch in range(Rr // 25):
                Zs = sample_gauss(rng, St, m, 25); hits += [certify(Zs[r], LAB0, 0.05)["tier"] == "E" for r in range(25)]; del Zs
            ex.append(dict(G=Gt, m=m, P_exact=float(np.mean(hits)), delta_m=float(np.sqrt(160 * np.log(m)) / m)))
            print("exact", ex[-1], flush=True)
    res["exactness_consistency"] = ex
    res["time_s"] = time.time() - t0
    json.dump(res, open(os.path.join(OUT, "sim3_tiered.json"), "w"), indent=1)
    print("done %.0f s" % (time.time() - t0))

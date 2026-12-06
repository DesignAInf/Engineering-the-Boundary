"""Independent Monte Carlo check of Proposition 1 (prop:verified), parts (d)-(h), on fresh Gaussian systems.
All statistics are functions of the MLE covariance, so m*Sigma_hat ~ Wishart_d(m-1, Sigma) is sampled directly (Bartlett).
Systems: random non-canonical Sigma = T Sigma_c(rho) T^T with T in the invariance group (block lower-triangular), so the
invariance claim (invariance under the group of block lower-triangular maps) is tested too. Written from scratch."""
import numpy as np, json, os, sys, itertools
from scipy.special import digamma
from scipy.stats import norm, chi2, ncx2
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 2718)
R = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
ALPHA = 0.05; Z = norm.ppf(1 - ALPHA)

def canon(dY, dB, dX, rho):
    d = dY + dB + dX; S = np.eye(d); r = min(dY, dX)
    for i in range(r): S[i, dY + dB + i] = S[dY + dB + i, i] = rho[i]
    return S
def random_T(dY, dB, dX):
    d = dY + dB + dX; T = np.zeros((d, d)); Y = slice(0, dY); B = slice(dY, dY + dB); X = slice(dY + dB, d)
    for s in (Y, B, X):
        n_ = s.stop - s.start; T[s, s] = rng.normal(size=(n_, n_)) + 2*np.eye(n_)
    T[Y, B] = rng.normal(size=(dY, dB)); T[X, B] = rng.normal(size=(dX, dB))
    return T
def wishart_cov(Sigma, m, R):
    """R draws of the MLE covariance Sigma_hat (divisor m, mean estimated): m Sigma_hat ~ W(m-1, Sigma)."""
    d = Sigma.shape[0]; L = np.linalg.cholesky(Sigma); A = np.zeros((R, d, d))
    for i in range(d):
        A[:, i, i] = np.sqrt(rng.chisquare(m - 1 - i, R))
        A[:, i, :i] = rng.normal(size=(R, i))
    W = A @ np.transpose(A, (0, 2, 1)); return (L @ W @ L.T)/m
def kappa(p, m): return p*np.log(2.0/m) + digamma((m - np.arange(1, p + 1))/2.0).sum()
def cm(dY, dB, dX, m): return 0.5*(kappa(dY + dB, m) + kappa(dX + dB, m) - kappa(dB, m) - kappa(dY + dB + dX, m))
def stats(S, dY, dB, dX, m, delta, dm):
    d = dY + dB + dX; Y = np.arange(dY); B = np.arange(dY, dY + dB); X = np.arange(dY + dB, d)
    ld = lambda ix: np.linalg.slogdet(S[:, ix][:, :, ix])[1]
    G = 0.5*(ld(np.r_[Y, B]) + ld(np.r_[X, B]) - ld(B) - ld(np.r_[Y, B, X]))
    def pc(I, J):
        return S[:, I][:, :, J] - S[:, I][:, :, B] @ np.linalg.solve(S[:, B][:, :, B], S[:, B][:, :, J])
    Syy, Sxx, Syx = pc(Y, Y), pc(X, X), pc(Y, X)
    s2 = np.einsum('rii->r', np.linalg.solve(Syy, Syx) @ np.linalg.solve(Sxx, np.transpose(Syx, (0, 2, 1))))
    Gu = G - cm(dY, dB, dX, m); ucb = Gu + Z*np.sqrt(s2/m)
    k = dY*dX; T = 2*(m - 1 - dB - (dY + dX + 1)/2)*G; rej = T > chi2.ppf(1 - ALPHA, k)
    return dict(G=G, Gu=Gu, s2=s2, ucb=ucb, T=T, rej=rej, A=ucb < delta, E=ucb < dm, Emin=ucb < min(dm, delta))
def rho_for_G(G, shape):
    """partial canonical correlations with total gap G split according to 'shape' weights"""
    w = np.array(shape, float); w /= w.sum(); return np.sqrt(1 - np.exp(-2*G*w))
def Gpop(rho): return -0.5*np.sum(np.log(1 - np.asarray(rho)**2))
dims_list = [(1, 1, 1), (2, 2, 2), (2, 3, 3), (3, 1, 2)]
ms = [50, 200, 1000, 5000]
out = dict(R=R, alpha=ALPHA)

# (d) unbiasedness, variance, sigma^2 bound; invariance via random T
rows = []
for dims in dims_list:
    dY, dB, dX = dims; r = min(dY, dX)
    for G in [0.0, 0.02, 0.3]:
        rho = rho_for_G(G, [1]*r if G > 0 else [1]*r) if G > 0 else np.zeros(r)
        Sc = canon(dY, dB, dX, rho); T = random_T(*dims); Sg = T @ Sc @ T.T
        for m in [sum(dims) + 3, 50, 1000]:
            st = stats(wishart_cov(Sg, m, R), dY, dB, dX, m, 0.05, 0.0)
            rows.append(dict(dims=dims, G=G, m=m, meanGu=float(st['Gu'].mean()), se=float(st['Gu'].std()/np.sqrt(R)),
                             mVar=float(m*st['Gu'].var()), sigma2=float(np.sum(rho**2)), mean_s2=float(st['s2'].mean())))
out['unbiased'] = rows
z_unb = max(abs(r_['meanGu'] - r_['G'])/r_['se'] for r_ in rows)
print("(d) unbiasedness: max |mean(G_u)-G|/se over %d cells = %.2f" % (len(rows), z_unb))
for r_ in rows:
    if r_['m'] == 1000 and r_['G'] > 0: print("    dims %s G=%.2f m=1000: m Var(G_u)=%.4f vs sigma^2=%.4f; mean sigma_hat^2=%.4f" % (r_['dims'], r_['G'], r_['mVar'], r_['sigma2'], r_['mean_s2']))
# bound sigma^2 >= 1-exp(-2G) on random rho
viol = 0
for _ in range(20000):
    rr = rng.uniform(0, 0.999, rng.integers(1, 5)); viol += np.sum(rr**2) < 1 - np.exp(-2*Gpop(rr)) - 1e-12
print("    sigma^2 >= 1-exp(-2G): violations in 20000 random rho vectors:", int(viol))

# (e) size of T2 at the margin G = delta, over shapes of rho, and its behaviour for G slightly above delta
size = []
for dims in dims_list:
    dY, dB, dX = dims; r = min(dY, dX)
    shapes = [[1] + [0]*(r - 1)] + ([[1]*r, [1] + [0.1]*(r - 1)] if r > 1 else [])
    for delta in [0.005, 0.02, 0.1]:
        for shape in shapes:
            rho = rho_for_G(delta, shape); Sg = canon(dY, dB, dX, rho)
            for m in ms:
                st = stats(wishart_cov(Sg, m, R), dY, dB, dX, m, delta, 0.0)
                p = st['A'].mean(); size.append(dict(dims=dims, delta=delta, shape=shape, m=m, size=float(p), se=float(np.sqrt(p*(1-p)/R))))
out['T2_size_at_margin'] = size
print("(e) T2 size at G=delta (nominal 0.05): by m, max over dims/shape/delta:")
for m in ms:
    v = [s['size'] for s in size if s['m'] == m]; worst = max(size, key=lambda s: s['size'] if s['m'] == m else -1)
    print("    m=%5d  max %.3f  min %.3f  (worst: dims %s delta %.3f shape %s)" % (m, max(v), min(v), worst['dims'], worst['delta'], worst['shape']))
# power of T2 when G < delta
pw = []
for dims in [(2, 2, 2)]:
    for frac in [0.0, 0.5, 0.9]:
        for m in ms:
            delta = 0.02; rho = rho_for_G(frac*delta, [1, 1]) if frac > 0 else np.zeros(2)
            st = stats(wishart_cov(canon(2, 2, 2, rho), m, R), 2, 2, 2, m, delta, 0.0); pw.append(dict(frac=frac, m=m, power=float(st['A'].mean())))
out['T2_power'] = pw
print("    T2 power (dims 2,2,2; delta=0.02), G/delta in {0,0.5,0.9}:", [(p['frac'], p['m'], round(p['power'], 3)) for p in pw])

# (g) LR test: size at G=0, local power vs noncentral chi2
lr = []
for dims in dims_list:
    dY, dB, dX = dims; r = min(dY, dX); k = dY*dX
    for m in ms:
        st = stats(wishart_cov(canon(dY, dB, dX, np.zeros(r)), m, R), dY, dB, dX, m, 0.02, 0.0)
        lam = 8.0; rho = np.sqrt(lam/m/r)*np.ones(r)
        st2 = stats(wishart_cov(canon(dY, dB, dX, rho), m, R), dY, dB, dX, m, 0.02, 0.0)
        lr.append(dict(dims=dims, m=m, size=float(st['rej'].mean()), power_local=float(st2['rej'].mean()),
                       power_pred=float(ncx2.sf(chi2.ppf(1 - ALPHA, k), k, lam))))
out['LR'] = lr
print("(g) LR size at G=0 (nominal .05) / local power (lambda=8) vs ncx2 prediction:")
for l in lr: print("    dims %s m=%5d size %.3f power %.3f pred %.3f" % (l['dims'], l['m'], l['size'], l['power_local'], l['power_pred']))

# (f) T3 consistency at G=0 and non-uniformity at small G>0; ordering of tiers when delta_m > delta
t3 = []
for dims in [(1, 1, 1), (2, 2, 2), (2, 3, 3)]:
    dY, dB, dX = dims; r = min(dY, dX); k = dY*dX
    for m in [200, 1000, 5000, 20000]:
        dm = np.sqrt(k*np.log(m))/m
        for G in [0.0, 0.5*dm, 2*dm, 0.01]:
            rho = rho_for_G(G, [1]*r) if G > 0 else np.zeros(r)
            st = stats(wishart_cov(canon(dY, dB, dX, rho), m, R), dY, dB, dX, m, 0.005, dm)
            t3.append(dict(dims=dims, m=m, delta_m=float(dm), G=float(G), P_E=float(st['E'].mean()),
                           P_E_and_not_A_at_delta0005=float((st['E'] & ~st['A']).mean())))
out['T3'] = t3
print("(f) T3: P(UCB<delta_m) at G=0, G=delta_m/2, G=2 delta_m, G=0.01:")
for dims in [(1, 1, 1), (2, 2, 2), (2, 3, 3)]:
    for m in [200, 1000, 5000, 20000]:
        c = [t for t in t3 if t['dims'] == dims and t['m'] == m]
        print("    dims %s m=%5d delta_m=%.4f  %s ; P(E but not A at delta=0.005) at G=0.01: %.3f" % (dims, m, c[0]['delta_m'],
              [round(t['P_E'], 3) for t in c], c[-1]['P_E_and_not_A_at_delta0005']))

# (h) selection: select-then-certify and certify-then-select (Bonferroni) on a menu of interventions
def selection_trial(Gs, delta, m, n_sel, nrep, dims=(2, 2, 2)):
    dY, dB, dX = dims; r = min(dY, dX); U = len(Gs)
    Sig = [canon(dY, dB, dX, rho_for_G(G, [1]*r) if G > 0 else np.zeros(r)) for G in Gs]
    # selection part: plug-in gap on n_sel samples per intervention; choose argmin (minimises the leak term)
    sel = np.stack([stats(wishart_cov(S_, n_sel, nrep), dY, dB, dX, n_sel, delta, 0)['G'] for S_ in Sig], 1)
    ustar = sel.argmin(1)
    cert = np.stack([stats(wishart_cov(S_, m, nrep), dY, dB, dX, m, delta, 0)['ucb'] for S_ in Sig], 1)
    false_sel = np.mean([(cert[i, ustar[i]] < delta) and (Gs[ustar[i]] >= delta) for i in range(nrep)])
    # certify-then-select at level alpha/|U|
    zb = norm.ppf(1 - ALPHA/U)
    ucb_b = np.stack([None for _ in range(0)], 0) if False else None
    cb = []
    for j, S_ in enumerate(Sig):
        st = stats(wishart_cov(S_, m, nrep), dY, dB, dX, m, delta, 0); cb.append(st['Gu'] + zb*np.sqrt(st['s2']/m))
    cb = np.stack(cb, 1); ok = cb < delta
    sc = np.where(ok, sel, np.inf); pick = sc.argmin(1); has = ok.any(1)
    false_cts = np.mean([has[i] and Gs[pick[i]] >= delta for i in range(nrep)])
    naive_any = np.mean([(cert[i] < delta)[np.array(Gs) >= delta].any() for i in range(nrep)])
    return float(false_sel), float(false_cts), float(naive_any)
selr = []
for Gs in [[0.02]*6, [0.02, 0.021, 0.022, 0.03, 0.05, 0.1]]:
    for m in [200, 2000]:
        fs, fc, na = selection_trial(Gs, 0.02, m, 200, R)
        selr.append(dict(Gs=Gs, m=m, select_then_certify=fs, certify_then_select_bonf=fc, uncorrected_any_false=na))
out['selection'] = selr
print("(h) false certification after selection (all G>=delta=0.02):")
for s in selr: print("    Gs=%s m=%d  select-then-certify %.3f  certify-then-select(Bonf) %.3f  [uncorrected any-false %.3f]" % (s['Gs'], s['m'], s['select_then_certify'], s['certify_then_select_bonf'], s['uncorrected_any_false']))
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'prop1_certification_mc.json'), 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))

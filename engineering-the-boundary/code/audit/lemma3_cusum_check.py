"""Independent check of Lemma 9 (lem:cusum): E[delay] <= (Lambda + m2/K)/K for CUSUM
S_t = max(0, S_{t-1} + l_t), alarm at first S_t >= Lambda, for i.i.d. post-change increments.
Delay convention: N = number of post-change observations up to and including the alarm (sigma+1).
Written from scratch; does not reuse the simulation functions of the repository."""
import numpy as np, json, sys
from scipy import stats, integrate

rng = np.random.default_rng(20261101)

def law(name):
    """returns (sampler(size), K=E l, m2=E[(l+)^2]) computed by quadrature / exact sums."""
    if name.startswith('gauss'):
        mu, sd = {'gauss_sim4': (0.18, 0.6), 'gauss_lowsnr': (0.05, 1.0), 'gauss_highsnr': (1.0, 1.0)}[name]
        m2 = integrate.quad(lambda x: x*x*stats.norm.pdf(x, mu, sd), 0, np.inf)[0]
        return (lambda n: rng.normal(mu, sd, n)), mu, m2
    if name == 'exp_rightskew':      # l = E - c, E ~ Exp(1): long right tail -> large overshoots
        c = 0.8
        m2 = integrate.quad(lambda x: x*x*np.exp(-(x+c)), 0, np.inf)[0]
        return (lambda n: rng.exponential(1.0, n) - c), 1 - c, m2
    if name == 'exp_leftskew':       # l = c - E: bounded above, long left tail
        c = 1.2
        m2 = integrate.quad(lambda x: x*x*np.exp(-(c-x)), 0, c)[0]
        return (lambda n: c - rng.exponential(1.0, n)), c - 1, m2
    if name == 'twopoint_membership':  # Sim 4 membership LLR: +ln5 w.p. 3/4, ln(0.25/0.85) w.p. 1/4
        a, b = np.log(5.0), np.log(0.25/0.85)
        return (lambda n: np.where(rng.random(n) < 0.75, a, b)), 0.75*a + 0.25*b, 0.75*a*a
    if name == 'twopoint_rare_jump':   # rare big positive jump: worst case for overshoot
        a, b, p = 5.0, -0.3, 0.1
        return (lambda n: np.where(rng.random(n) < p, a, b)), p*a + (1-p)*b, p*a*a
    if name == 'lognormal_shift':
        s, c = 1.0, 1.4
        mean = np.exp(s*s/2)
        m2 = integrate.quad(lambda x: x*x*stats.lognorm.pdf(x + c, s), 0, np.inf, limit=200)[0]
        return (lambda n: rng.lognormal(0, s, n) - c), mean - c, m2
    raise KeyError(name)

def cusum_delay(sampler, Lam, S0, R=40000, tmax=200000):
    S = np.full(R, float(S0)) if np.isscalar(S0) else S0.copy()
    N = np.zeros(R, int); alive = np.ones(R, bool); t = 0
    while alive.any() and t < tmax:
        t += 1
        idx = np.where(alive)[0]
        S[idx] = np.maximum(0.0, S[idx] + sampler(idx.size))
        hit = S[idx] >= Lam
        N[idx[hit]] = t; alive[idx[hit]] = False
    assert not alive.any()
    return N

def walk_delay(sampler, Lam, R=40000):
    """N for the dominating random walk W_k (no reflection): first k+1 with W_k >= Lam."""
    W = np.zeros(R); N = np.zeros(R, int); alive = np.ones(R, bool); t = 0
    while alive.any():
        t += 1; idx = np.where(alive)[0]
        W[idx] += sampler(idx.size); hit = W[idx] >= Lam; N[idx[hit]] = t; alive[idx[hit]] = False
    return N

out = []
laws = ['gauss_sim4', 'gauss_lowsnr', 'gauss_highsnr', 'exp_rightskew', 'exp_leftskew',
        'twopoint_membership', 'twopoint_rare_jump', 'lognormal_shift']
worst = 0.0
for nm in laws:
    samp, K, m2 = law(nm)
    for Lam in [0.5, 2.0, 6.0, 15.0]:
        DE = (Lam + m2/K)/K
        if DE > 3000: continue
        for start in ['0', 'Lam/2', 'random']:
            S0 = 0.0 if start == '0' else (Lam/2 if start == 'Lam/2' else rng.uniform(0, Lam, 40000))
            N = cusum_delay(samp, Lam, S0)
            D, se = N.mean(), N.std()/np.sqrt(N.size)
            row = dict(law=nm, K=K, m2=m2, Lam=Lam, start=start, D_sim=D, se=se, D_E=DE, ratio=D/DE)
            if start == '0':
                Nw = walk_delay(samp, Lam); row['walk_E_N'] = Nw.mean()
            out.append(row); worst = max(worst, (D - 3*se)/DE)
for r in out:
    if r['start'] == '0':
        print(f"{r['law']:22s} K={r['K']:.3f} m2={r['m2']:.3f} Lam={r['Lam']:5.1f} D={r['D_sim']:8.2f}±{r['se']:.2f} "
              f"walkN={r['walk_E_N']:8.2f} D_E={r['D_E']:8.2f} ratio={r['ratio']:.3f}")
print("max over all cases of (D_sim - 3 se)/D_E =", round(worst, 4), "(<1 means bound respected)")

# ---- Sim 4 controlled-setting numbers
K = 0.18; m2 = integrate.quad(lambda x: x*x*stats.norm.pdf(x, 0.18, 0.6), 0, np.inf)[0]
print("Sim4 controlled: K_eff=%.4f m2=%.4f m2/K=%.4f D_E(6)=%.2f" % (K, m2, m2/K, (6 + m2/K)/K))
# ---- membership numbers
a, b = np.log(5.0), np.log(0.25/0.85); Km = 0.75*a + 0.25*b; m2m = 0.75*a*a; Lm = np.log(99)
print("Membership: ln5=%.4f, ln(alpha K)=%.4f, K_eff=%.4f, m2/K=%.4f, Lambda=ln99=%.4f, D_E=%.3f"
      % (a, -b, Km, m2m/Km, Lm, (Lm + m2m/Km)/Km))
json.dump(out, open('lemma3_cusum_check.json', 'w'), indent=1)

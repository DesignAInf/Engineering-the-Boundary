"""Sim 4 BE membership-delay sentence: (1) re-run the BE agent of the reference module (code/sim4_foraging_agents.py, run_agent)
in the main condition (L=200, kappa=1, T=4000) to measure the delay until w_m of the first old channel < 0.5,
the membership log-odds at the change, and the realised log-likelihood-ratio increments of held old channels;
(2) an independent idealised known-eta membership filter with the same hazard map, and the comparison bound."""
import sys, os, json, numpy as np
REPO = os.environ.get('ETB_CODE', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))   # code/ of this repository
sys.path.insert(0, REPO)
import sim4_foraging_agents as A
NSEED = int(sys.argv[1]) if len(sys.argv) > 1 else 50
logit = lambda w: np.log(w) - np.log1p(-w)
dw1, L0s, incs, held_frac = [], [], [], []
for s in range(NSEED):
    eta, reg, obs = A.make_world(4000, 200, np.random.default_rng(1000 + s))
    r = A.run_agent("BE", eta, reg, obs, 1.0, np.random.default_rng(s))
    w, S = r['w'], r['S']; ch = np.where(np.diff(reg) != 0)[0] + 1; ends = list(ch[1:]) + [len(reg)]
    for c, e in zip(ch, ends):
        old = list(A.INF[reg[c - 1]])
        below = (w[c:e][:, old] < 0.5).any(1); f = np.where(below)[0]
        dw1.append(float(f[0]) if len(f) else np.nan)
        L0s.append([float(logit(np.clip(w[c - 1, m], 1e-15, 1 - 1e-15))) for m in old])
        for t in range(c, min(e, c + 30)):
            for m in old:
                if m in S[t] and w[t - 1, m] >= 0.5:
                    wp = (1 - A.HAZ)*w[t - 1, m] + A.HAZ*A.W0
                    incs.append(float(logit(wp) - logit(w[t, m])))     # increment of log-odds of 'noise'
dw1 = np.array(dw1); L0 = np.array(L0s); incs = np.array(incs)
fin = np.isfinite(dw1)
print("changes %d, finite dw1 %d, mean dw1 %.2f, median %.1f" % (len(dw1), fin.sum(), np.nanmean(dw1), np.nanmedian(dw1)))
print("membership log-odds at change (old channels): mean %.2f median %.2f [5%%,95%%] %s; frac w>=0.99: %.2f"
      % (L0.mean(), np.median(L0), np.round(np.percentile(L0, [5, 95]), 2), np.mean(L0 >= np.log(99))))
print("realised LLR increments (held old channels, w>=0.5, first 30 post-change steps): n=%d mean %.3f, E[(l+)^2]=%.3f"
      % (incs.size, incs.mean(), np.mean(np.maximum(incs, 0)**2)))
# ---- idealised known-eta filter (independent implementation)
rng = np.random.default_rng(4242); h, K, al = A.HAZ, A.K, A.ALPHA
lw, lc = np.log((1 - al)/(K - 1)*K), np.log(al*K)      # log-lik ratio member:noise for wrong / correct report
def ideal_delay(L0vec):
    """L0vec = membership log-odds at the change; returns count of post-change reports until w<0.5 (code convention: index)"""
    lo = L0vec.copy(); n = np.zeros(lo.size, int); alive = np.ones(lo.size, bool); t = 0
    while alive.any():
        w = 1/(1 + np.exp(-lo[alive])); w = (1 - h)*w + h*0.5; l = np.log(w) - np.log1p(-w)
        correct = rng.random(l.size) < 1.0/K; l = l + np.where(correct, lc, lw)
        lo[alive] = l; done = l < 0; idx = np.where(alive)[0]; n[idx[done]] = t; alive[idx[done]] = False; t += 1
    return n
Kn = 0.75*(-lw) + 0.25*(-lc); m2 = 0.75*lw**2
bound = lambda Lam: (Lam + m2/Kn)/Kn
n99 = ideal_delay(np.full(200000, np.log(99)))
first = np.minimum(ideal_delay(np.repeat(L0[:, 0], 200)), ideal_delay(np.repeat(L0[:, 1], 200)))
print("ideal filter from w=0.99: mean index %.2f (N=index+1: %.2f) vs bound D_E(ln99)=%.2f" % (n99.mean(), n99.mean() + 1, bound(np.log(99))))
print("ideal filter from empirical L0 (first of two old channels): mean index %.2f; bound with mean L0: %.2f"
      % (first.mean(), bound(L0.mean())))
json.dump(dict(n_changes=int(len(dw1)), finite=int(fin.sum()), mean_dw1=float(np.nanmean(dw1)), median_dw1=float(np.nanmedian(dw1)),
               L0_mean=float(L0.mean()), L0_median=float(np.median(L0)), inc_mean=float(incs.mean()),
               inc_m2=float(np.mean(np.maximum(incs, 0)**2)), ideal_from099_index_mean=float(n99.mean()),
               ideal_emp_first_index_mean=float(first.mean()), bound_ln99=float(bound(np.log(99))), bound_meanL0=float(bound(L0.mean())),
               K_ideal=float(Kn), m2_over_K=float(m2/Kn), NSEED=NSEED),
          open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'membership_delay_check.json'), 'w'), indent=1)

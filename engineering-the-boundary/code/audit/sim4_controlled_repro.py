"""Reproduce the Sim 4 controlled-setting numbers with runM of strengthening_checks.py (extracted verbatim),
and measure (own code) how often a false alarm of another detector resets the statistics between a change and the
installation of the new optimum (the situation not covered by the pathwise argument of Lemma 9)."""
import numpy as np, os, json
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'strengthening_checks.py')).read()
seg = src[src.index("# ---- Theorem 5 controlled test"):src.index("rows=[runM(L)")]
ns = {'np': np}; exec(seg, ns); runM = ns['runM']
rows = [runM(L) for L in [10, 20, 40, 80, 160, 320, 640, 1280]]
for r in rows: print("L=%4d adv %+.3f±%.3f lower %+.3f upper %+.3f D %.1f" % (r['L'], r['adv'], 1.96*r['se'], r['lower'], r['upper'], r['D']))
# own instrumented simulation: M=8 channels, mu=0.6, h=6, long regimes (L=1280) so delays are uncensored
g = np.random.default_rng(99); M, mu, h, L, R, nreg = 8, 0.6, 6.0, 1280, 400, 12
delays, resets = [], []
for rep in range(R):
    held, S, o = 0, np.zeros(M), 0
    for j in range(nreg):
        if j > 0: o = (o + g.integers(1, M)) % M
        installed = (held == o); n = 0; reset_seen = False
        for k in range(L):
            x = g.normal(0, 1, M); x[o] += mu
            mask = np.ones(M, bool); mask[held] = False
            S = np.where(mask, np.maximum(0, S + mu*(x - mu/2)), 0.0); best = S.argmax()
            if S[best] >= h:
                if not installed and best != o: reset_seen = True
                held = best; S = np.zeros(M)
            if not installed:
                n += 1
                if held == o: installed = True; delays.append(n); resets.append(reset_seen)
d = np.array(delays); rs = np.array(resets)
print("own sim (L=1280): mean installation delay %.2f (n=%d); fraction of episodes with a false-alarm reset before installation %.3f; "
      "mean delay without reset %.2f, with reset %.2f" % (d.mean(), d.size, rs.mean(), d[~rs].mean(), d[rs].mean() if rs.any() else np.nan))
json.dump(dict(rows=rows, own=dict(mean_delay=float(d.mean()), frac_reset=float(rs.mean()), n=int(d.size),
          delay_noreset=float(d[~rs].mean()), delay_reset=float(d[rs].mean()) if rs.any() else None)),
          open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sim4_controlled_repro.json'), 'w'), indent=1, default=float)

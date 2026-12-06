"""Independent check of Proposition 11 (prop:rigid). Exact enumeration of binary blocks,
global block-mean-field optimum by exhaustive anchored + random restarts. Written from scratch."""
import numpy as np, itertools, json
from scipy.special import logsumexp
rng = np.random.default_rng(777)

def configs(n): return np.array(list(itertools.product([-1, 1], repeat=n)), float)

def best_product(logp, n_restart=3, iters=3000, tol=1e-15, rng=rng):
    """max over q_Y (x) q_X of E_q[logp] + H(q); logp is a |Y|x|X| matrix of unnormalised log-weights.
    returns (elbo, qy, qx). Coordinate ascent from anchored point masses (all |Y|+|X| anchors) and randoms."""
    nY, nX = logp.shape; best = (-np.inf, None, None)
    inits = []
    for j in range(nX):
        qx = np.full(nX, 1e-3/nX); qx[j] += 1 - 1e-3; inits.append(qx)
    for _ in range(n_restart): inits.append(rng.dirichlet(np.ones(nX)))
    for qx in inits:
        prev = -np.inf
        for it in range(iters):
            ly = logp @ qx; qy = np.exp(ly - logsumexp(ly))
            lx = qy @ logp; qx = np.exp(lx - logsumexp(lx))
            elbo = logsumexp(lx)          # value of the partial maximisation over qx given qy, + H(qy) below
            Hy = -np.sum(qy[qy > 0]*np.log(qy[qy > 0]))
            val = elbo + Hy
            if abs(val - prev) < tol: break
            prev = val
        if val > best[0]: best = (val, qy, qx)
    return best

def gaps(logw, phi, t):
    lp = logw + t*phi; lZ = logsumexp(lp)
    elbo, qy, qx = best_product(lp)
    P = np.exp(lp - lZ); py, px = P.sum(1), P.sum(0)
    G = np.sum(P*(lp - lZ)) - np.sum(py*np.log(py)) * 0 - 0  # placeholder replaced below
    G = np.sum(P*np.log(P/np.outer(py, px)))
    return lZ - elbo, G, qy, qx

def masses(logw, phi, tol=1e-9):
    w = np.exp(logw); pm = phi.max(); Gm = np.abs(phi - pm) < tol
    lev = np.unique(np.round(phi[~Gm], 9)); nxt = lev.max(); eps = pm - nxt
    E1 = np.abs(phi - nxt) < tol
    gs = list(zip(*np.where(Gm))); WG = w[Gm].sum()
    # anchor: max w on G, ties resolved by max m_q (corrected rule) and also report the 'arbitrary' variants
    res = []
    for (i, j) in gs:
        Nmask = np.zeros_like(E1); Nmask[:, j] |= E1[:, j]; Nmask[i, :] |= E1[i, :]
        res.append(dict(g=(i, j), wg=w[i, j], mq=w[Nmask].sum()/w[i, j]))
    mPi = w[E1].sum()/WG
    return dict(eps=eps, WG=WG, mPi=mPi, anchors=res, nG=len(gs))

def shared(gs):
    ys = [g[0] for g in gs]; xs = [g[1] for g in gs]
    return len(set(ys)) < len(ys) or len(set(xs)) < len(xs)

def logw_pairwise(Yc, Xc, hy, hx, JY, JX):
    a = Yc @ hy + 0.5*np.einsum('ki,ij,kj->k', Yc, JY, Yc)
    b = Xc @ hx + 0.5*np.einsum('ki,ij,kj->k', Xc, JX, Xc)
    return a[:, None] + b[None, :]

out = {}
# ---------- (i) random systems: coefficient of e^{-eps t}
rows = []
for trial in range(24):
    nY, nX = [(2, 2), (2, 3), (3, 2), (3, 3)][trial % 4]
    Yc, Xc = configs(nY), configs(nX)
    hy, hx = rng.normal(0, 0.5, nY), rng.normal(0, 0.5, nX)
    JY = np.triu(rng.normal(0, 0.4, (nY, nY)), 1); JY += JY.T
    JX = np.triu(rng.normal(0, 0.4, (nX, nX)), 1); JX += JX.T
    W = rng.normal(0, 1, (nY, nX)); W /= np.linalg.norm(W)
    logw = logw_pairwise(Yc, Xc, hy, hx, JY, JX); phi = Yc @ W @ Xc.T
    M = masses(logw, phi)
    gs = [a['g'] for a in M['anchors']]
    if shared(gs): continue
    wmax = max(a['wg'] for a in M['anchors'])
    cand = [a for a in M['anchors'] if a['wg'] > wmax*(1 - 1e-12)]
    a = max(cand, key=lambda a: a['mq'])
    Dinf = np.log(M['WG']/a['wg']); pred = M['mPi'] - a['mq']
    ts = np.array([4, 6, 8, 10])/M['eps']           # e^{-eps t} = e^{-4..-10}
    est = []
    for t in ts:
        D, G, _, _ = gaps(logw, phi, t); est.append((D - Dinf)*np.exp(M['eps']*t))
    rows.append(dict(nY=nY, nX=nX, eps=M['eps'], nG=M['nG'], pred=pred, est=est, Dinf=Dinf,
                     relerr_last=abs(est[-1] - pred)/max(1e-12, abs(pred))))
out['random_rays'] = rows
print("(i) random rays: n=%d, |G| values %s; rel.err of (Delta-Dinf)e^{eps t} vs m_Pi-m_q at e^{-eps t}=e^{-4,-6,-8,-10}:"
      % (len(rows), sorted(set(r['nG'] for r in rows))))
for r in rows[:30]:
    print("  %dx%d eps=%.3f pred=%+.5f est=%s" % (r['nY'], r['nX'], r['eps'], r['pred'], np.round(r['est'], 5)))
print("  max rel err at e^-10:", max(r['relerr_last'] for r in rows), " sign agreement:",
      sum(np.sign(r['est'][-1]) == np.sign(r['pred']) for r in rows), "/", len(rows))

# ---------- tie case: w(g)=w(-g) but different neighbourhood masses
Yc, Xc = configs(2), configs(2)
hy = np.array([0.6, -0.1]); hx = np.array([-0.3, -0.2])      # sum hy+hx = 0  -> w(g)=w(-g) for g=(1,1,1,1)
JY = np.array([[0, 0.0], [0.0, 0]]); JX = JY.copy()
W = np.ones((2, 2)); logw = logw_pairwise(Yc, Xc, hy, hx, JY, JX); phi = Yc @ W @ Xc.T
M = masses(logw, phi); Dinf = np.log(M['WG']/M['anchors'][0]['wg'])
t = 10/M['eps']; D, _, qy, qx = gaps(logw, phi, t); est = (D - Dinf)*np.exp(M['eps']*t)
mqs = [a['mq'] for a in M['anchors']]
print("tie case: w(g) =", [round(a['wg'], 6) for a in M['anchors']], "m_q per anchor", np.round(mqs, 5),
      "m_Pi", round(M['mPi'], 5), "-> coefficient est %.5f; m_Pi-max m_q = %.5f; m_Pi-min m_q = %.5f"
      % (est, M['mPi'] - max(mqs), M['mPi'] - min(mqs)))
out['tie_case'] = dict(mq=mqs, mPi=M['mPi'], est=est)

# ---------- boundary-averaged expansion
Yc, Xc = configs(2), configs(2); W = rng.normal(0, 1, (2, 2)); phi = Yc @ W @ Xc.T
nb = 3; fb = rng.normal(0, 0.7, nb); LW = []
for b in range(nb):
    LW.append(logw_pairwise(Yc, Xc, rng.normal(0, .5, 2), rng.normal(0, .5, 2), np.zeros((2, 2)), np.zeros((2, 2))))
Ms = [masses(l, phi) for l in LW]; eps = Ms[0]['eps']
def anchor(M):
    wmax = max(a['wg'] for a in M['anchors']); c = [a for a in M['anchors'] if a['wg'] > wmax*(1-1e-12)]
    return max(c, key=lambda a: a['mq'])
pi = np.array([np.exp(fb[b])*Ms[b]['WG'] for b in range(nb)]); pi /= pi.sum()
Dinfb = np.array([np.log(M['WG']/anchor(M)['wg']) for M in Ms]); mP = np.array([M['mPi'] for M in Ms])
mq = np.array([anchor(M)['mq'] for M in Ms]); mbar = pi @ mP
pred = pi @ ((mP - mq) + (mP - mbar)*Dinfb); Dinf = pi @ Dinfb
ests = []
for k in [6, 8, 10]:
    t = k/eps; lZ = np.array([logsumexp(LW[b] + t*phi) for b in range(nb)])
    Pb = np.exp(fb + lZ - logsumexp(fb + lZ)); Db = np.array([gaps(LW[b], phi, t)[0] for b in range(nb)])
    ests.append((Pb @ Db - Dinf)*np.exp(eps*t))
print("boundary-averaged: predicted coefficient %.5f, estimates %s" % (pred, np.round(ests, 5)))
out['boundary_avg'] = dict(pred=pred, est=ests)

# ---------- (ii) one unit per side: formulas and monotonicity of both gaps
pg = np.concatenate([np.logspace(-300, -1, 3000, base=np.e)*0 + np.exp(-np.linspace(700, 2.3, 3000)),
                     np.linspace(0.1, 0.9, 4001), 1 - np.exp(-np.linspace(2.3, 700, 3000))])
pg = np.unique(np.clip(pg, 1e-300, 1 - 1e-16))
def one_unit_gaps(J, hy_, hx_):
    lp = np.array([[J + hy_ + hx_, -J + hy_ - hx_], [-J - hy_ + hx_, J - hy_ - hx_]])   # rows y=+,-; cols x=+,-
    lZ = logsumexp(lp)
    q = np.stack([pg, 1 - pg], 1)                       # q_y over (+,-)
    lx = q @ lp; Hq = -(q*np.log(q)).sum(1)
    vals = logsumexp(lx, axis=1) + Hq; i = np.argmax(vals)
    # local refinement by coordinate ascent from the grid optimum
    qy = q[i]
    for _ in range(200):
        lxx = qy @ lp; qx = np.exp(lxx - logsumexp(lxx)); ly = lp @ qx; qy = np.exp(ly - logsumexp(ly))
    elbo = max(vals[i], logsumexp(qy @ lp) - np.sum(qy*np.log(np.maximum(qy, 1e-300))))
    P = np.exp(lp - lZ); py, px = P.sum(1), P.sum(0)
    return lZ - elbo, np.sum(P*np.log(P/np.outer(py, px)))
cmax = 0; mono_viol = {'D': 0, 'G': 0}; nfield = 0
for hy_ in np.linspace(-2, 2, 21):
    for hx_ in np.linspace(-2, 2, 21):
        nfield += 1; s_, d_ = hy_ + hx_, hy_ - hx_
        pred = -np.cosh(d_)*np.exp(-2*abs(s_))/np.cosh(s_)
        t = 6.0; D, G = one_unit_gaps(t, hy_, hx_)
        cmax = max(cmax, abs((D - np.log(1 + np.exp(-2*abs(s_))))*np.exp(2*t) - pred))
        for sg in (1, -1):
            vals = np.array([one_unit_gaps(sg*J, hy_, hx_) for J in np.linspace(0, 6, 121)])
            mono_viol['D'] += int(np.any(np.diff(vals[:, 0]) < -1e-9)); mono_viol['G'] += int(np.any(np.diff(vals[:, 1]) < -1e-9))
print("(ii) one-unit: max |est - formula| at t=6: %.2e ; monotonicity violations in |J| over %d fields x 2 signs: %s"
      % (cmax, nfield, mono_viol))
out['one_unit'] = dict(max_abs_err=cmax, mono_viol=mono_viol)

# ---------- (iii) two units per side: formula, watersheds, single interior maximum
Y2 = configs(2); S2 = Y2.sum(1)
def two_unit(J, h):
    logw = h*(S2[:, None] + S2[None, :]); phi = np.outer(S2, S2); return gaps(logw, phi, J)[:2]
err3 = 0
for h in [0.0, 0.25, 0.5, 1.0]:
    z = np.exp(2*abs(h)); pred = 4*(z**3 + z**2 - 1)/(z*(z**4 + 1)); t = 2.5
    D, _ = two_unit(t, h); est = (D - np.log(1 + np.exp(-8*abs(h))))*np.exp(4*t)
    err3 = max(err3, abs(est - pred)); print("  h=%.2f pred %.5f est(t=2.5) %.5f" % (h, pred, est))
ws = {}
Jg = np.arange(0.0, 3.0001, 0.01)
for h in [0.0, 0.5, 1.5]:
    V = np.array([two_unit(J, h) for J in Jg])
    res = {}
    for k, nm in enumerate(['Delta', 'G']):
        v = V[:, k]; im = np.where((v[1:-1] > v[:-2]) & (v[1:-1] > v[2:]))[0] + 1
        res[nm] = dict(n_interior_max=len(im), Jstar=[float(Jg[i]) for i in im])
    ws[h] = res
    print("  h=%.1f  Delta maxima at %s   G maxima at %s" % (h, res['Delta']['Jstar'], res['G']['Jstar']))
out['two_unit'] = dict(formula_err=err3, watersheds={str(k): v for k, v in ws.items()})

# ---------- full-W descent in the 2+2 model (4 free cross-couplings) from near the symmetric ray
def grad_excl(Wm, logw, Yc, Xc):
    phi = Yc @ Wm @ Xc.T; lp = logw + phi; P = np.exp(lp - logsumexp(lp))
    _, qy, qx = best_product(lp, n_restart=4)
    EP = Yc.T @ P @ Xc; Eq = (Yc.T @ qy)[:, None]*(Xc.T @ qx)[None, :]
    return EP - Eq            # Danskin: dDelta/dW = E_Pi[y x^T] - E_q[y x^T]
fd = []
for h in [0.0, 0.5]:
    logw = h*(S2[:, None] + S2[None, :])
    for J0 in [1.5, 2.0]:
        for rep in range(2):
            Wm = J0*np.ones((2, 2)) + rng.normal(0, 0.15, (2, 2))
            for it in range(250): Wm = Wm - 0.5*grad_excl(Wm, logw, Y2, Y2)
            fd.append(dict(h=h, J0=J0, final_norm=float(np.linalg.norm(Wm)), Wfinal=Wm.round(3).tolist()))
print("full-W exclusive descent from perturbed symmetric starts (norm after 400 steps):",
      [(r['h'], r['J0'], round(r['final_norm'], 2)) for r in fd])
out['fullW_descent'] = fd
json.dump(out, open('prop11_rigid_check.json', 'w'), indent=1, default=float)

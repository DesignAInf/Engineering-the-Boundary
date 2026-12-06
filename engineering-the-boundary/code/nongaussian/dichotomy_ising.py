"""
dichotomy_ising.py -- homeostasis / isolation dichotomy beyond Gaussians:
binary pairwise (Ising) systems with exterior Y, boundary B, interior X, exact
enumeration.  Controllable couplings: the cross block J_YX.  Homeostat: the boundary
fields h_B and coupling J_BB are re-set after every step so that the boundary marginal
p(b) stays exactly at its initial value p0(b) (with n_B = 2 the functions 1, b1, b2,
b1 b2 span all functions on {-1,1}^2, so this regulation is exact and unique; it does
not touch p(y,x|b)).

Descents on J_YX (gradient steps, analytic score-identity gradients):
  hXB_free   h(X|B)              agent's own surprise about its interior, no homeostat
  hXB_reg    h(X|B)              with homeostat
  G_reg      I(Y;X|B)            with homeostat (Theorem 2 analogue)
  G_free     I(Y;X|B)            no homeostat
  H_free     h(Y,B,X)            joint entropy, no homeostat (Lemma 5 / Thm 3 analogue)
  HD_free    h(B)+Delta_excl     description free energy with the exclusive (mean-field)
                                  gap, no homeostat
  H_reg      h(Y,B,X)            with homeostat (= h(B0) + h(Y,X|B))
  HBX_free   h(B,X)              surprisal of the particular states, no homeostat
                                  (with the homeostat h(B,X) = h(B0) + h(X|B), i.e. hXB_reg)
"""
import json, time, sys
import numpy as np
from itertools import product
from scipy.special import logsumexp

class System:
    def __init__(self, nY, nB, nX):
        self.nY, self.nB, self.nX = nY, nB, nX; n = nY + nB + nX; self.n = n
        S = np.array(list(product([-1, 1], repeat=n)), float); self.S = S
        self.Y = list(range(nY)); self.B = list(range(nY, nY + nB)); self.X = list(range(nY + nB, n))
        def idx(cols):
            if not cols: return np.zeros(len(S), int)
            bits = ((S[:, cols] + 1) // 2).astype(int)
            return bits @ (2 ** np.arange(len(cols))[::-1])
        self.ix = {k: idx(c) for k, c in dict(Y=self.Y, B=self.B, X=self.X, YB=self.Y + self.B,
                   XB=self.X + self.B, YX=self.Y + self.X, YBX=list(range(n))).items()}
        self.F = np.stack([S[:, i] * S[:, j] for i in self.Y for j in self.X], 1)  # features y_i x_j
        Bc = np.array(list(product([-1, 1], repeat=nB)), float)
        self.Bc = Bc
        cols = [np.ones(len(Bc))] + [Bc[:, k] for k in range(nB)] + \
               [Bc[:, a] * Bc[:, b] for a in range(nB) for b in range(a + 1, nB)]
        self.Psi = np.stack(cols, 1)       # basis for regulation of the boundary marginal
        assert self.Psi.shape[0] == self.Psi.shape[1], 'exact homeostat needs n_B=2 (or 1)'
        self.nyc, self.nxc = 2 ** nY, 2 ** nX
        # state -> (b, y, x) indices for mean-field arrays
        self.iy, self.ib, self.ixx = self.ix['Y'], self.ix['B'], self.ix['X']
        self.OH = {k: np.eye(int(v.max()) + 1)[v] for k, v in self.ix.items()}   # one-hot (states x configs)
        nb = len(Bc)
        self.Fyx = np.zeros((nb, self.nyc, self.nxc, self.F.shape[1])); self.Fyx[self.ib, self.iy, self.ixx] = self.F

    def logw(self, h, J):
        return self.S @ h + 0.5 * np.sum((self.S @ J) * self.S, 1)

    def probs(self, h, J):
        l = self.logw(h, J); return np.exp(l - logsumexp(l))

    def marg(self, p, key):
        return p @ self.OH[key]

    def lnp(self, p, key):
        return np.log(self.marg(p, key)[self.ix[key]])

    def H(self, p, key): return float(-(p * self.lnp(p, key)).sum())

    def regulate(self, h, J, pb0):
        """Set h_B, J_BB so that p(b) = pb0 exactly."""
        h = h.copy(); J = J.copy(); B = self.B
        h[B] = 0; J[np.ix_(B, B)] = 0
        l0 = self.logw(h, J); m = l0.max()
        lz = np.log(np.exp(l0 - m) @ self.OH['B']) + m
        t = np.log(pb0) - lz
        coef = np.linalg.solve(self.Psi, t)
        for k, i in enumerate(B): h[i] = coef[1 + k]
        c = 1 + self.nB
        for a in range(self.nB):
            for b in range(a + 1, self.nB):
                J[B[a], B[b]] = J[B[b], B[a]] = coef[c]; c += 1
        return h, J

    # ---------- information quantities
    def quantities(self, p):
        H = {k: self.H(p, k) for k in ('Y', 'B', 'X', 'YB', 'XB', 'YX', 'YBX')}
        G = H['YB'] + H['XB'] - H['B'] - H['YBX']
        I = H['Y'] + H['X'] - H['YX']
        return dict(G=G, I=I, hXB=H['XB'] - H['B'], hXBY=H['YBX'] - H['YB'], hYBX=H['YBX'], hB=H['B'])

    # ---------- gradients (w.r.t. J_YX, flattened y-major)
    def cov(self, p, g):
        F = self.F; pg = p * g; return pg @ F - pg.sum() * (p @ F)

    def ccov(self, p, g):
        """E_b Cov(g, F | b)"""
        F = self.F; O = self.OH['B']; pb = p @ O
        Eg = ((p * g) @ O) / pb
        EF = (O.T @ (p[:, None] * F)) / pb[:, None]
        return (p * g) @ F - (pb * Eg) @ EF

    def grad(self, p, obj, mf=None):
        g = lambda k: -self.cov(p, self.lnp(p, k))
        if obj == 'hXB_free': return g('XB') - g('B')
        if obj == 'G_free': return g('YB') + g('XB') - g('B') - g('YBX')
        if obj == 'H_free': return g('YBX')
        if obj == 'HBX_free': return g('XB')
        lB = self.lnp(p, 'B')
        if obj == 'hXB_reg': return -self.ccov(p, self.lnp(p, 'XB') - lB)
        if obj == 'G_reg':
            return -self.ccov(p, self.lnp(p, 'YB') + self.lnp(p, 'XB') - lB - self.lnp(p, 'YBX'))
        if obj == 'H_reg': return -self.ccov(p, self.lnp(p, 'YBX') - lB)
        if obj == 'HD_free':
            D, gD, pb = mf
            F = self.F; ib = self.ib
            EF = (p[:, None] * F).sum(0)
            EFb = (self.OH['B'].T @ (p[:, None] * F)) / pb[:, None]
            return g('B') + (pb[:, None] * (EFb - EF) * D[:, None]).sum(0) + (pb[:, None] * gD).sum(0)
        if obj == 'D_reg':
            D, gD, pb = mf; return (pb[:, None] * gD).sum(0)
        raise ValueError(obj)

    # ---------- exclusive (block mean-field) gap per boundary state
    def mean_field(self, h, J, qy=None, qx=None, sweeps=200):
        l = self.logw(h, J); nb = len(self.Bc)
        Lb = np.full((nb, self.nyc, self.nxc), -np.inf)
        Lb[self.ib, self.iy, self.ixx] = l
        lnpb = Lb - logsumexp(Lb, axis=(1, 2), keepdims=True)          # ln p(y,x|b)
        pyx = np.exp(lnpb)
        def run(qy, qx):
            for _ in range(sweeps):
                qy = np.exp(np.einsum('byx,bx->by', lnpb, qx)); qy /= qy.sum(1, keepdims=True)
                qx = np.exp(np.einsum('byx,by->bx', lnpb, qy)); qx /= qx.sum(1, keepdims=True)
            D = np.einsum('by,bx,byx->b', qy, qx, np.log(qy)[:, :, None] + np.log(qx)[:, None, :] - lnpb)
            return D, qy, qx
        cands = []
        if qy is not None: cands.append(run(qy, qx))
        cands.append(run(pyx.sum(2), pyx.sum(1)))
        cands.append(run(np.full((nb, self.nyc), 1 / self.nyc), np.full((nb, self.nxc), 1 / self.nxc)))
        Ds = np.stack([c[0] for c in cands]); k = Ds.argmin(0)
        D = Ds[k, np.arange(nb)]; qy = np.stack([cands[k[b]][1][b] for b in range(nb)])
        qx = np.stack([cands[k[b]][2][b] for b in range(nb)])
        # envelope gradient: E_{p(.|b)} F - E_q F
        Fyx = self.Fyx; qq = qy[:, :, None] * qx[:, None, :]
        gD = np.einsum('byx,byxk->bk', pyx - qq, Fyx, optimize=True)
        return D, gD, qy, qx

def set_cross(sysm, J, w):
    J = J.copy(); k = 0
    for i in sysm.Y:
        for j in sysm.X:
            J[i, j] = J[j, i] = w[k]; k += 1
    return J

def get_cross(sysm, J): return np.array([J[i, j] for i in sysm.Y for j in sysm.X])

def make_system(sysm, rng):
    n = sysm.n
    A = rng.normal(0, 0.4, (n, n)); J = 0.5 * (A + A.T); np.fill_diagonal(J, 0)
    h = rng.normal(0, 0.2, n)
    w = rng.choice([-1, 1], len(sysm.Y) * len(sysm.X)) * rng.uniform(0.5, 0.9, len(sysm.Y) * len(sysm.X))
    return h, set_cross(sysm, J, w)

def descend(sysm, h0, J0, obj, lr=0.5, iters=3000, tol=1e-10, cap=25.0):
    reg = obj.endswith('_reg'); pb0 = sysm.marg(sysm.probs(h0, J0), 'B')
    h, J = h0.copy(), J0.copy(); qy = qx = None; traj = []
    for it in range(iters + 1):
        if reg: h, J = sysm.regulate(h, J, pb0)
        p = sysm.probs(h, J)
        mf = None
        if obj in ('HD_free', 'D_reg'):
            D, gD, qy, qx = sysm.mean_field(h, J, qy, qx, sweeps=15)
            mf = (D, gD, sysm.marg(p, 'B'))
        gr = sysm.grad(p, obj, mf)
        if it % 100 == 0 or it == iters:
            q = sysm.quantities(p); q['normJ'] = float(np.linalg.norm(get_cross(sysm, J))); q['it'] = it
            traj.append(q)
        if np.linalg.norm(gr) < tol or np.abs(get_cross(sysm, J)).max() > cap: break
        J = set_cross(sysm, J, get_cross(sysm, J) - lr * gr)
    if reg: h, J = sysm.regulate(h, J, pb0)
    return h, J, traj

def exact_blanket_reference(sysm, h, J, pb0=None):
    """I(Y;X) at J_YX = 0 (with the homeostat at pb0 if given)."""
    J0 = set_cross(sysm, J, np.zeros(len(sysm.Y) * len(sysm.X)))
    if pb0 is not None: h, J0 = sysm.regulate(h, J0, pb0)
    return sysm.quantities(sysm.probs(h, J0))['I']

def gradcheck(sysm, rng):
    h, J = make_system(sysm, rng); w = get_cross(sysm, J); err = {}; h0g, J0g = h, J
    pb0 = sysm.marg(sysm.probs(h, J), 'B')
    def val(obj, w_):
        J_ = set_cross(sysm, J0g, w_); h_ = h0g
        if obj.endswith('_reg'): h_, J_ = sysm.regulate(h, J_, pb0)
        p = sysm.probs(h_, J_); q = sysm.quantities(p)
        if obj.startswith('hXB'): return q['hXB']
        if obj.startswith('G'): return q['G']
        if obj.startswith('H_'): return q['hYBX']
        if obj == 'HBX_free': return q['hXB'] + q['hB']
        if obj == 'HD_free':
            D = sysm.mean_field(h_, J_)[0]; return q['hB'] + (sysm.marg(p, 'B') * D).sum()
        if obj == 'D_reg':
            return (sysm.marg(p, 'B') * sysm.mean_field(h_, J_)[0]).sum()
    for obj in OBJS + ['D_reg']:
        h, J = h0g, J0g
        if obj.endswith('_reg'): h, J = sysm.regulate(h, J, pb0)
        p = sysm.probs(h, J); mf = None
        if obj in ('HD_free', 'D_reg'):
            D, gD, _, _ = sysm.mean_field(h, J); mf = (D, gD, sysm.marg(p, 'B'))
        ga = sysm.grad(p, obj, mf); gn = np.zeros_like(ga); e = 1e-6
        for k in range(len(w)):
            wp = w.copy(); wp[k] += e; wm = w.copy(); wm[k] -= e
            gn[k] = (val(obj, wp) - val(obj, wm)) / (2 * e)
        err[obj] = float(np.abs(ga - gn).max())
    return err

OBJS = ['hXB_free', 'hXB_reg', 'G_reg', 'G_free', 'H_free', 'HD_free', 'H_reg', 'HBX_free']
import os
RUN_OBJS = os.environ.get('RUN_OBJS', ','.join(OBJS)).split(',')

def one_system(args):
    nY, nB, nX, seed, s, iters = args
    sysm = System(nY, nB, nX); rng = np.random.default_rng([seed, s])
    h0, J0 = make_system(sysm, rng); p0 = sysm.probs(h0, J0); pb0 = sysm.marg(p0, 'B')
    rec = dict(sys=s, init=sysm.quantities(p0), I0_free=exact_blanket_reference(sysm, h0, J0),
               I0_reg=exact_blanket_reference(sysm, h0, J0, pb0), normJ0=float(np.linalg.norm(get_cross(sysm, J0))))
    D0 = sysm.mean_field(h0, J0)[0]; rec['init']['Delta'] = float((pb0 * D0).sum())
    for obj in RUN_OBJS:
        h, J, traj = descend(sysm, h0, J0, obj, iters=iters)
        p = sysm.probs(h, J); q = sysm.quantities(p); pb = sysm.marg(p, 'B')
        q['Delta'] = float((pb * sysm.mean_field(h, J)[0]).sum())
        q['normJ'] = float(np.linalg.norm(get_cross(sysm, J)))
        q['TV_pb'] = float(0.5 * np.abs(pb - pb0).sum())
        q['I0_end'] = exact_blanket_reference(sysm, h, J, pb0 if obj.endswith('_reg') else None)
        q['iters'] = traj[-1]['it']; q['traj'] = traj
        rec[obj] = q
    return rec

def run(nY, nB, nX, nsys, seed, iters, pool):
    sysm = System(nY, nB, nX)
    out = dict(size=f'{nY}+{nB}+{nX}', seed=seed, gradcheck=gradcheck(sysm, np.random.default_rng(seed + 1)))
    print(out['size'], 'gradcheck', out['gradcheck'], flush=True)
    out['systems'] = pool.map(one_system, [(nY, nB, nX, seed, s, iters) for s in range(nsys)])
    return out

if __name__ == '__main__':
    from multiprocessing import Pool
    t0 = time.time(); nsys = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
    res = dict(lr=0.5, iters=iters, cap=25.0,
               generator='J=(A+A^T)/2, A_ij~N(0,0.4^2), zero diagonal; h~N(0,0.2^2); J_YX=+-U(0.5,0.9)')
    with Pool(int(os.environ.get('ETB_WORKERS', os.environ.get('NPROC', 3)))) as pool:
        res['2+2+2'] = run(2, 2, 2, nsys, 2026, iters, pool); print('t', time.time() - t0, flush=True)
        res['3+2+3'] = run(3, 2, 3, nsys, 2027, iters, pool); print('t', time.time() - t0, flush=True)
    json.dump(res, open(os.environ.get('OUT', 'dichotomy_ising_results.json'), 'w'), default=float)
    print('saved', time.time() - t0)

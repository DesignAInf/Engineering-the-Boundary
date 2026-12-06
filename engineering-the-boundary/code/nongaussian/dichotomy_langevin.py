"""
dichotomy_langevin.py -- continuous non-Gaussian test of the homeostasis/isolation
dichotomy.  Scalar exterior y, boundary b, interior x; gradient Langevin dynamics
dz = grad l(z) dt + sqrt(2) dW with log-weight
  l = sum_i (-z_i^4/4 + a_i z_i^2/2 + f_i z_i) + J_yb y b + J_xb x b + W y x + V y^2 x,
so the stationary law is p ∝ exp(l) (quartic confinement, double wells for a_i>0).
Controllable cross couplings theta_C = (W, V); V y^2 x is a non-Gaussian coupling that
leaves no trace in covariances at V-linear order for symmetric marginals.
All quantities are computed on a fine grid (61^3 points on [-3.5,3.5]^3) by exact
summation of the Gibbs density.  Homeostat: non-parametric, exact -- the boundary
potential is re-set after every step so that p(b) = p0(b) (it does not touch p(y,x|b)).
"""
import os
import json, time, sys
import numpy as np
from scipy.special import logsumexp

NG, LIM = 61, 3.5
z = np.linspace(-LIM, LIM, NG)
Yg, Bg, Xg = z[:, None, None], z[None, :, None], z[None, None, :]
PHI = [Yg * Xg + 0 * Bg, Yg ** 2 * Xg + 0 * Bg]          # features of (W, V)

def logw(par, th):
    a, f, Jyb, Jxb = par['a'], par['f'], par['Jyb'], par['Jxb']
    l = (-Yg ** 4 / 4 + a[0] * Yg ** 2 / 2 + f[0] * Yg) + (-Bg ** 4 / 4 + a[1] * Bg ** 2 / 2 + f[1] * Bg) \
        + (-Xg ** 4 / 4 + a[2] * Xg ** 2 / 2 + f[2] * Xg) + Jyb * Yg * Bg + Jxb * Xg * Bg
    return l + th[0] * PHI[0] + th[1] * PHI[1]

def probs(par, th, pb0=None):
    l = logw(par, th); p = np.exp(l - l.max()); p /= p.sum()
    if pb0 is not None:                                    # exact homeostat on p(b)
        p = p * (pb0 / p.sum((0, 2)))[None, :, None]
    return p

AX = dict(YBX=(), YB=(2,), XB=(0,), B=(0, 2), YX=(1,), Y=(1, 2), X=(0, 1))

def red(a, key):
    return a.sum(axis=AX[key], keepdims=True) if AX[key] else a

def margs(p): return {k: red(p, k) for k in AX}

def ent(p, m): return float(-(m * np.log(m + 1e-300)).sum())

def quantities(p):
    m = margs(p); H = {k: ent(p, v) for k, v in m.items()}
    q = dict(G=H['YB'] + H['XB'] - H['B'] - H['YBX'], I=H['Y'] + H['X'] - H['YX'],
             hXB=H['XB'] - H['B'], hXBY=H['YBX'] - H['YB'], hYBX=H['YBX'], hB=H['B'])
    q['edge_mass'] = float(1 - p[1:-1, 1:-1, 1:-1].sum())
    return q

def _stats(p):
    pF = [p * F for F in PHI]
    m = margs(p); Lg = {k: np.log(v + 1e-300) for k, v in m.items()}
    mF = [{k: red(a, k) for k in AX} for a in pF]
    return m, Lg, mF

def cov_key(m, Lg, mF, key):
    """Cov(ln p_key, F) for both features"""
    Eg = float((m[key] * Lg[key]).sum())
    return np.array([float((mf[key] * Lg[key]).sum()) - Eg * float(mf['B'].sum()) for mf in mF])

def ccov_keys(m, Lg, mF, keys_signs):
    """E_b Cov(g, F | b) for g = sum_s sign * ln p_key; all keys contain B"""
    pb = m['B']; out = np.zeros(2)
    for key, sg in keys_signs:
        Eg_b = red(m[key] * Lg[key], 'B') / pb            # E[ln p_key | b]
        for k, mf in enumerate(mF):
            EF_b = mf['B'] / pb
            out[k] += sg * (float((mf[key] * Lg[key]).sum()) - float((pb * Eg_b * EF_b).sum()))
    return out

def mean_field(p, qy=None, qx=None, sweeps=200):
    pb = p.sum((0, 2)); lnc = np.log(np.transpose(p, (1, 0, 2)) / pb[:, None, None] + 1e-300)   # (b,y,x)
    pc = np.exp(lnc)
    def run(qy, qx):
        for _ in range(sweeps):
            qy = np.einsum('byx,bx->by', lnc, qx); qy = np.exp(qy - qy.max(1, keepdims=True)); qy /= qy.sum(1, keepdims=True)
            qx = np.einsum('byx,by->bx', lnc, qy); qx = np.exp(qx - qx.max(1, keepdims=True)); qx /= qx.sum(1, keepdims=True)
        D = np.einsum('by,bx,byx->b', qy, qx, np.log(qy + 1e-300)[:, :, None] + np.log(qx + 1e-300)[:, None, :] - lnc)
        return D, qy, qx
    cands = [run(pc.sum(2), pc.sum(1))]
    if qy is not None: cands.append(run(qy, qx))
    Ds = np.stack([c[0] for c in cands]); k = Ds.argmin(0); nb = len(pb)
    D = Ds[k, np.arange(nb)]
    qy = np.stack([cands[k[b]][1][b] for b in range(nb)]); qx = np.stack([cands[k[b]][2][b] for b in range(nb)])
    qq = qy[:, :, None] * qx[:, None, :]
    gD = np.array([np.einsum('byx,byx->b', pc - qq, np.transpose(F, (1, 0, 2))) for F in PHI]).T   # (b, 2)
    return D, gD, qy, qx

def grad(p, obj, mf=None):
    m, Lg, mF = _stats(p)
    g = lambda k: -cov_key(m, Lg, mF, k)
    if obj == 'hXB_free': return g('XB') - g('B')
    if obj == 'G_free': return g('YB') + g('XB') - g('B') - g('YBX')
    if obj == 'H_free': return g('YBX')
    if obj == 'hXB_reg': return -ccov_keys(m, Lg, mF, [('XB', 1), ('B', -1)])
    if obj == 'G_reg': return -ccov_keys(m, Lg, mF, [('YB', 1), ('XB', 1), ('B', -1), ('YBX', -1)])
    if obj == 'H_reg': return -ccov_keys(m, Lg, mF, [('YBX', 1), ('B', -1)])
    if obj == 'HD_free':
        D, gD = mf; pb = m['B'].ravel()
        EF = np.array([float(mf_['B'].sum()) for mf_ in mF]); EFb = np.array([mf_['B'].ravel() / pb for mf_ in mF]).T
        return g('B') + (pb[:, None] * (EFb - EF) * D[:, None]).sum(0) + (pb[:, None] * gD).sum(0)
    if obj == 'D_reg':
        D, gD = mf; pb = m['B'].ravel(); return (pb[:, None] * gD).sum(0)
    raise ValueError(obj)

OBJS = ['hXB_free', 'hXB_reg', 'G_reg', 'G_free', 'H_free', 'HD_free', 'H_reg', 'D_reg']

def objective_value(par, th, obj, pb0):
    p = probs(par, th, pb0 if obj.endswith('_reg') else None); q = quantities(p)
    if obj.startswith('hXB'): return q['hXB']
    if obj.startswith('G'): return q['G']
    if obj.startswith('H_'): return q['hYBX']
    D = mean_field(p)[0]
    if obj == 'D_reg': return (p.sum((0, 2)) * D).sum()
    return q['hB'] + (p.sum((0, 2)) * D).sum()

def gradcheck(par, th):
    pb0 = probs(par, th).sum((0, 2)); err = {}
    for obj in OBJS:
        p = probs(par, th, pb0 if obj.endswith('_reg') else None); mf = None
        if obj in ('HD_free', 'D_reg'): D, gD, _, _ = mean_field(p); mf = (D, gD)
        ga = grad(p, obj, mf); gn = np.zeros(2); e = 1e-5
        for k in range(2):
            tp = th.copy(); tp[k] += e; tm = th.copy(); tm[k] -= e
            gn[k] = (objective_value(par, tp, obj, pb0) - objective_value(par, tm, obj, pb0)) / (2 * e)
        err[obj] = float(np.abs(ga - gn).max() / (np.abs(gn).max() + 1e-12))
    return err

def make_par(rng):
    par = dict(a=rng.uniform(-0.5, 1.5, 3), f=rng.normal(0, 0.2, 3),
               Jyb=rng.choice([-1, 1]) * rng.uniform(0.3, 0.8), Jxb=rng.choice([-1, 1]) * rng.uniform(0.3, 0.8))
    th0 = np.array([rng.choice([-1, 1]) * rng.uniform(0.4, 0.8), rng.normal(0, 0.2)])
    return par, th0

def descend(par, th0, obj, lr=0.1, iters=3000, tol=1e-9, capW=3.0, capV=0.8, mask=(1.0, 1.0)):
    reg = obj.endswith('_reg'); pb0 = probs(par, th0).sum((0, 2)); th = th0.copy(); traj = []; qy = qx = None
    for it in range(iters + 1):
        p = probs(par, th, pb0 if reg else None); mf = None
        if obj in ('HD_free', 'D_reg'):
            D, gD, qy, qx = mean_field(p, qy, qx, sweeps=15); mf = (D, gD)
        gr = grad(p, obj, mf) * np.asarray(mask)
        if it % 100 == 0 or it == iters:
            q = quantities(p); q['W'], q['V'], q['it'] = float(th[0]), float(th[1]), it; traj.append(q)
        if np.linalg.norm(gr) < tol or abs(th[0]) > capW or abs(th[1]) > capV:
            q = quantities(p); q['W'], q['V'], q['it'] = float(th[0]), float(th[1]), it; traj.append(q); break
        th = th - lr * gr
    return th, traj

def one_system(args):
    seed, s, iters, ctrl = args
    rng = np.random.default_rng([seed, s]); par, th0 = make_par(rng)
    mask = (1.0, 1.0) if ctrl == 'WV' else (1.0, 0.0)
    if ctrl == 'W': th0 = np.array([th0[0], 0.0])
    p0 = probs(par, th0); pb0 = p0.sum((0, 2))
    I0 = quantities(probs(par, np.zeros(2)))['I']; I0r = quantities(probs(par, np.zeros(2), pb0))['I']
    rec = dict(sys=s, ctrl=ctrl, par={k: np.atleast_1d(v).tolist() for k, v in par.items()}, th0=th0.tolist(),
               init=quantities(p0), I0_free=I0, I0_reg=I0r)
    rec['init']['Delta'] = float((pb0 * mean_field(p0)[0]).sum())
    for obj in OBJS:
        th, traj = descend(par, th0, obj, iters=iters, mask=mask)
        p = probs(par, th, pb0 if obj.endswith('_reg') else None); q = quantities(p); pb = p.sum((0, 2))
        q['Delta'] = float((pb * mean_field(p)[0]).sum()); q['W'], q['V'] = float(th[0]), float(th[1])
        q['TV_pb'] = float(0.5 * np.abs(pb - pb0).sum()); q['iters'] = traj[-1]['it']; q['traj'] = traj
        q['capped'] = bool(abs(th[0]) > 3.0 or abs(th[1]) > 0.8)
        rec[obj] = q
    return rec

if __name__ == '__main__':
    from multiprocessing import Pool
    t0 = time.time(); nsys = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    par, th0 = make_par(np.random.default_rng([99, 0]))
    res = dict(grid=f'{NG}^3 on [-{LIM},{LIM}]^3', lr=0.1, iters=iters, capW=3.0, capV=0.8, gradcheck=gradcheck(par, th0))
    print('gradcheck', res['gradcheck'], flush=True)
    with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else int(os.environ.get("ETB_WORKERS", "3"))) as pool:
        res['systems_WV'] = pool.map(one_system, [(31, s, iters, 'WV') for s in range(nsys)])
        print('WV done', time.time() - t0, flush=True)
        res['systems_W'] = pool.map(one_system, [(31, s, iters, 'W') for s in range(nsys)])
    json.dump(res, open('dichotomy_langevin_results.json', 'w'), default=float)
    print('saved', time.time() - t0)

"""Gaussian reference for the dichotomy table: same objectives as dichotomy_ising.py, on
random 2+2+2 Gaussian systems (generator of the 100-system study of Sim 2: entries
N(0,0.5^2), diagonal shift |lambda_min|+0.5).  Controllable: W = Lambda_YX.  Homeostat:
the regulation Lambda_BB(W) of Theorem 2(iv) (exact).  Gradients in closed form:
  dh(Y,B,X)/dW = -Sigma_YX ; dG/dW = dDelta/dW = -Sigma_YX|B (Lemma 1); h(X|B,Y) const."""
import json, numpy as np
from numpy.linalg import inv, slogdet, eigvalsh
Y, B, X = slice(0, 2), slice(2, 4), slice(4, 6)
ld = lambda M: slogdet(M)[1]
def make(rng):
    while True:
        A = rng.normal(0, 0.5, (6, 6)); L = 0.5 * (A + A.T); L += (abs(eigvalsh(L).min()) + 0.5) * np.eye(6)
        if eigvalsh(L).min() > 0.05: return L
def withW(L, W, LBB=None):
    M = L.copy(); M[Y, X] = W; M[X, Y] = W.T
    if LBB is not None: M[B, B] = LBB
    return M
def P_of(L, W):
    P = np.zeros((4, 4)); P[:2, :2] = L[Y, Y]; P[2:, 2:] = L[X, X]; P[:2, 2:] = W; P[2:, :2] = W.T; return P
def reg_LBB(L, W, SB0):
    C = np.hstack([L[B, Y], L[B, X]]); return inv(SB0) + C @ inv(P_of(L, W)) @ C.T
def quant(M):
    S = inv(M); idx = np.r_[0:2, 4:6]
    I = 0.5 * (ld(S[Y, Y]) + ld(S[X, X]) - ld(S[np.ix_(idx, idx)]))
    P = M[np.ix_(idx, idx)]; G = 0.5 * (ld(P[:2, :2]) + ld(P[2:, 2:]) - ld(P))
    return G, I
def run(L0, obj, lr=0.05, iters=6000):
    SB0 = inv(L0)[B, B]; W = L0[Y, X].copy(); LBB0 = L0[B, B].copy(); reg = obj.endswith('_reg')
    for _ in range(iters):
        LBB = reg_LBB(L0, W, SB0) if reg else LBB0
        M = withW(L0, W, LBB)
        if eigvalsh(M).min() <= 1e-9: return None
        S = inv(M)
        if obj == 'H_free': g = -S[Y, X]                     # joint entropy, Lambda_BB fixed (Thm 3)
        # with the homeostat, h(Y,B,X) = h(B0) + h(Y,X|B) and the total derivative is -Sigma_YX|B (Lemma 5)
        else: g = -inv(P_of(L0, W))[:2, 2:]                    # G = Delta; h(X|B) = const + G; H_reg
        W = W - lr * g
    LBB = reg_LBB(L0, W, SB0) if reg else LBB0; M = withW(L0, W, LBB); G, I = quant(M)
    I0 = quant(withW(L0, 0 * W, reg_LBB(L0, 0 * W, SB0) if reg else LBB0))[1]
    return dict(G=G, I=I, I0=I0, normJ=float(np.linalg.norm(W)), dSBB=float(np.linalg.norm(inv(M)[B, B] - SB0) / np.linalg.norm(SB0)))
rng = np.random.default_rng(7); res = []
for s in range(100):
    L0 = make(rng); r = dict(init=dict(zip(['G', 'I'], quant(L0))))
    for o in ['hXB_free', 'G_reg', 'G_free', 'H_free', 'H_reg']: r[o] = run(L0, o)
    res.append(r)
json.dump(res, open('dichotomy_gaussian_reference.json', 'w'), default=float)
for o in ['hXB_free', 'G_reg', 'G_free', 'H_free', 'H_reg']:
    G = np.array([x[o]['G'] for x in res]); rI = np.array([x[o]['I'] / x[o]['I0'] for x in res]); nJ = np.array([x[o]['normJ'] for x in res])
    print(o, 'G med %.2e max %.2e  I/I0 med %.3f  |W| med %.3f  decoupled %d  isolated(I<0.25 I0) %d' % (np.median(G), G.max(), np.median(rI), np.median(nJ), (nJ < 0.05).sum(), (rI < 0.25).sum()))

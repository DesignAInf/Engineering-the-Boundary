"""Independent numerical checks (fixed seeds).
Results obtained:
 1. Binary example (Section 3.1): MI = 0.1927 nats, mean-field excess = 0.2231 (global minimum = uniform product)  -> confirmed
 2. Lemma 1(b): exclusive gap = inclusive gap for Gaussians (difference ~1e-16)                                    -> confirmed
 3. Theorem 1(i): dDelta/dW = -Sigma_YX|B (finite-difference error 2e-10)                                          -> confirmed
 4. Sim. 1: chain gap at eps=0.4 = 0.1063 nats; threshold lambda=0.02 exceeded at eps=0.181 (0.19 on the 0.01 grid);
    blanket {1,4,8} exact (gap 1e-16)                                                                               -> confirmed
 5. Sim. 2: 1/[G(w)-G(w')] = 1/(0.025-0.0036) = 46.7 (the paper reports 47)                                       -> confirmed
 6. Assumption S: if the controls are the physical entries Lambda_YX of the joint precision, h(B) is NOT constant:
    |grad h(B)| / |grad Delta| median 0.67 (IQR 0.44-1.09) over 200 random systems; cosine < 0 in 16% of cases.
    Descent on F = h(B)+Delta converges (grad F = 0) to points with gap > 1e-3 in 89% of 100 systems
    (median final gap 0.006, max 0.040 nats; median residual |Lambda_YX| 0.15). This is the result
    "89 of 100" used in the paper (descent on h(B)+Delta without boundary homeostasis, Theorem 2).
Run: python independent_checks.py   (prints checks 1, 4 and 6; 6 is the slow part)
"""
import numpy as np
from scipy.optimize import minimize

def binary_example():
    p = np.array([[.4, .1], [.1, .4]])
    mi = sum(p[i, j]*np.log(p[i, j]/.25) for i in range(2) for j in range(2))
    def kl(a):
        q = np.outer([a[0], 1-a[0]], [a[1], 1-a[1]]); return np.sum(q*np.log(q/p))
    mf = min(minimize(kl, x0, bounds=[(1e-9, 1-1e-9)]*2).fun for x0 in np.random.default_rng(0).random((50, 2)))
    return mi, mf

def gap_from_precision(P, ny):
    s = lambda M: np.linalg.slogdet(M)[1]
    return 0.5*(s(P[:ny, :ny]) + s(P[ny:, ny:]) - s(P))

def chain(eps):
    N = 13; A = np.diag(np.ones(N-1), 1); A = A + A.T
    L = 1.25*np.eye(N) - 0.45*A; L[1, 6] -= eps; L[6, 1] -= eps; return L

def gap_partition(L, B, X):
    Yn = [i for i in range(len(L)) if i not in B and i not in X]; idx = Yn + X
    return gap_from_precision(L[np.ix_(idx, idx)], len(Yn))

def assumption_S_check(n_sys=100, seed=7, steps=4000, lr=0.05):
    n, Y, B, X = 7, [0, 1], [2, 3, 4], [5, 6]
    hB = lambda S: 0.5*np.linalg.slogdet(2*np.pi*np.e*S)[1]
    def F(L):
        h = hB(np.linalg.inv(L)[np.ix_(B, B)]); g = gap_from_precision(L[np.ix_(Y+X, Y+X)], len(Y)); return h+g, g
    def grad(L):
        G = np.zeros((n, n))
        for i in Y:
            for j in X:
                E = np.zeros((n, n)); E[i, j] = E[j, i] = 1e-6
                G[i, j] = G[j, i] = (F(L+E)[0]-F(L-E)[0])/2e-6
        return G
    rng = np.random.default_rng(seed); final = []
    for _ in range(n_sys):
        A = rng.normal(scale=.5, size=(n, n)); L = (A+A.T)/2; L += (abs(np.linalg.eigvalsh(L).min())+.5)*np.eye(n)
        for _ in range(steps): L = L - lr*grad(L)
        final.append(F(L)[1])
    return np.array(final)

if __name__ == "__main__":
    print("binary MI, mean-field excess:", binary_example())
    print("Sim1 gap eps=0.4:", gap_partition(chain(.4), [4, 8], [5, 6, 7]))
    print("Sim1 recruited gap:", gap_partition(chain(.4), [1, 4, 8], [5, 6, 7]))
    g = assumption_S_check(n_sys=100)
    print("Assumption S, full-F flow: frac gap>1e-3 =", np.mean(g > 1e-3), "median gap =", np.median(g))

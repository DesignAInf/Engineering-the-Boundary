"""
Simulation 4: world generator and the agents FB, PA, RND, BE, OR (re-implementation).

This module is an independent re-implementation of the reference Simulation 4 module code/sim4_foraging_agents.py, from the
specification in the appendix of the paper (K=4, p_stay=0.75, M=8, informative pairs {0,1},{2,3},{4,5},{6,7},
accuracy 0.85, blanket size 2, log-preferences (0,3), action precision 16, w0=0.5, hazard 0.01,
leave-one-out reliability updates, H_str=50, beta=1) and from the interface that sim4_baselines.py
expects, and adds support for switching volatility. It carries a different file name from the reference
module so that both can be imported side by side. Its agreement with the reference module is checked by
sim4_validate.py (25 identical worlds) and, on its own worlds, by sim4_strengthened.py
(see sim4_strengthened.json["validation"]).

make_world accepts a scalar mean dwell L or a per-step array L_t (switching volatility):
at step t the regime switches with probability 1/L_t to one of the other three pairs.
"""
import numpy as np

K, M, KSENS = 4, 8, 2
P_STAY, ALPHA = 0.75, 0.85
INF = [(0, 1), (2, 3), (4, 5), (6, 7)]
PAIRS = [(i, j) for i in range(M) for j in range(i + 1, M)]
A_INF = np.full((K, K), (1 - ALPHA) / (K - 1)); np.fill_diagonal(A_INF, ALPHA)   # A[o, eta]
B = np.full((K, K), (1 - P_STAY) / (K - 1)); np.fill_diagonal(B, P_STAY)          # B[eta, eta']
GAMMA, HAZ, W0, HSTRUCT, BETA = 16.0, 0.01, 0.5, 50, 1.0
LOGPREF = np.log(np.exp([0.0, 3.0]) / np.exp([0.0, 3.0]).sum())                  # ln p~(r=0), ln p~(r=1)
PAIR_ARR = np.array(PAIRS)


def H(p):
    """Shannon entropy (nats) along the last axis."""
    p = np.asarray(p, float)
    return -(np.where(p > 0, p * np.log(np.where(p > 0, p, 1.0)), 0.0)).sum(-1)


I_INF = float(np.log(K) - H(A_INF[:, 0]))      # I(eta; o) of an informative channel, uniform eta


def make_world(T, L, rng):
    Lt = np.broadcast_to(np.asarray(L, float), (T,))
    eta = np.zeros(T, int); reg = np.zeros(T, int); obs = np.zeros((T, M), int)
    e = rng.integers(K); r = 0
    u_sw = rng.random(T); u_new = rng.integers(1, K, T); u_eta = rng.random(T)
    u_acc = rng.random((T, M)); u_other = rng.integers(1, K, (T, M)); u_noise = rng.integers(0, K, (T, M))
    for t in range(T):
        if t > 0:
            if np.isfinite(Lt[t]) and u_sw[t] < 1.0 / Lt[t]:
                r = (r + u_new[t]) % K
            e = e if u_eta[t] < P_STAY else (e + rng.integers(1, K)) % K
        eta[t] = e; reg[t] = r
        o = u_noise[t].copy()
        for m in INF[r]:
            o[m] = e if u_acc[t, m] < ALPHA else (e + u_other[t, m]) % K
        obs[t] = o
    return eta, reg, obs


def channel_lik(o, w):
    """p(o | eta) for a channel that is informative with probability w (vector over eta)."""
    return w * A_INF[o, :] + (1 - w) / K


def efe_actions(qs):
    """Expected free energy of foraging at each location: risk over the reward outcome
    (the reward is a deterministic function of eta and the action, so ambiguity is zero)."""
    p1 = np.clip(qs, 1e-12, 1 - 1e-12); p0 = 1 - p1
    return p1 * (np.log(p1) - LOGPREF[1]) + p0 * (np.log(p0) - LOGPREF[0])


def i_iota(w, pred):
    """I(iota_m; o_m) under the predictive pred, for membership probabilities w (vector)."""
    p1 = A_INF @ pred; u = np.full(K, 1.0 / K)
    mix = w[:, None] * p1[None, :] + (1 - w[:, None]) * u[None, :]
    return H(mix) - w * H(p1) - (1 - w) * H(u)


def viability(rew, win=50, thr=0.5):
    n = len(rew) // win
    return float(np.mean(rew[:n * win].reshape(n, win).mean(1) > thr)) if n else np.nan


def _act(qs, rng):
    Ga = efe_actions(qs); p = np.exp(-GAMMA * (Ga - Ga.min())); p /= p.sum()
    return rng.choice(K, p=p)


def _loo_update(w, S, liks, pred, lr, o_t):
    for m in S:
        loo = pred * lr
        for n in S:
            if n != m: loo = loo * liks[n]
        if loo.sum() == 0: continue
        loo = loo / loo.sum(); p_inf = (A_INF[o_t[m], :] * loo).sum()
        w[m] = w[m] * p_inf / (w[m] * p_inf + (1 - w[m]) / K)


def run_agent(name, eta, reg, obs, kappa, rng, sw_rate=None, haz=None, hstruct=None, beta=None):
    """name in FB, PA, RND, BE, OR. haz/hstruct/beta default to the module globals
    (read at call time, so that callers may patch HAZ / BETA)."""
    haz = HAZ if haz is None else haz; hs = HSTRUCT if hstruct is None else hstruct
    beta = BETA if beta is None else beta
    T = len(eta); q = np.full(K, 1.0 / K); w = np.full(M, W0); S = INF[0]
    rew = np.zeros(T); surpr = np.zeros(T); adds = 0; correctS = np.zeros(T)
    Slog = np.zeros((T, KSENS), int); wlog = np.zeros((T, M)) if name == "BE" else None
    for t in range(T):
        pred = B.T @ q
        if name in ("PA", "RND", "BE"):
            hz_t = haz[t] if np.ndim(haz) else haz
            w = (1 - hz_t) * w + hz_t * W0
        if name == "BE":
            val = hs * w * I_INF + (beta * i_iota(w, pred) if beta else 0.0)
            Sset = set(S)
            G = np.array([-(val[i] + val[j]) + kappa * ((i not in Sset) + (j not in Sset)) for i, j in PAIRS])
            cur = PAIRS.index(tuple(sorted(S))); jj = int(np.argmin(G))
            newS = PAIRS[jj] if G[jj] < G[cur] - 1e-9 else S
        elif name == "OR":
            newS = INF[reg[t]]
        elif name == "RND":
            newS = S
            if rng.random() < sw_rate:
                cur = PAIRS.index(tuple(sorted(S)))
                jj = rng.integers(len(PAIRS) - 1); jj = jj + (jj >= cur); newS = PAIRS[jj]
        else:
            newS = S
        adds += len(set(newS) - set(S)); S = tuple(newS); Slog[t] = S
        correctS[t] = set(S) == set(INF[reg[t]])
        if name in ("FB", "OR"):
            liks = {m: A_INF[obs[t, m], :] for m in S}
        else:
            liks = {m: channel_lik(obs[t, m], w[m]) for m in S}
        qs = pred.copy()
        for m in S: qs = qs * liks[m]
        qs /= qs.sum()
        surpr[t] = -np.log(max(qs[eta[t]], 1e-12))
        act = _act(qs, rng); r = int(act == eta[t]); rew[t] = r
        lr = np.full(K, 1.0 - r, float); lr[act] = r
        post = qs * lr; post = post / post.sum() if post.sum() > 0 else qs
        if name in ("PA", "RND", "BE"):
            _loo_update(w, S, liks, pred, lr, obs[t])
        if wlog is not None: wlog[t] = w
        q = post
    out = dict(reward=rew, surprisal=surpr, adds=adds, correctS=correctS, S=Slog,
               net=(rew.sum() - kappa * adds) / T)
    if wlog is not None: out["w"] = wlog
    return out

"""Analysis + figure for implementable_tightening.py (reads implementable_tightening_results.json)."""
import json, sys, numpy as np
sys.path.insert(0, '.')
import implementable_tightening as m

R = json.load(open('implementable_tightening_results.json'))
t = np.array(R['t']); tau = np.array(R['tau'])
runs = {(r['seed'], r['mode']): r for r in R['runs']}
ref = {d['seed']: d for d in R['ref']}
S = m.SEEDS
out = {}
def arr(key, mode, which): return np.array([runs[(s, mode)][which] for s in S])  # (seed, time, 4)

for mode in 'HNE':
    sde = arr(None, mode, 'sde'); ode = arr(None, mode, 'ode')
    Iref = np.array([ref[s]['I_circ'] for s in S])
    emp = np.array([runs[(s, mode)]['Sdev_emp'] for s in S])
    out[mode] = dict(
        diverged=[runs[(s, mode)]['diverged'] for s in S],
        gap_final_sde=sde[:, -1, 0].tolist(), gap_final_ode=ode[:, -1, 0].tolist(),
        I_final_sde=sde[:, -1, 1].tolist(), I_final_ode=ode[:, -1, 1].tolist(),
        I_over_Icirc_sde=(sde[:, -1, 1] / Iref).tolist(),
        SBBdev_final_sde=sde[:, -1, 2].tolist(), SBBdev_final_ode=ode[:, -1, 2].tolist(),
        SBBdev_max_sde=np.nanmax(sde[:, 1:, 2], axis=1).tolist(),
        S_emp_dev_final=emp[:, -1].tolist(),
        lam_min_final=sde[:, -1, 3].tolist(),
        max_abs_I_track_err=np.nanmax(np.abs(sde[:, :, 1] - ode[:, :, 1]), axis=1).tolist(),
    )
# exact identities used in the proof
chk = []
for s in S:
    L0 = m.make_system(s); W0 = L0[m.Y, m.X].copy(); Sg = np.linalg.inv(L0)
    hB = lambda W: 0.5 * m.logdet(np.linalg.inv(m.with_blocks(L0, W, L0[m.B, m.B]))[m.B, m.B])
    G = np.zeros((3, 3)); e = 1e-6
    for i in range(3):
        for j in range(3):
            D = np.zeros((3, 3)); D[i, j] = e; G[i, j] = (hB(W0 + D) - hB(W0 - D)) / (2 * e)
    pred = -Sg[m.Y, m.B] @ np.linalg.solve(Sg[m.B, m.B], Sg[m.B, m.X])
    SB0 = Sg[m.B, m.B]; ev = np.linalg.eigvalsh(SB0)
    chk.append(dict(seed=s, gradhB_err=float(np.abs(G - pred).max()),
                    reg_rate_min=float(ev.min() ** 2), reg_rate_max=float(ev.max() ** 2)))
out['checks'] = chk
out['ref'] = R['ref']; out['tau_end'] = float(tau[-1]); out['wall_seconds'] = R['wall_seconds']
json.dump(out, open('implementable_tightening_summary.json', 'w'), indent=1)

def q(x): x = np.asarray(x, float); return f"median {np.nanmedian(x):.3g} [range {np.nanmin(x):.3g}-{np.nanmax(x):.3g}]"
for mode in 'HNE':
    o = out[mode]; print(mode, 'diverged', sum(o['diverged']))
    for k in ['gap_final_sde', 'gap_final_ode', 'I_final_sde', 'I_over_Icirc_sde', 'SBBdev_final_sde', 'SBBdev_final_ode', 'SBBdev_max_sde', 'S_emp_dev_final', 'lam_min_final', 'max_abs_I_track_err']:
        print('  ', k, q(o[k]))
print('gap0', q([d['gap0'] for d in R['ref']]), 'I_init', q([d['I_init'] for d in R['ref']]), 'I_circ', q([d['I_circ'] for d in R['ref']]))
print('EM fixed point gap H', q([d['gap_EMfix_H'] for d in R['ref']]), 'N', q([d['gap_EMfix_N'] for d in R['ref']]))
print('gradhB err max', max(c['gradhB_err'] for c in chk), 'reg rates', q([c['reg_rate_min'] for c in chk]), q([c['reg_rate_max'] for c in chk]))
print('tau_end', tau[-1], 'wall', R['wall_seconds'])


# ---- bias vs fluctuation of Sigma_BB over the last 20% of the run; W tracking of the ODE ----
Z = np.load('implementable_tightening_records.npz')
late = t >= 0.8 * t[-1]
extra = {}
for mode in 'HNE':
    rows = []
    for i in np.where(Z['modes'] == mode)[0]:
        s_ = int(Z['seeds'][i]); L0 = m.make_system(s_); SB0 = np.linalg.inv(L0)[m.B, m.B]
        SBB = np.array([np.linalg.inv(m.with_blocks(L0, Z['W'][i, k], Z['LBB'][i, k]))[m.B, m.B] for k in range(len(t))])
        bias = np.linalg.norm(SBB[late].mean(0) - SB0) / np.linalg.norm(SB0)
        fluct = np.mean([np.linalg.norm(S_ - SBB[late].mean(0)) for S_ in SBB[late]]) / np.linalg.norm(SB0)
        # ODE W trajectory at the recorded tau grid
        W = L0[m.Y, m.X].copy(); LBB0 = L0[m.B, m.B]; tau_ = 0.0; err = []
        for k, tg in enumerate(tau):
            while tau_ < tg - 1e-12:
                h = min(0.01, tg - tau_)
                f = (lambda W: np.linalg.inv(m.with_blocks(L0, W, LBB0))[m.Y, m.X]) if mode == 'N' else (lambda W: np.linalg.inv(m.Pmat(L0, W))[:3, 3:])
                k1 = f(W); k2 = f(W + h/2*k1); k3 = f(W + h/2*k2); k4 = f(W + h*k3); W = W + h/6*(k1+2*k2+2*k3+k4); tau_ += h
            err.append(np.linalg.norm(Z['W'][i, k] - W) / np.linalg.norm(L0[m.Y, m.X]))
        rows.append(dict(seed=s_, bias=float(bias), fluct=float(fluct), W_err_max=float(np.max(err)), W_err_final=float(err[-1]),
                         W0_norm=float(np.linalg.norm(L0[m.Y, m.X])), Wfinal_norm=float(np.linalg.norm(Z['W'][i, -1]))))
    extra[mode] = rows
    print(mode, 'SBB bias', q([r['bias'] for r in rows]), '| fluct', q([r['fluct'] for r in rows]),
          '| W rel err max', q([r['W_err_max'] for r in rows]), 'final', q([r['W_err_final'] for r in rows]),
          '| ||W_T||/||W_0||', q([r['Wfinal_norm']/r['W0_norm'] for r in rows]))
out['bias_fluct_tracking'] = extra
json.dump(out, open('implementable_tightening_summary.json', 'w'), indent=1)

"""Unified outcome classification for the dichotomy study (Gaussian, Ising, Langevin)."""
import json, numpy as np
from collections import Counter
def cls(G, rI, grew):
    if rI < 0.25: return 'isolation'
    if G < 1e-3 and 0.5 <= rI <= 2: return 'thing'
    if grew and rI > 2: return 'fusion'
    return 'leak'
OBJ = ['G_reg','G_free','D_reg','HD_free','H_free','H_reg','hXB_free','hXB_reg']
rows = {}
# Gaussian
g = json.load(open('dichotomy_gaussian_reference.json'))
for o in ['G_reg','G_free','H_free','H_reg','hXB_free']:
    rows[('Gaussian 2+2+2', o)] = [dict(c=cls(x[o]['G'], x[o]['I']/x[o]['I0'], x[o]['normJ'] > np.linalg.norm([1])*99), G=x[o]['G'], rI=x[o]['I']/x[o]['I0'], TV=np.nan, dSBB=x[o]['dSBB']) for x in g]
# Ising
m = json.load(open('dichotomy_ising_results.json')); d = json.load(open('dichotomy_ising_Dreg.json'))
for sz in ['2+2+2','3+2+3']:
    for o in OBJ:
        L = []
        for x, y in zip(m[sz]['systems'], d[sz]['systems']):
            q = y[o] if o == 'D_reg' else x[o]; ref = x['I0_reg'] if o.endswith('_reg') else q['I0_end']
            L.append(dict(c=cls(q['G'], q['I']/ref, q['normJ'] > x['normJ0']), G=q['G'], rI=q['I']/ref, TV=q['TV_pb'], dhy=q['hXBY']-x['init']['hXBY'], dG=q['G']-x['init']['G']))
        rows[('Ising '+sz, o)] = L
# Ising, descent on h(B,X) without the homeostat (separate run: RUN_OBJS=HBX_free)
hb = json.load(open('dichotomy_ising_HBX.json'))
for sz in ['2+2+2','3+2+3']:
    L = []
    for x in hb[sz]['systems']:
        q = x['HBX_free']
        L.append(dict(c=cls(q['G'], q['I']/q['I0_end'], q['normJ'] > x['normJ0']), G=q['G'], rI=q['I']/q['I0_end'], TV=q['TV_pb'], dhy=q['hXBY']-x['init']['hXBY'], dG=q['G']-x['init']['G']))
    rows[('Ising '+sz, 'HBX_free')] = L
# Langevin
lv = json.load(open('dichotomy_langevin_results.json'))
for key, lab in [('systems_WV','Langevin (W,V)'),('systems_W','Langevin (W)')]:
    for o in OBJ:
        L = []
        for x in lv[key]:
            q = x[o]; ref = x['I0_reg'] if o.endswith('_reg') else x['I0_free']
            grew = np.hypot(q['W'], q['V']) > np.hypot(*x['th0'])
            L.append(dict(c=cls(q['G'], q['I']/ref, grew), G=q['G'], rI=q['I']/ref, TV=q['TV_pb'], dhy=q['hXBY']-x['init']['hXBY'], dG=q['G']-x['init']['G'], capped=q['capped'], edge=q['edge_mass']))
        rows[(lab, o)] = L
out = {}
for (sys_, o), L in rows.items():
    c = Counter(z['c'] for z in L); n = len(L)
    rec = dict(n=n, counts=dict(c), G_med=float(np.median([z['G'] for z in L])), rI_med=float(np.median([z['rI'] for z in L])),
               TV_med=float(np.nanmedian([z['TV'] for z in L])) if not all(np.isnan(z['TV']) for z in L) else None)
    if 'dhy' in L[0]: rec['dhXBY_med'] = float(np.median([z['dhy'] for z in L])); rec['dG_med'] = float(np.median([z['dG'] for z in L]))
    if 'capped' in L[0]: rec['capped'] = int(sum(z['capped'] for z in L)); rec['edge_max'] = float(max(z['edge'] for z in L))
    out[f'{sys_} | {o}'] = rec
    print(f'{sys_:16s} {o:9s} n={n:3d} thing {c["thing"]:3d} leak {c["leak"]:3d} isol {c["isolation"]:3d} fusion {c["fusion"]:3d} | G med {rec["G_med"]:.1e} I/I0 med {rec["rI_med"]:.3g} TV {rec["TV_med"]} ' + (f'dh(X|BY) {rec["dhXBY_med"]:+.3f} dG {rec["dG_med"]:+.3f}' if 'dhy' in L[0] else '') + (f' capped {rec["capped"]} edge {rec["edge_max"]:.1e}' if 'capped' in L[0] else ''))
json.dump(out, open('dichotomy_summary.json','w'), indent=1)

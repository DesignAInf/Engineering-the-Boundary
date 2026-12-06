import json, numpy as np, sys
sys.path.insert(0,'.')
from thermo_measured import sim1_random
r=json.load(open('thermo_measured_results.json')); T=np.array(r['taus'])
print('n sim1 retained', len(sim1_random()), 'breached', len(r['sim1_random']))
def summ(lst, taus, label):
    g=np.array([x['gap'] for x in lst])
    print(f'== {label}: n={len(g)} gap median {np.median(g):.4g} range {g.min():.3g}-{g.max():.3g}')
    for nm in ['meanpres','naive']:
        W=np.array([x[nm]['W_tot'] for x in lst]); KL=np.array([x[nm]['KL_target'] for x in lst])
        rat=W/g[:,None]
        print(nm,'KL/gap median %.4f range %.4f-%.4f'%(np.median(KL/g),(KL/g).min(),(KL/g).max()))
        print('  W/gap median per tau', dict(zip(taus, np.round(np.median(rat,0),4))))
        print('  W/gap max per tau', dict(zip(taus, np.round(rat.max(0),4))), ' min', dict(zip(taus, np.round(rat.min(0),4))))
        print('  min(W-KL) over all', (W-KL[:,None]).min())
        Fr=np.array([x[nm]['Frev_field_kept'] for x in lst]); print('  Frev(field kept)/gap median %.4f range %.4f %.4f; frac<1: %.3f'%(np.median(Fr/g),(Fr/g).min(),(Fr/g).max(),np.mean(Fr<g)))
    # tau*(W-gap) at largest taus
    W=np.array([x['meanpres']['W_tot'] for x in lst]);
    c=(W[:,-1]-g)*taus[-1]; w2=np.array([x['W2sq_qstar'] for x in lst])
    print('  tau*(W_mp - gap) at tau max / W2^2: median %.3f range %.3f-%.3f'%(np.median(c/w2),(c/w2).min(),(c/w2).max()))
    print('  W(0)/gap median %.3f'%np.median(W[:,0]/g))
    if 'optimal' in lst[0]:
        O=np.array([[np.nan if v is None else v for v in x['optimal']] for x in lst]); Gd=np.array([[np.nan if v is None else v for v in x['geodesic']] for x in lst])
        print('  optimal/gap median', dict(zip(taus[1:], np.round(np.nanmedian(O/g[:,None],0)[1:],4))))
        print('  geodesic/gap median', dict(zip(taus[1:], np.round(np.nanmedian(Gd/g[:,None],0)[1:],4))))
        print('  min(optimal-gap)', np.nanmin(O-g[:,None]), ' max(optimal-geodesic)', np.nanmax(O-Gd))
        print('  meanpres ramp / optimal median', dict(zip(taus[1:], np.round(np.nanmedian(W[:,1:]/O[:,1:],0),3))))
    pr=np.array([x['path_rate_closed'] for x in lst]); gc=np.array([x['girsanov_cancel'] for x in lst]); gs=np.array([x['girsanov_stiff'] for x in lst])
    print('  path rate median %.4g; stiff-path max abs %.2e; cancel/path median %.4f max %.4f min %.4f'%(np.median(pr),np.abs(gs-pr).max(),np.median(gc/pr),(gc/pr).max(),(gc/pr).min()))
    ep=np.array([[x['EP_natural'],x['EP_cancel'],x['EP_stiff']] for x in lst]); print('  EP max abs (nat,cancel,stiff)', np.abs(ep).max(0))
    print('  path rate / gap median %.3f'%np.median(pr/g))
summ(r['sim2'], list(T), 'Sim2 3+3+3 (108)')
summ(r['sim2'][:8], list(T), 'Sim2 implementable 8')
summ(r['chain'], list(T), 'chain')
summ(r['sim1_random'], [0,1,10,100], 'Sim1 random')
for x in r['chain']: print('chain eps',x['eps'],'gap',round(x['gap'],5),'Wmp(1000)',round(x['meanpres']['W_tot'][-1],5),'naive KL',round(x['naive']['KL_target'],5),'W2',round(x['W2sq_qstar'],4))
ns=r['ness']; 
for a in [0.25,0.5,1.0]:
    L=[x for x in ns if x['a']==a]; g=np.array([x['gap_stationary'] for x in L]); e=np.array([x['EP_natural'] for x in L]); ed=np.array([x['EP_decoupled'] for x in L]); gc=np.array([x['girsanov_cancel'] for x in L]); pr=np.array([x['path_gap_rate'] for x in L])
    print('NESS a=%.2f n=%d gap med %.3f EPnat med %.3f (min %.3f) EPdec max %.1e girs/path min %.3f med %.3f'%(a,len(L),np.median(g),np.median(e),e.min(),np.abs(ed).max(),(gc/pr).min(),np.median(gc/pr)))
print(r['checks'])

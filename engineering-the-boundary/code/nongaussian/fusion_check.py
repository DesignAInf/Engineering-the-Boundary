"""Check of the fusion-ray proposition: along J_YX = t e_1 v^T, h(X|B) -> H(Y_1|B)_inf <= ln 2."""
import sys, json, numpy as np; sys.path.insert(0,'.')
from dichotomy_ising import System, make_system, set_cross, get_cross
out={}
for sz,seed in [((2,2,2),2026),((3,2,3),2027)]:
    s=System(*sz); nY,nB,nX=sz; rec=[]
    for k in range(100):
        rng=np.random.default_rng([seed,k]); h0,J0=make_system(s,rng)
        pb0=s.marg(s.probs(h0,J0),'B')
        J00=set_cross(s,J0,np.zeros(nY*nX)); q0=s.quantities(s.probs(h0,J00))
        best=None
        for v in [np.array(b) for b in np.ndindex(*(2,)*nX)]:
            v=2*v-1.0; w=np.zeros((nY,nX)); w[0]=v
            vals=[]
            for t in [5,10,20,40]:
                p=s.probs(h0,set_cross(s,J0,t*w.ravel())); q=s.quantities(p); vals.append(q['hXB'])
            pY1B=None
            if best is None or vals[-1]<best[-1]: best=vals
        rec.append(dict(hXB_exact=q0['hXB'],hXB_ray=best))
    a=np.array([r['hXB_exact'] for r in rec]); b=np.array([r['hXB_ray'][-1] for r in rec])
    print(sz,'h(X|B) at J_YX=0 median %.3f, frac > ln2: %.2f; ray limit (t=40) median %.3f max %.3f; frac ray < exact %.2f'%(np.median(a),np.mean(a>np.log(2)),np.median(b),b.max(),np.mean(b<a)))
    out['%d+%d+%d'%sz]=rec
json.dump(out,open('fusion_ray_check.json','w'))

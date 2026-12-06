"""Numerical checks: Prop. 3 (predictive surcharge), Lemma 4 and Thms. 1(iv)/2 (homeostatic tightening vs isolation),
Prop. 9 (structural flow) and the controlled test of Thm. 5 (structural horizon, 200 runs x 8 regime lengths).
Run: python strengthening_checks.py   (about 15 s on one core)
Prints the numbers and writes them to results/strengthening_checks.json (directory overridable with ETB_RESDIR).
It draws no figure: fig_horizon.pdf is drawn by figures/plot_fig_horizon.py."""
import numpy as np, json, os
RES = {}
from scipy.integrate import solve_ivp
from scipy.special import logsumexp
ld=lambda M: np.linalg.slogdet(M)[1]; ix=np.ix_
Y,B,X=[0,1,2],[3,4,5],[6,7,8]
rng=np.random.default_rng(11)
def rand_sys(n=9,scale=.45):
    A=rng.normal(scale=scale,size=(n,n));L=(A+A.T)/2;return L+(abs(np.linalg.eigvalsh(L).min())+0.6)*np.eye(n)
def stats(L):
    S=np.linalg.inv(L);P=L[ix(Y+X,Y+X)];Sc=np.linalg.inv(P)
    return dict(S=S,gap=0.5*(ld(L[ix(Y,Y)])+ld(L[ix(X,X)])-ld(P)),hB=0.5*ld(2*np.pi*np.e*S[ix(B,B)]),
                hZ=0.5*ld(2*np.pi*np.e*S),MI=0.5*(ld(S[ix(Y,Y)])+ld(S[ix(X,X)])-ld(S[ix(Y+X,Y+X)])),
                SYX=S[ix(Y,X)],SYXc=Sc[:3,3:])
def setW(L,W): L=L.copy();L[ix(Y,X)]=W;L[ix(X,Y)]=W.T;return L
# ---- Proposition 3 (predictive surcharge)
errA=[]
for t in range(100):
    L=rand_sys();S=np.linalg.inv(L)
    H1=0.5*ld(2*np.pi*np.e*(S[ix(X,X)]-S[ix(X,B)]@np.linalg.solve(S[ix(B,B)],S[ix(B,X)])))
    errA.append(H1-0.5*ld(2*np.pi*np.e*np.linalg.inv(L[ix(X,X)]))-stats(L)['gap'])
print("Prop3: max error",max(np.abs(errA))); RES["prop3_max_error"]=float(max(np.abs(errA)))
L=rand_sys();S=np.linalg.inv(L);z=rng.multivariate_normal(np.zeros(9),S,size=200000)
xb,bb=z[:,X],z[:,B];Bt=np.linalg.solve(S[ix(B,B)],S[ix(B,X)]);Cc=S[ix(X,X)]-S[ix(X,B)]@Bt
def logloss(Bm,Cm):
    r=xb-bb@Bm;Ci=np.linalg.inv(Cm);return np.mean(0.5*np.einsum('ij,jk,ik->i',r,Ci,r))+0.5*ld(2*np.pi*Cm)
H0=0.5*ld(2*np.pi*np.e*np.linalg.inv(L[ix(X,X)]))
_v=(logloss(Bt,Cc)-H0,stats(L)['gap'],logloss(Bt*0.7,Cc*1.3)-H0)
print("Prop3 MC: optimal excess %.4f  G %.4f  misspecified %.4f"%_v)
RES["prop3_mc"]=dict(optimal_excess=float(_v[0]),G=float(_v[1]),misspecified_excess=float(_v[2]))
# ---- Lemma 4 and Theorem 2 (isolation)
L0=rand_sys();consts=[]
for t in range(20):
    W=rng.normal(scale=.1,size=(3,3));Lw=setW(L0,W)
    if np.linalg.eigvalsh(Lw).min()<=0: continue
    s=stats(Lw);consts.append(s['hB']+s['gap']-s['hZ'])
print("Lemma4: spread",np.ptp(consts)); RES["lemma4_spread"]=float(np.ptp(consts))
W=np.zeros((3,3))
for it in range(20000): W=W+0.05*stats(setW(L0,W))['SYX']
s=stats(setW(L0,W));s0=stats(setW(L0,np.zeros((3,3))))
print("Thm2: |Sigma_YX| %.1e  MI %.2e  gap %.4f  I0 %.4f"%(np.abs(s['SYX']).max(),s['MI'],s['gap'],s0['MI']))
RES["thm2_isolation"]=dict(max_abs_Sigma_YX=float(np.abs(s['SYX']).max()),MI=float(s['MI']),gap=float(s['gap']),I0=float(s0['MI']))
# ---- Theorem 1(iv) (homeostatic tightening)
L1=setW(L0,rng.normal(scale=.25,size=(3,3)));SBB0=np.linalg.inv(L1)[ix(B,B)]
def comp(L,W):
    L=setW(L,W);P=L[ix(Y+X,Y+X)];LBo=L[ix(B,Y+X)];L[ix(B,B)]=np.linalg.inv(SBB0)+LBo@np.linalg.solve(P,LBo.T);return L
def flow(homeo,dt=0.02,n=6001):
    W=L1[ix(Y,X)].copy();out=[];mx=0;me=np.inf
    for it in range(n):
        Lc=comp(L1,W) if homeo else setW(L1,W);s=stats(Lc)
        mx=max(mx,np.abs(s['S'][ix(B,B)]-SBB0).max()) if homeo else mx;me=min(me,np.linalg.eigvalsh(Lc).min())
        if it%20==0: out.append((it*dt,s['gap'],s['MI']))
        W=W+dt*(s['SYXc'] if homeo else s['SYX'])
    return np.array(out),mx,me
FU,_,_=flow(False);FH,mx,me=flow(True)
_Ic=stats(comp(L1,np.zeros((3,3))))['MI']
print("Thm1(iv): gap %.3f -> %.1e at t=120; MI -> %.4f (I_circ %.4f); max|dSigma_BB| %.1e; min eig %.2f"%(
      FH[0,1],FH[-1,1],FH[-1,2],_Ic,mx,me))
print("        unregulated: gap -> %.4f, MI -> %.1e"%(FU[-1,1],FU[-1,2]))
RES["thm1iv_homeostatic_tightening"]=dict(gap_initial=float(FH[0,1]),gap_t120=float(FH[-1,1]),MI_t120=float(FH[-1,2]),I_circ=float(_Ic),
      max_abs_dSigma_BB=float(mx),min_eig=float(me),unregulated_gap_t120=float(FU[-1,1]),unregulated_MI_t120=float(FU[-1,2]))
# ---- Proposition 9 (structural flow: Bayesian redrawing as natural-gradient free-energy descent)
r5=np.random.default_rng(5);m=64
Fw=r5.gamma(2,3,size=m);lp=np.log(r5.dirichlet(np.ones(m)));lq0=np.log(r5.dirichlet(np.ones(m)))
FBE=-logsumexp(lp-Fw);lqs=lp-Fw+FBE
def rhs(t,lq): w=np.exp(lq-logsumexp(lq));phi=Fw+lq-lp;return -(phi-np.sum(w*phi))
sol=solve_ivp(rhs,[0,12],lq0,t_eval=np.linspace(0,12,121),rtol=1e-10,atol=1e-12,method='DOP853')
errs=[];Fs=[];kls=[];dF=[]
for k,t in enumerate(sol.t):
    lq=sol.y[:,k]-logsumexp(sol.y[:,k]);a=np.exp(-t);lc=a*lq0+(1-a)*lqs;lc-=logsumexp(lc)
    q=np.exp(lq);phi=Fw+lq-lp;errs.append(np.abs(lq-lc).max());Fs.append(np.sum(q*phi));kls.append(np.sum(q*(lq-lqs)))
    dF.append(-np.sum(q*(phi-np.sum(q*phi))**2))
Fs=np.array(Fs);g=np.gradient(Fs,sol.t);dF=np.array(dF)
_p=(max(errs),np.abs(Fs-FBE-np.array(kls)).max(),np.all(np.diff(Fs)<=1e-10),np.max(np.abs(g[5:-5]-dF[5:-5])/np.abs(dF[5:-5])))
print("Prop9: closed form err %.1e; |F-FBE-KL| %.1e; monotone %s; dF/dt rel err %.3f"%_p)
RES["prop9_structural_flow"]=dict(closed_form_err=float(_p[0]),max_abs_F_minus_FBE_minus_KL=float(_p[1]),monotone=bool(_p[2]),dFdt_rel_err=float(_p[3]))
# ---- Theorem 5 controlled test (8 partitions)
from scipy.optimize import brentq
def runM(L,M=8,T=20000,R=200,mu=.6,h=6.,C=20.,delta=1.,seed=0):
    g=np.random.default_rng(seed);nreg=int(np.ceil(T/L));opt=np.zeros((R,nreg),int)
    for j in range(1,nreg): opt[:,j]=(opt[:,j-1]+g.integers(1,M,size=R))%M
    held=np.zeros(R,int);S=np.zeros((R,M));cost=np.zeros(R);nsw=np.zeros(R);nfa=np.zeros(R);fb=np.zeros(R)
    taus=[];tau=np.zeros(R);inst=np.ones(R,bool);Ecount=np.zeros(L);nE=0;ar=np.arange(R)
    def step(held,S,x):
        mask=np.ones_like(S,bool);mask[ar,held]=False
        S=np.where(mask,np.maximum(0,S+mu*(x-mu/2)),0.);best=S.argmax(1);al=S[ar,best]>=h
        return np.where(al,best,held),np.where(al[:,None],0.,S),al
    for k in range(T):
        j=k//L;o=opt[:,j]
        if k%L==0 and k>0:
            taus.append(np.where(inst,tau,L));tau=np.zeros(R);inst=(held==o)
            hs,Ss=held.copy(),S.copy();ever=np.zeros(R,bool);oprev=opt[:,j-1];nE+=1
        x=g.normal(0,1,size=(R,M));x[ar,o]+=mu
        if j>0:
            xs=g.normal(0,1,size=(R,M));xs[ar,oprev]+=mu;hs,Ss,_=step(hs,Ss,xs);ever|=(hs==o);Ecount[k%L]+=ever.sum()
        held,S,al=step(held,S,x);cost+=C*al+delta*(held!=o);nsw+=al;nfa+=al&(held!=o);fb+=delta*(o!=0)
        tau+=~inst;inst|=(held==o)
    adv=(fb-cost)/T;K=mu**2;D=np.mean(np.concatenate(taus[1:]));nu=nfa.mean()/T;dbar=fb.mean()/T
    alpha=(Ecount+1)/(nE*R+2);d=np.arange(1,L+1)
    upper=((dbar*T/L)*np.sum(np.minimum(1,(d*K+np.log(2))/np.log(1/alpha)))-C*nsw.mean())/T
    lower=dbar-(D*delta+C)/L-nu*(D*delta+2*C)
    return dict(L=L,adv=adv.mean(),se=adv.std()/np.sqrt(R),lower=lower,upper=upper,D=D)
rows=[runM(L) for L in [10,20,40,80,160,320,640,1280]]
RES["thm5_controlled_test"]=dict(params=dict(M=8,T=20000,R=200,mu=0.6,h=6.0,C=20.0,delta=1.0,seed=0),
      rows=[{k:(int(v) if k=='L' else float(v)) for k,v in r.items()} for r in rows])
for r in rows: print("Thm5 L=%4d adv %+.3f±%.3f lower %+.3f upper %+.3f D %.1f"%(r['L'],r['adv'],1.96*r['se'],r['lower'],r['upper'],r['D']))
def fa_ratio(L,T=20000,R=300,mu=.5,h=6.,seed=1):
    g=np.random.default_rng(seed);reg=(np.arange(T)//L)%2
    held=np.zeros(R,int);S=np.zeros(R);nfa=np.zeros(R);nsw=np.zeros(R);nchg=0
    for k in range(T):
        r=reg[k]
        if k>0 and r!=reg[k-1]: nchg+=1
        x=g.normal(mu*r,1,size=R);mc=mu*held;mo=mu*(1-held);S=np.maximum(0,S+(mo-mc)*(x-(mo+mc)/2));al=S>=h
        held=np.where(al,1-held,held);S[al]=0;nsw+=al;nfa+=al&(held!=r)
    return (nsw.mean()-nchg)/nfa.mean()
_fa={L:fa_ratio(L) for L in [320,640,1280,10**9]}
print("2C correction: reconfigurations per false alarm",{L:round(v,2) for L,v in _fa.items()})
RES["reconfigurations_per_false_alarm"]={str(L):float(v) for L,v in _fa.items()}
_out=os.environ.get("ETB_RESDIR",os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","results"))
os.makedirs(_out,exist_ok=True)
json.dump(RES,open(os.path.join(_out,"strengthening_checks.json"),"w"),indent=1)
print("wrote",os.path.join(_out,"strengthening_checks.json"))

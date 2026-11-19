#!/usr/bin/env python3
"""Reproducible residual-to-hedging study; all monetary quantities in dollars.
Run from this directory. Commands: train, evaluate, audit, figures, all.
CPU double precision; simulation and training seeds are disjoint.
"""
import argparse, json, math, os, platform, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.linalg import solve_banded
from scipy.interpolate import RectBivariateSpline
from scipy.stats import t as student_t
import torch
from torch import nn

ROOT=Path(__file__).resolve().parent
K=S0=100.; T=.25; RATE=.02; SIG=.20
SEEDS=[11,23,37,51,71]
torch.set_default_dtype(torch.float64)
torch.set_num_threads(2)

def write_json(path, obj):
    Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False))

def bs(t,s,sigma=SIG,put=False):
    t,s=np.broadcast_arrays(np.asarray(t,float),np.asarray(s,float))
    tau=np.maximum(T-t,1.e-14); s=np.maximum(s,1.e-12)
    d1=(np.log(s/K)+(RATE+.5*sigma**2)*tau)/(sigma*np.sqrt(tau))
    d2=d1-sigma*np.sqrt(tau); pdf=np.exp(-.5*d1*d1)/np.sqrt(2*np.pi)
    v=s*ndtr(d1)-K*np.exp(-RATE*tau)*ndtr(d2)
    de=ndtr(d1); ga=pdf/(s*sigma*np.sqrt(tau))
    if put: v=v-s+K*np.exp(-RATE*tau); de=de-1
    return v,de,ga,np.zeros_like(v)

class PINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(2,32),nn.Tanh(),nn.Linear(32,32),nn.Tanh(),nn.Linear(32,32),nn.Tanh(),nn.Linear(32,1))
        for m in self.modules():
            if isinstance(m,nn.Linear):
                nn.init.xavier_normal_(m.weight); nn.init.zeros_(m.bias)
    def forward(self,tau,x):
        # Physical tau in years, x=S/K. No analytical price labels or Greeks.
        z=torch.cat((2*tau/T-1,(x-1.5)/1.5),dim=1)
        return self.net(z)
    def residual(self,tau,x):
        v=self(tau,x)
        vt,vx=torch.autograd.grad(v.sum(),(tau,x),create_graph=True)
        vxx=torch.autograd.grad(vx.sum(),x,create_graph=True)[0]
        res=-vt+RATE*x*vx+.5*SIG**2*x*x*vxx-RATE*v
        return v,res

def train(steps=4000,batch=512):
    (ROOT/'checkpoints').mkdir(exist_ok=True)
    records=[]
    for seed in SEEDS:
        for objective in ['uniform','occupation']:
            path=ROOT/'checkpoints'/f'{objective}_{seed}.pt'
            if path.exists():
                meta=torch.load(path,weights_only=True)['metadata']
                if meta['steps']!=steps or meta['batch']!=batch:
                    raise RuntimeError('Checkpoint budget differs; use an empty checkpoint directory to retrain.')
                records.append(meta);continue
            torch.manual_seed(seed); model=PINN(); opt=torch.optim.Adam(model.parameters(),lr=.001)
            sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=steps,eta_min=.00005)
            gen=torch.Generator().manual_seed(10000+seed)
            history=[]; start=time.perf_counter()
            for it in range(steps):
                tau=T*torch.rand((batch,1),generator=gen)
                u=torch.rand((batch,1),generator=gen)
                z=torch.randn((batch,1),generator=gen)
                x=3*u if objective=='uniform' else torch.exp((RATE-.5*SIG**2)*(T-tau)+SIG*torch.sqrt(T-tau)*z)
                tau=tau.requires_grad_(True); x=x.requires_grad_(True)
                _,res=model.residual(tau,x)
                lp=(torch.exp(-2*RATE*(T-tau))*res.square()).mean()
                xb=3*torch.rand((batch,1),generator=gen)
                terminal=(model(torch.zeros_like(xb),xb)-(xb-1).clamp(min=0)).square().mean()
                tb=T*torch.rand((batch//2,1),generator=gen)
                boundary=model(tb,torch.zeros_like(tb)).square().mean()+(model(tb,torch.full_like(tb,3.))-(3-torch.exp(-RATE*tb))).square().mean()
                loss=lp+100*terminal+10*boundary
                opt.zero_grad(set_to_none=True);loss.backward();opt.step();sched.step()
                if it%200==0 or it==steps-1:
                    history.append([it+1,float(lp.detach()),float(terminal.detach()),float(boundary.detach())])
            meta=dict(seed=seed,objective=objective,steps=steps,batch=batch,seconds=time.perf_counter()-start,parameters=sum(p.numel() for p in model.parameters()),history=history)
            torch.save(dict(state_dict=model.state_dict(),metadata=meta),path)
            records.append(meta)
            print(f'trained {objective} seed={seed}: {meta["seconds"]:.1f}s residual={history[-1][1]:.4g}',flush=True)
    write_json(ROOT/'results'/'training.json',records)

class Neural:
    def __init__(self,objective,seed):
        self.name=f'{objective}_{seed}'; self.model=PINN()
        self.model.load_state_dict(torch.load(ROOT/'checkpoints'/f'{self.name}.pt',weights_only=True)['state_dict'])
        self.model.eval()
        for p in self.model.parameters():p.requires_grad_(False)
    def eval(self,t,s,full=True):
        t,s=np.broadcast_arrays(np.asarray(t,float),np.asarray(s,float));shape=t.shape
        tf=t.ravel();sf=s.ravel();outs=[[],[],[],[]]
        for start in range(0,len(tf),32768):
            tau=torch.tensor((T-tf[start:start+32768])[:,None],requires_grad=full)
            x=torch.tensor(sf[start:start+32768,None]/K,requires_grad=True)
            v=self.model(tau,x)
            if full:
                vt,vx=torch.autograd.grad(v.sum(),(tau,x),create_graph=True)
                vxx=torch.autograd.grad(vx.sum(),x)[0]
                res=-vt+RATE*x*vx+.5*SIG**2*x*x*vxx-RATE*v
                arrays=[K*v,vx,vxx/K,K*res]
            else:
                vx=torch.autograd.grad(v.sum(),x)[0];arrays=[K*v,vx,torch.zeros_like(v),torch.zeros_like(v)]
            for dest,a in zip(outs,arrays): dest.append(a.detach().numpy().ravel())
        return tuple(np.concatenate(o).reshape(shape) for o in outs)

class FiniteDifference:
    def __init__(self,ns=600,nt=1000):
        self.name='CN';self.ns=ns;self.nt=nt
        s=np.linspace(0,300,ns+1);tau=np.linspace(0,T,nt+1);dt=T/nt
        val=np.empty((nt+1,ns+1));val[0]=np.maximum(s-K,0)
        j=np.arange(1,ns);a=.5*(SIG*SIG*j*j-RATE*j);b=-SIG*SIG*j*j-RATE;c=.5*(SIG*SIG*j*j+RATE*j)
        old=val[0].copy()
        for n in range(1,nt+1):
            # First two time slabs replaced by four implicit Euler half steps.
            nsub=2 if n<=2 else 1; step=dt/nsub;theta=1. if n<=2 else .5
            for sub in range(nsub):
                now=(n-1)*dt+(sub+1)*step;prev=now-step
                newlo=0.;newhi=300-K*np.exp(-RATE*now)
                rhs=(1+(1-theta)*step*b)*old[1:-1]
                rhs[:-1]+=(1-theta)*step*c[:-1]*old[2:-1]
                rhs[1:]+=(1-theta)*step*a[1:]*old[1:-2]
                rhs[0]+=(1-theta)*step*a[0]*old[0]+theta*step*a[0]*newlo
                rhs[-1]+=(1-theta)*step*c[-1]*old[-1]+theta*step*c[-1]*newhi
                ab=np.zeros((3,ns-1));ab[0,1:]=-theta*step*c[:-1];ab[1]=1-theta*step*b;ab[2,:-1]=-theta*step*a[1:]
                mid=solve_banded((1,1),ab,rhs)
                old=np.r_[newlo,mid,newhi]
            val[n]=old
        self.spline=RectBivariateSpline(tau,s,val,kx=3,ky=3,s=0)
    def eval(self,t,s,full=True):
        t,s=np.broadcast_arrays(np.asarray(t,float),np.asarray(s,float));tau=T-t
        v=self.spline.ev(tau,s);de=self.spline.ev(tau,s,dy=1)
        if not full:return v,de,np.zeros_like(v),np.zeros_like(v)
        ga=self.spline.ev(tau,s,dy=2);vt=self.spline.ev(tau,s,dx=1)
        return v,de,ga,-vt+RATE*s*de+.5*SIG*SIG*s*s*ga-RATE*v

class Analytical:
    name='BS'
    def eval(self,t,s,full=True):return bs(t,s)

class Perturbed:
    def __init__(self,kind,amplitude=.5,width=10.,center=100.,freq=0.):
        self.name=kind;self.amplitude=amplitude;self.width=width;self.center=center;self.freq=freq
    def eval(self,t,s,full=True):
        t,s=np.broadcast_arrays(np.asarray(t,float),np.asarray(s,float));tau=T-t
        v,de,ga,res=bs(t,s);z=(s-self.center)/self.width;k=self.freq
        env=np.exp(-.5*z*z);co=np.cos(k*z);si=np.sin(k*z)
        f=env*co;fp=env*(-z*co-k*si)/self.width
        fpp=env*((z*z-1-k*k)*co+2*z*k*si)/self.width**2
        a=self.amplitude;fac=tau/T
        u=a*fac*f;du=a*fac*fp;ddu=a*fac*fpp
        rr=-a/T*f+RATE*s*du+.5*SIG*SIG*s*s*ddu-RATE*u
        return v+u,de+du,ga+ddu,rr


def metrics(e,cost=None,turnover=None):
    e=np.asarray(e);n=len(e);loss=-e;q=np.quantile(loss,.95)
    mse=np.mean(e*e);rmse=np.sqrt(mse)
    se_mean=np.std(e,ddof=1)/np.sqrt(n)
    se_rmse=np.std(e*e,ddof=1)/(2*max(rmse,1e-15)*np.sqrt(n))
    return dict(n=n,mean=float(e.mean()),sd=float(e.std(ddof=1)),rmse=float(rmse),q95=float(q),es95=float(loss[loss>=q].mean()),mean_lo=float(e.mean()-1.96*se_mean),mean_hi=float(e.mean()+1.96*se_mean),rmse_lo=float(max(0,rmse-1.96*se_rmse)),rmse_hi=float(rmse+1.96*se_rmse),cost=float(np.mean(cost)) if cost is not None else 0.,turnover=float(np.mean(turnover)) if turnover is not None else 0.)


def tail_ci(e,seed=112358,b=250):
    rng=np.random.default_rng(seed);e=np.asarray(e);vals=[]
    for _ in range(b):
        loss=-e[rng.integers(len(e),size=len(e))];q=np.quantile(loss,.95)
        vals.append([q,loss[loss>=q].mean()])
    low,high=np.quantile(vals,[.025,.975],axis=0)
    return dict(q95_lo=float(low[0]),q95_hi=float(high[0]),es95_lo=float(low[1]),es95_hi=float(high[1]))


def paths(n=12000,nfine=1008,seed=20261022,vol='matched'):
    rng=np.random.default_rng(seed);dt=T/nfine
    z=rng.standard_normal((nfine,n));s=np.empty((nfine+1,n));s[0]=S0
    for j in range(nfine):
        sig=SIG if vol=='matched' else .16 if vol=='down' else .24 if vol=='up' else SIG*(1+.35*np.tanh((s[j]/K-1)/.1))
        s[j+1]=s[j]*np.exp((RATE-.5*sig**2)*dt+sig*np.sqrt(dt)*z[j])
    return s,z*np.sqrt(dt)


def hedge(model,s,ntrade=63,kappa=0.,put=False,return_arrays=False):
    nf=s.shape[0]-1;step=nf//ntrade
    assert nf%ntrade==0
    idx=np.arange(0,nf,step);tm=idx*T/nf
    v0=float(model.eval(0.,S0,False)[0]);delta=model.eval(tm[:,None],s[idx],False)[1]
    if put:delta=delta-1;v0=v0-S0+K*np.exp(-RATE*T)
    disc=np.exp(-RATE*np.arange(nf+1)*T/nf)
    gain=np.sum(delta*(disc[idx+step,None]*s[idx+step]-disc[idx,None]*s[idx]),axis=0)
    changes=np.diff(delta,axis=0,prepend=np.zeros((1,s.shape[1])))
    turn=np.sum(disc[idx,None]*s[idx]*np.abs(changes),axis=0)+disc[-1]*s[-1]*np.abs(delta[-1])
    cost=kappa*turn
    payoff=np.maximum(K-s[-1],0) if put else np.maximum(s[-1]-K,0)
    e=v0+gain-disc[-1]*payoff-cost
    if return_arrays:return e,cost,turn,delta
    return metrics(e,cost,turn)


def diagnostic(model,t,s):
    v,de,ga,res=model.eval(t,s);vbs,dbs,gbs,_=bs(t,s)
    return dict(mae=float(np.mean(np.abs(v-vbs))),price_rmse=float(np.sqrt(np.mean((v-vbs)**2))),delta_rmse=float(np.sqrt(np.mean((de-dbs)**2))),gamma_rmse=float(np.sqrt(np.mean((ga-gbs)**2))),residual=float(np.sqrt(np.mean(res**2))),residual_discounted=float(np.sqrt(np.mean((np.exp(-RATE*t)*res)**2))))


def decomposition(model,s,dw,ntrade=63,vol='matched'):
    nf,n=dw.shape;dt=T/nf;t=np.arange(nf)*dt
    e,cost,turn,delta=hedge(model,s,ntrade,.0005,return_arrays=True)
    terminal=np.exp(-RATE*T)*(model.eval(T,s[-1],False)[0]-np.maximum(s[-1]-K,0))
    A=np.zeros(n);M=np.zeros(n);D=np.zeros(n);J=np.zeros(n)
    block=24
    for j in range(0,nf,block):
        tj=t[j:j+block,None];sj=s[j:min(j+block,nf)]
        _,dj,gj,rj=model.eval(tj,sj)
        sig=SIG if vol=='matched' else .16 if vol=='down' else .24 if vol=='up' else SIG*(1+.35*np.tanh((sj/K-1)/.1))
        m=.5*(sig**2-SIG**2)*sj**2*gj
        fac=np.exp(-RATE*tj)
        A+=np.sum(fac*rj*dt,axis=0);M+=np.sum(fac*m*dt,axis=0)
        held=delta[np.arange(j,min(j+block,nf))//(nf//ntrade)]
        dif=held-dj
        D+=np.sum(fac*dif*sig*sj*dw[j:j+block],axis=0)
        J+=np.sum((fac*dif*sig*sj)**2*dt,axis=0)
    terms=np.array([terminal,-A,-M,D,-cost]);recon=terms.sum(axis=0);gap=e-recon
    out=dict(model=model.name,regime=vol,n=n,nfine=nf,ntrade=ntrade,kappa=.0005,
             error_rmse=float(np.sqrt(np.mean(e**2))),gap_rmse=float(np.sqrt(np.mean(gap**2))),
             terminal_l2=float(np.sqrt(np.mean(terminal**2))),PDE_l2=float(np.sqrt(np.mean(A**2))),vol_l2=float(np.sqrt(np.mean(M**2))),discrete_l2=float(np.sqrt(np.mean(D**2))),discrete_isometry=float(np.sqrt(np.mean(J))),cost_l2=float(np.sqrt(np.mean(cost**2))),
             terminal_mean=float(terminal.mean()),PDE_mean=float((-A).mean()),vol_mean=float((-M).mean()),discrete_mean=float(D.mean()),cost_mean=float((-cost).mean()),error_mean=float(e.mean()),covariance=np.cov(terms).tolist())
    out['sum_components']=sum(out[x] for x in ['terminal_l2','PDE_l2','vol_l2','discrete_l2','cost_l2'])
    return out


def evaluate(n=12000):
    start=time.perf_counter();models=[Analytical(),FiniteDifference()]+[Neural(o,k) for k in SEEDS for o in ['uniform','occupation']]
    rng=np.random.default_rng(311003)
    # Pricing and Greek test set excludes last 1/252 year because exact gamma is singular at expiry.
    t=rng.uniform(0,T-1/252,12000);su=rng.uniform(40,180,len(t))
    so=S0*np.exp((RATE-.5*SIG**2)*t+SIG*np.sqrt(t)*rng.standard_normal(len(t)))
    tr=rng.uniform(0,T,12000);sur=rng.uniform(0,300,len(tr))
    sor=S0*np.exp((RATE-.5*SIG**2)*tr+SIG*np.sqrt(tr)*rng.standard_normal(len(tr)))
    s,dw=paths(n=n)
    rows=[];arrays={}
    for m in models:
        u=diagnostic(m,t,su);o=diagnostic(m,t,so)
        for stats,states in [(u,sur),(o,sor)]:
            rr=m.eval(tr,states)[3]
            stats['residual']=float(np.sqrt(np.mean(rr**2)))
            stats['residual_discounted']=float(np.sqrt(np.mean((np.exp(-RATE*tr)*rr)**2)))
        for put in [False,True]:
            e,c,turn,_=hedge(m,s,63,.0005,put,True);gross=e+c
            initial_bias=float(m.eval(0.,S0,False)[0]-bs(0.,S0)[0])
            rr={'model':m.name,'put':put,'initial_bias':initial_bias,'common_rmse':float(np.sqrt(np.mean((e-initial_bias)**2))),**{f'u_{k}':v for k,v in u.items()},**{f'o_{k}':v for k,v in o.items()},**metrics(e,c,turn),**tail_ci(e),**{f'gross_{k}':v for k,v in metrics(gross).items()}}
            rows.append(rr)
            if not put:arrays[m.name]=e
        print('evaluated',m.name,'net rmse',rows[-2]['rmse'],flush=True)
    pd.DataFrame(rows).to_csv(ROOT/'results'/'comparison.csv',index=False)
    np.savez_compressed(ROOT/'results'/'paired_errors.npz',**arrays)
    freqs=[]
    # Standard quarter-year weekly/daily/4x-daily schedules, plus two intermediate grids.
    chosen=[models[0],models[1],models[2],models[3]]
    for m in chosen:
        for nt in [12,21,63,126,252,1008]:
            for put in [False,True]:
                gross,_,turn,_=hedge(m,s,nt,0.,put,True)
                for ka in [0.,.0001,.0005,.001]:
                    freqs.append(dict(model=m.name,ntrade=nt,kappa=ka,put=put,**metrics(gross-ka*turn,ka*turn,turn)))
        print('frequency sweep',m.name,flush=True)
    pd.DataFrame(freqs).to_csv(ROOT/'results'/'frequency.csv',index=False)
    controlled=[Perturbed('central',.5,10,100,0),Perturbed('oscillatory',.10,10,100,5),Perturbed('remote',.5,10,150,0)]
    cr=[]
    for m in controlled:
        uu=diagnostic(m,t,su);oo=diagnostic(m,t,so)
        for stats,states in [(uu,sur),(oo,sor)]:
            rr=m.eval(tr,states)[3]
            stats['residual']=float(np.sqrt(np.mean(rr**2)))
            stats['residual_discounted']=float(np.sqrt(np.mean((np.exp(-RATE*tr)*rr)**2)))
        for nt in [12,63,252]:
            cr.append(dict(model=m.name,ntrade=nt,**{f'u_{k}':v for k,v in uu.items()},**{f'o_{k}':v for k,v in oo.items()},**hedge(m,s,nt,.0005)))
    pd.DataFrame(cr).to_csv(ROOT/'results'/'controlled.csv',index=False)
    # Paired performance inference across independent training seeds. Averages over paths are not independent training replicates.
    comp=pd.DataFrame(rows);call=comp[comp['put']==False].set_index('model');dif=[]
    for k in SEEDS:
        dif.append(dict(seed=k,net_rmse=call.loc[f'occupation_{k}','rmse']-call.loc[f'uniform_{k}','rmse'],gross_rmse=call.loc[f'occupation_{k}','gross_rmse']-call.loc[f'uniform_{k}','gross_rmse'],price_rmse=call.loc[f'occupation_{k}','o_price_rmse']-call.loc[f'uniform_{k}','o_price_rmse']))
    pd.DataFrame(dif).to_csv(ROOT/'results'/'seed_differences.csv',index=False)
    # Final-iterate, equal-budget ablation: both held-out criteria applied to the same ten candidates.
    selection=[]
    for criterion in ['u_residual_discounted','o_residual_discounted']:
        sub=call.loc[[m.name for m in models[2:]]];best=sub[criterion].idxmin()
        selection.append(dict(criterion=criterion,selected=best,test_net_rmse=float(sub.loc[best,'rmse']),test_gross_rmse=float(sub.loc[best,'gross_rmse'])))
    write_json(ROOT/'results'/'selection.json',selection)
    # FD accuracy check at held-out states. Independent of simulation and no network adjustment.
    fdrows=[]
    for ns,nt in [(150,250),(300,500),(600,1000),(1200,2000)]:
        m=FiniteDifference(ns,nt);fdrows.append(dict(ns=ns,nt=nt,**diagnostic(m,t,so)))
    pd.DataFrame(fdrows).to_csv(ROOT/'results'/'fd_convergence.csv',index=False)
    write_json(ROOT/'results'/'evaluation_meta.json',dict(seconds=time.perf_counter()-start,n_paths=n,nfine=1008,seed_paths=20261022,seed_states=311003,paths_outside_FD_domain=int(np.any(s>300,axis=0).sum()),max_stock=float(s.max())))


def audit(n=3000):
    start=time.perf_counter();records=[]
    # All fine grids are nested subsets of one exact GBM sample for convergence.
    for vol in ['matched','down','up','local']:
        fine,dw=paths(n=n,nfine=4032,seed=878821,vol=vol)
        chosen=[Analytical(),Neural('uniform',11),Neural('occupation',11),Perturbed('oscillatory',.10,10,100,5)]
        for m in chosen:
            rec=decomposition(m,fine[::4],dw.reshape(1008,4,n).sum(axis=1),63,vol);records.append(rec)
            print('decomposition',m.name,vol,'gap',rec['gap_rmse'],flush=True)
        if vol=='matched':
            convergence=[]
            for nf in [252,504,1008,2016,4032]:
                stride=4032//nf
                rec=decomposition(chosen[-1],fine[::stride],dw.reshape(nf,stride,n).sum(axis=1),63,vol)
                convergence.append(rec)
            write_json(ROOT/'results'/'identity_convergence.json',convergence)
    write_json(ROOT/'results'/'decomposition.json',records)
    write_json(ROOT/'results'/'audit_meta.json',dict(seconds=time.perf_counter()-start,n=n,seed=878821,local_scheme='log Euler; no claim of exact local-vol simulation'))


def figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'savefig.bbox':'tight'})
    c=pd.read_csv(ROOT/'results'/'comparison.csv');c=c[c['put']==False]
    fig,axs=plt.subplots(1,2,figsize=(6.9,2.7))
    for obj,color,label in [('uniform','#375a97','Uniform PINN'),('occupation','#c25d31','Occupation PINN')]:
        sub=c[c.model.str.startswith(obj)]
        for ax,key in zip(axs,['u_residual','o_residual']):
            ax.scatter(sub[key],sub['gross_rmse'],color=color,label=label,s=35)
            for _,row in sub.iterrows():ax.annotate(row.model.split('_')[-1],(row[key],row.gross_rmse),fontsize=6,xytext=(3,3),textcoords='offset points')
    axs[0].set_xlabel('Uniform residual RMS ($/year)');axs[1].set_xlabel('Occupation residual RMS ($/year)')
    axs[0].set_ylabel('Gross hedge RMSE ($)');axs[1].legend(frameon=False,fontsize=8)
    fig.tight_layout();fig.savefig(ROOT/'figures'/'residual_risk.pdf');plt.close(fig)
    f=pd.read_csv(ROOT/'results'/'frequency.csv');f=f[(f['model']=='BS')&(f['put']==False)]
    fig,axs=plt.subplots(1,2,figsize=(6.9,2.5))
    for ka,label in [(0.,'0 bp'),(.0001,'1 bp'),(.0005,'5 bp'),(.001,'10 bp')]:
        sub=f[np.isclose(f.kappa,ka)]
        axs[0].plot(sub.ntrade,sub.rmse,'o-',label=label,ms=3)
        axs[1].plot(sub.ntrade,sub.es95,'o-',label=label,ms=3)
    for ax in axs:ax.set_xscale('log');ax.set_xlabel('Rebalances in quarter');ax.grid(alpha=.2)
    axs[0].set_ylabel('Discounted hedge RMSE ($)');axs[1].set_ylabel('95% expected loss shortfall ($)');axs[0].legend(frameon=False,fontsize=8)
    fig.tight_layout();fig.savefig(ROOT/'figures'/'frequency.pdf');plt.close(fig)
    # Numerical decomposition schematic, vector output.
    fig,ax=plt.subplots(figsize=(6.9,1.45));ax.set_axis_off()
    labels=[r'$D_T e_T$',r'$-A_R$',r'$-A_M$',r'$Z_N$',r'$-K_N$']
    names=['Terminal mismatch','PDE residual','Volatility exposure','Rebalancing martingale','Trading costs']
    for i,(la,na) in enumerate(zip(labels,names)):
        x=.1+.2*i
        ax.text(x,.67,la,ha='center',va='center',fontsize=9,bbox=dict(boxstyle='round,pad=.5',fc='#eff3f7',ec='#9aaabe'))
        ax.text(x,.22,na,ha='center',fontsize=7)
        if i<4:ax.text(x+.1,.67,'+',ha='center',fontsize=12)
    fig.savefig(ROOT/'figures'/'decomposition.pdf');plt.close(fig)


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['train','evaluate','audit','figures','all']);p.add_argument('--steps',type=int,default=4000);p.add_argument('--paths',type=int,default=12000);p.add_argument('--audit-paths',type=int,default=3000);args=p.parse_args()
    (ROOT/'results').mkdir(exist_ok=True);(ROOT/'figures').mkdir(exist_ok=True)
    if args.command in ['train','all']:train(args.steps)
    if args.command in ['evaluate','all']:evaluate(args.paths)
    if args.command in ['audit','all']:audit(args.audit_paths)
    if args.command in ['figures','all']:figures()
    write_json(ROOT/'results'/'environment.json',dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,platform=platform.platform(),processor=platform.processor(),threads=torch.get_num_threads(),precision='float64'))
if __name__=='__main__':main()

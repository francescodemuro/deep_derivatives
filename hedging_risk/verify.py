"""Independent accounting and differential checks, plus explicit tail constants."""
import json
import numpy as np
import torch
from experiments import ROOT,K,T,RATE,SIG,S0,SEEDS,Neural,Perturbed,paths,hedge,write_json


def check():
    checks={}
    m=Neural('uniform',11);s,_=paths(123,252,91233)
    for put in [False,True]:
        e,c,turn,q=hedge(m,s,63,.0005,put,True)
        idx=np.arange(0,252,4);st=s[idx];dt=T/63
        v0=float(m.eval(0,S0,False)[0])
        if put:v0=v0-S0+K*np.exp(-RATE*T)
        # Independent cash-account recursion, never uses discounted stock gains.
        cash=np.full(s.shape[1],v0)-q[0]*s[0]-.0005*s[0]*np.abs(q[0])
        for j in range(1,63):
            cash*=np.exp(RATE*dt)
            change=q[j]-q[j-1];cash-=change*st[j]+.0005*st[j]*np.abs(change)
        cash*=np.exp(RATE*dt)
        wealth=cash+q[-1]*s[-1]-.0005*s[-1]*np.abs(q[-1])
        payoff=np.maximum(K-s[-1],0) if put else np.maximum(s[-1]-K,0)
        gap=np.max(np.abs(np.exp(-RATE*T)*(wealth-payoff)-e))
        assert gap<1e-10
        checks[f'cash_recursion_put_{put}']=float(gap)
    # Closed-form perturbation derivatives against independent torch automatic differentiation.
    rng=np.random.default_rng(1924);t=rng.uniform(0,T,120);spots=rng.uniform(60,160,120)
    model=Perturbed('audit',.1,10,100,5)
    from experiments import bs
    v,de,ga,res=model.eval(t,spots);vb,db,gb,_=bs(t,spots)
    tt=torch.tensor(t,requires_grad=True);ss=torch.tensor(spots,requires_grad=True)
    z=(ss-100)/10;u=.1*(T-tt)/T*torch.exp(-z*z/2)*torch.cos(5*z)
    ut,us=torch.autograd.grad(u.sum(),(tt,ss),create_graph=True)
    uss=torch.autograd.grad(us.sum(),ss)[0]
    expected=ut+RATE*ss*us+.5*SIG**2*ss**2*uss-RATE*u
    for name,a,b in [('delta',de-db,us.detach().numpy()),('gamma',ga-gb,uss.detach().numpy()),('residual',res,expected.detach().numpy())]:
        diff=float(np.max(np.abs(a-b)));assert diff<1e-11;checks['perturbation_'+name]=diff
    # A constant stock delta plus a deterministic residual gives an exactly integrated identity.
    A=.3;B=.7;C=2.;st=s[-1];disc=np.exp(-RATE*T)
    cost=.0005*abs(A)*(S0+disc*st)
    wealth=A*disc*st+B+C*T-cost
    terminal=disc*A*st+B
    residual_integral=-C*T  # integral exp(-rt)*[-C-r*C*(T-t)] dt
    reconstructed=terminal-residual_integral-cost
    diff=float(np.max(np.abs(wealth-reconstructed)));assert diff<1e-12
    checks['deterministic_residual_sign']=diff
    from experiments import Analytical,FiniteDifference
    ps,_=paths(600,1008,20261022);parity={}
    for method in [Analytical(),FiniteDifference(),Neural('uniform',11),Neural('occupation',11)]:
        a=hedge(method,ps,63,0,False,True)[0];b=hedge(method,ps,63,0,True,True)[0]
        parity[method.name]=float(np.max(np.abs(a-b)))
        assert parity[method.name]<1e-11
    write_json(ROOT/'results'/'pathwise_parity.json',parity)
    write_json(ROOT/'results'/'verification.json',checks)
    print(json.dumps(checks,indent=2))


def constants():
    records=[]
    for objective in ['uniform','occupation']:
        for seed in SEEDS:
            net=Neural(objective,seed).model
            hidden=[x for x in net.net if isinstance(x,torch.nn.Linear)]
            dx=2/3;dt=2/T;dxx=0.
            for layer in hidden[:-1]:
                w=float(layer.weight.abs().sum(dim=1).max());
                dxx=w*dxx+2*(w*dx)**2;dx=w*dx;dt=w*dt
            last=hidden[-1];w=float(last.weight.abs().sum());bias=float(last.bias.abs().max())
            bx=w*dx;bxx=w*dxx;bt=w*dt;b0=w+bias
            aa=bt+abs(RATE)*b0;bb=abs(RATE)*bx;cc=.5*SIG**2*bxx
            moment=lambda p:np.exp(max(0.,(p*RATE+.5*p*(p-1)*SIG**2)*T))
            C2=T*T*K**4*np.exp(4*abs(RATE)*T)*27*(aa**4+bb**4*moment(4)+cc**4*moment(8))
            records.append(dict(model=f'{objective}_{seed}',B0=b0,Btau=bt,Bx=bx,Bxx=bxx,C2=float(C2)))
    n=12000;m=len(records);alpha=.05
    C=max(r['C2'] for r in records);b=np.sqrt(np.log(2*m/alpha)/(2*n));L=np.sqrt(C/b)
    write_json(ROOT/'results'/'moment_constants.json',dict(candidates=records,C2_uniform=C,n=n,m=m,alpha=alpha,L=float(L),additive_J_upper_margin=float(2*np.sqrt(C*b)),comment='Analytical weight-norm upper bounds; deliberately not replaced by empirical moments. They are valid but numerically very conservative.'))

if __name__=='__main__':check();constants()

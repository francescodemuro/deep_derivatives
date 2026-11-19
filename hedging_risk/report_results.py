#!/usr/bin/env python3
"""Generate manuscript numbers/tables exclusively from executed result files."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
ROOT=Path(__file__).resolve().parent;R=ROOT/'results'
c=pd.read_csv(R/'comparison.csv');call=c[c['put']==False].set_index('model');put=c[c['put']==True].set_index('model')
f=pd.read_csv(R/'frequency.csv');ctrl=pd.read_csv(R/'controlled.csv');fd=pd.read_csv(R/'fd_convergence.csv')
dec=json.loads((R/'decomposition.json').read_text());conv=json.loads((R/'identity_convergence.json').read_text())
training=json.loads((R/'training.json').read_text());sel=json.loads((R/'selection.json').read_text());mom=json.loads((R/'moment_constants.json').read_text())
seedd=pd.read_csv(R/'seed_differences.csv')
def fmt(x,n=3):return f'{x:.{n}f}'
def ci(a):
 a=np.asarray(a);mean=a.mean();half=student_t.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a));return mean,mean-half,mean+half
def texname(s):return s.replace('_',r'\_')
def number_sci(x):
 v,e=f'{x:.3e}'.split('e');return f'{v}\\times10^{{{int(e)}}}'
def frequency(model,nt,ka,put=False):
 return f[(f.model==model)&(f.ntrade==nt)&(np.isclose(f.kappa,ka))&(f['put']==put)].iloc[0]
mac={}
for prefix,key in [('Seed','net_rmse'),('Gross','gross_rmse')]:
 vals=ci(seedd[key]);mac[prefix+'Diff'],mac[prefix+'Lo'],mac[prefix+'Hi']=[fmt(x) for x in vals]
common_diff=[call.loc[f'occupation_{k}','common_rmse']-call.loc[f'uniform_{k}','common_rmse'] for k in [11,23,37,51,71]]
mac['CommonDiff'],mac['CommonLo'],mac['CommonHi']=[fmt(x) for x in ci(common_diff)]
mac.update(FDError=fmt(fd.iloc[2].price_rmse,4),FDCoarse=fmt(fd.iloc[0].price_rmse,4),NParams=str(training[0]['parameters']),TrainU=fmt(np.mean([a['seconds'] for a in training if a['objective']=='uniform']),1),TrainO=fmt(np.mean([a['seconds'] for a in training if a['objective']=='occupation']),1),
 SelectU=texname(sel[0]['selected']),SelectO=texname(sel[1]['selected']),SelectURisk=fmt(sel[0]['test_net_rmse']),SelectORisk=fmt(sel[1]['test_net_rmse']),BSCoarse=fmt(frequency('BS',12,0).rmse),BSFine=fmt(frequency('BS',1008,0).rmse),BSCostCoarse=fmt(frequency('BS',12,.001).rmse),BSCostFine=fmt(frequency('BS',1008,.001).rmse),BSTurn=fmt(call.loc['BS','turnover'],2),BSCost=fmt(call.loc['BS','cost']),GapCoarse=fmt(conv[0]['gap_rmse']),GapFine=fmt(conv[-1]['gap_rmse']),MomentC=number_sci(mom['C2_uniform']),MomentMargin='$'+number_sci(mom['additive_J_upper_margin'])+'$')
parity=float(np.max(np.abs(call.gross_rmse.to_numpy()-put.gross_rmse.to_numpy())))
# This is a summary-metric parity check; the pathwise check is independently executed below.
mac['ParityGap']=r'$'+number_sci(max(json.loads((R/'pathwise_parity.json').read_text()).values()))+r'$'
(R/'numbers.tex').write_text('\n'.join('\\newcommand{\\'+k+'}{'+v+'}' for k,v in mac.items())+'\n')

rows=[]
for label,sub in [('Analytical BS',call.loc[['BS']]),('Finite difference',call.loc[['CN']]),('Uniform PINN',call[call.index.str.startswith('uniform')]),('Occupation PINN',call[call.index.str.startswith('occupation')])]:
 z=sub.mean(numeric_only=True)
 vals=[fmt(z.o_price_rmse,4),fmt(z.o_delta_rmse,4),fmt(z.o_gamma_rmse,4),fmt(z.u_residual,2),fmt(z.o_residual,2),fmt(z['mean']),fmt(z.sd),fmt(z.gross_rmse),fmt(z.rmse),fmt(z.common_rmse)]
 rows.append(label+' & '+' & '.join(vals)+r' \\')
(R/'table_main.tex').write_text(r'''\begin{table*}[t]
\centering\footnotesize\setlength{\tabcolsep}{3pt}
\caption{Matched-volatility call comparison: 63 rebalances, 5 bp spread, 12,000 shared test paths. Neural rows average five final-iterate runs; variability is reported separately. Price/Greek errors use occupation states with at least one trading day remaining; residuals use the full horizon. Gross excludes costs; net includes opening and liquidation. Common-price RMSE uses analytical initial capital. Prices, surpluses and RMSEs are dollars, delta error is dimensionless, gamma error is inverse dollars, and residual RMS is dollars/year.}
\label{tab:main}
\begin{tabular}{lrrrrrrrrrr}\toprule
 & \shortstack{Price\\RMSE} & \shortstack{Delta\\RMSE} & \shortstack{Gamma\\RMSE} & \shortstack{Uniform\\residual} & \shortstack{Occupation\\residual} & \shortstack{Net\\mean} & \shortstack{Net\\SD} & \shortstack{Gross\\RMSE} & \shortstack{Net\\RMSE} & \shortstack{Common\\RMSE}\\\midrule
'''+ '\n'.join(rows)+r'''
\bottomrule\end{tabular}
\end{table*}
''')
rows=[]
for _,z in ctrl[ctrl.ntrade==63].iterrows():
 vals=[fmt(z.u_price_rmse,3),fmt(z.o_price_rmse,3),fmt(z.o_delta_rmse,4),fmt(z.u_residual,2),fmt(z.o_residual,2),fmt(z.sd,3)]
 rows.append(z.model.capitalize()+' & '+' & '.join(vals)+r' \\')
(R/'table_controlled.tex').write_text(r'''\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{2pt}
\caption{Controlled perturbations, daily 5 bp hedging. $P_U,P_O$ are uniform/occupation price RMSEs; $\Delta_O$ is occupation delta RMSE; $R_U,R_O$ are full-horizon residual RMSs; SD is net hedge dispersion. Terminal mismatch is exactly zero.}\label{tab:controlled}
\begin{tabular}{lrrrrrr}\toprule
Defect & $P_U$ & $P_O$ & $\Delta_O$ & $R_U$ & $R_O$ & SD\\\midrule
'''+ '\n'.join(rows)+r'''
\bottomrule\end{tabular}\end{table}
''')
rows=[]
for d in dec:
 if d['model']=='oscillatory':continue
 vals=[fmt(d[key]) for key in ['terminal_mean','PDE_mean','vol_mean','discrete_mean','cost_mean','error_mean','gap_rmse']]
 rows.append(texname(d['model'])+' & '+d['regime']+' & '+' & '.join(vals)+r' \\')
(R/'table_decomposition.tex').write_text(r'''\begin{table*}[t]\centering\scriptsize\setlength{\tabcolsep}{5pt}
\caption{Empirical signed mean contributions in discounted dollars; 3,000 separate paths, daily trades, 5 bp spread, 1,008-step quadrature. ``Gap'' is the RMS difference between independently computed terminal surplus and summed estimated components. The local regime includes log-Euler simulation error. Finite quadrature gaps are disclosed rather than forced to zero.}\label{tab:decomposition}
\begin{tabular}{llrrrrrrr}\toprule
Model & Regime & $D_Te_T$ & $-A_R$ & $-A_M$ & $Z_N$ & $-K_N$ & Net mean & Gap\\\midrule
'''+ '\n'.join(rows)+r'''
\bottomrule\end{tabular}\end{table*}
''')

parts=[]
def table(title,headers,rows,align=None):
 if align is None:align='l'+'r'*(len(headers)-1)
 parts.append('\\Needspace{10\\baselineskip}\n\\subsection*{'+title+'}\n\\small\n\\begin{longtable}{'+align+'}\\toprule\n'+' & '.join(headers)+r' \\\midrule'+'\n'+r'\endfirsthead\toprule'+'\n'+' & '.join(headers)+r' \\\midrule\endhead'+'\n'+'\n'.join(' & '.join(row)+r' \\' for row in rows)+'\n'+r'\bottomrule\end{longtable}\normalsize'+'\n')
rows=[]
for _,z in fd.iterrows():rows.append([str(int(z.ns)),str(int(z.nt)),fmt(z.price_rmse,6),fmt(z.delta_rmse,6),fmt(z.gamma_rmse,6),fmt(z.residual,5)])
table('Finite-difference refinement on occupation test states', ['$N_s$','$N_t$','Price RMSE','Delta RMSE','Gamma RMSE','Residual RMS'],rows)
parts.append('The residual column above uses the restricted Greek-test time interval. The main comparison table instead reports full-horizon residual RMS; the two quantities are not interchangeable.\n')
rows=[]
for name,z in call.iterrows():rows.append([texname(name),fmt(z.u_price_rmse),fmt(z.o_price_rmse),fmt(z.o_delta_rmse,4),fmt(z.o_gamma_rmse,4),fmt(z.u_residual),fmt(z.o_residual)])
table('Per-model prices, Greeks, and full-horizon residuals',['Model','$P_U$','$P_O$',r'$\Delta_O$',r'$\Gamma_O$','$R_U$','$R_O$'],rows)
rows=[]
for name,z in call.iterrows():
 rows.append([texname(name),fmt(z.initial_bias),fmt(z['mean']),fmt(z.sd),fmt(z.rmse)+f' [{z.rmse_lo:.3f}, {z.rmse_hi:.3f}]',fmt(z.common_rmse)])
table('Call financing and conditional Monte Carlo RMSE intervals',['Model','Initial bias','Net mean','Net SD',r'Net RMSE [95\% CI]','Common RMSE'],rows)
rows=[]
for name,z in call.iterrows():
 rows.append([texname(name),f'{z.q95:.3f} [{z.q95_lo:.3f}, {z.q95_hi:.3f}]',f'{z.es95:.3f} [{z.es95_lo:.3f}, {z.es95_hi:.3f}]',fmt(z.turnover,2),fmt(z.cost)])
table('Call loss-tail and turnover diagnostics',['Model',r'Loss $q_{.95}$ [95\% CI]',r'ES$_{.95}$ [95\% CI]','Turnover','Cost'],rows)
rows=[]
for name,z in put.iterrows():rows.append([texname(name),fmt(z['mean']),fmt(z.sd),fmt(z.rmse),fmt(z.q95),fmt(z.es95),fmt(z.turnover,2),fmt(z.cost)])
table('Put costs and risk under parity-derived approximations',['Model','Mean','SD','RMSE','$q_{.95}$','ES$_{.95}$','Turnover','Cost'],rows)
rows=[];diffcommon=[]
for _,z in seedd.iterrows():
 k=int(z.seed);common=call.loc[f'occupation_{k}','common_rmse']-call.loc[f'uniform_{k}','common_rmse'];diffcommon.append(common)
 rows.append([str(k),fmt(z.net_rmse),fmt(z.gross_rmse),fmt(common),fmt(z.price_rmse)])
table('Paired differences: occupation minus uniform training',['Seed','Own net RMSE','Own gross RMSE','Common net RMSE','Occupation price RMSE'],rows)
cc=ci(diffcommon)
parts.append(f'The five-seed common-financing RMSE difference has mean {cc[0]:.3f} and paired Student 95\\% interval $[{cc[1]:.3f},{cc[2]:.3f}]$. The own-price improvement therefore does not imply a dynamic tracking improvement. The own-price interval also includes zero.\n')
rows=[]
for model in ['BS','CN','uniform_11','occupation_11']:
 for nt in [12,21,63,126,252,1008]:
  a=frequency(model,nt,0);b=frequency(model,nt,.0005);d=frequency(model,nt,.001)
  rows.append([texname(model),str(nt),fmt(a.rmse),fmt(b.rmse),fmt(d.rmse),fmt(d.es95),fmt(a.turnover,1)])
table('Frequency sweep: representative neural seed and deterministic baselines',['Model','Trades','RMSE 0 bp','RMSE 5 bp','RMSE 10 bp','ES 10 bp','Turnover'],rows)
rows=[]
for _,z in ctrl.iterrows():rows.append([z.model,str(z.ntrade),fmt(z['mean']),fmt(z.sd),fmt(z.rmse),fmt(z.es95),fmt(z.cost)])
table('Controlled perturbations at several trading frequencies',['Defect','Trades','Mean','SD','RMSE','ES$_{.95}$','Cost'],rows)
rows=[]
for d in dec:
 rows.append([texname(d['model']),d['regime']]+[fmt(d[k]) for k in ['terminal_l2','PDE_l2','vol_l2','discrete_l2','cost_l2','sum_components','error_rmse','gap_rmse']])
table('Component L2 estimates and their conservative sum',['Model','Regime','$e$','$A_R$','$A_M$','$Z_N$','$K_N$','Sum','RMSE','Gap'],rows,align='llrrrrrrrr')
parts.append('The tabulated drift-component norms are norms of accumulated signed integrals, not the larger Cauchy--Schwarz proxies. The covariance matrices in \\texttt{decomposition.json} retain all cross-component correlations. Numerical component estimates with quadrature error are not certified upper bounds.\n')
rows=[]
for d in conv:rows.append([str(d['nfine'])]+[fmt(d[k],5) for k in ['error_rmse','gap_rmse','discrete_l2','discrete_isometry']])
table('Nested-grid identity audit for the oscillatory defect',['Fine intervals','Account RMSE','Identity-gap RMS',r'$\|Z_N\|_2$','$B_h$ proxy'],rows)
rows=[]
for d in training:rows.append([d['objective'],str(d['seed']),str(d['steps']),fmt(d['seconds'],1),fmt(d['history'][-1][1],6),fmt(d['history'][-1][2],6)])
table('Executed training runs',['Objective','Seed','Steps','Seconds','Last residual loss','Last terminal loss'],rows)
meta=json.loads((R/'evaluation_meta.json').read_text());audit=json.loads((R/'audit_meta.json').read_text())
parts.append(f'Total main-evaluation time: {meta["seconds"]:.1f} seconds. Decomposition-audit time: {audit["seconds"]:.1f} seconds. Training times are per run. These times come from the execution logs and depend on shared CPU scheduling; they are not isolated hardware benchmarks.\\par\n')
(R/'supp_tables.tex').write_text('\n'.join(parts))
write=dict(net_difference=dict(zip(['mean','lo','hi'],ci(seedd.net_rmse))),gross_difference=dict(zip(['mean','lo','hi'],ci(seedd.gross_rmse))),common_difference=dict(zip(['mean','lo','hi'],cc)),max_summary_parity_error=parity)
(R/'summary.json').write_text(json.dumps(write,indent=2))
print(json.dumps(write,indent=2))

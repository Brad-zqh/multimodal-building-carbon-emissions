from common import *
import numpy as np,pandas as pd
meta=read(A/'FITTED.json');assert meta['proof']==proof() and len(meta['runs'])==30
assert read(A/'REPLAY.json')['fitted']==sha(A/'FITTED.json')
pieces=[];choices=[]
for run,digest in meta['runs'].items():
 p=A/'fit'/(run+'.json');r=read(p);assert sha(p)==digest and r['CUDA'] and r['peak']<650*2**20
 assert sha(p.with_suffix('.pt'))==r['weights'] and sha(p.with_suffix('.parquet'))==r['pred']
 pieces.append(pd.read_parquet(p.with_suffix('.parquet')));choices.extend(dict(run=run,**s)for s in r['choices'])
frame=pd.concat(pieces,ignore_index=True);assert not frame.duplicated(['id','yr']).any()
mm=[];cc=[]
for panel,nn,ni in [('B',10969,3043),('H',213,59)]:
 ref=pd.read_parquet(V/'cache'/('factor'+panel+'.parquet'))
 x=frame[frame.run.str.startswith(panel)].merge(ref[['id','yr','run','area','obs','size','FG','PST']],on=['id','yr','run','area'],suffixes=('','_check'),validate='1:1')
 assert len(x)==nn and x.id.nunique()==ni
 np.testing.assert_allclose(x.FG,x.FG_check,rtol=0,atol=0);np.testing.assert_allclose(x.prior,x.PST_check,rtol=0,atol=0)
 x.to_parquet(A/(panel+'_scored.parquet'),index=False)
 for kind,value,g in [('all','all',x),*[(k,v,g)for k in ['yr','run','usegroup','size']for v,g in x.groupby(k)]]:
  w=1/g.groupby('id').id.transform('size').values;avg=lambda z:np.average(z,weights=w);mu=avg(g.obs);var=avg((g.obs-mu)**2)
  for arm in ['FG','prior',*ARMS]:
   e=g[arm]-g.obs;mse=avg(e**2);mm.append(dict(panel=panel,subset=kind,sample=value,n=len(g),ids=g.id.nunique(),arm=arm,mae=avg(abs(e)),rmse=np.sqrt(mse),R2=1-mse/var if var else np.nan))
 pos=x.groupby('id')[['x','y']].median()
 diffs=pd.DataFrame({p:(abs(x[a]-x.obs)-abs(x[b]-x.obs)).values for p,(a,b)in zip(PAIRS,[p.split(':')for p in PAIRS])},index=x.id).groupby(level=0).mean().reindex(pos.index)
 for grid in [5000,2500,10000]:
  co=np.floor(pos.values/grid).astype(int);code,labels=pd.factorize(pd.Index([f'{a}_{b}'for a,b in co]),sort=True);nb=len(labels);count=np.bincount(code)
  sums=np.zeros((nb,len(PAIRS)));np.add.at(sums,code,diffs.values)
  rng=np.random.default_rng(19616+grid+(0 if panel=='B'else 1));draw=rng.multinomial(nb,np.full(nb,1/nb),size=16000)
  boot=(draw@sums)/(draw@count)[:,None];point=diffs.mean().values;sd=boot.std(0,ddof=1);crit=np.quantile(abs((boot-point)/np.maximum(sd,1e-12)).max(1),.95)
  for j,pair in enumerate(PAIRS):
   a,b=pair.split(':');lo,hi=np.quantile(boot[:,j],[.025,.975]);cc.append(dict(panel=panel,grid=grid,blocks=nb,arm=a,reference=b,difference=point[j],lo=lo,hi=hi,simlo=point[j]-crit*sd[j],simhi=point[j]+crit*sd[j],exploratory=True))
m=pd.DataFrame(mm);c=pd.DataFrame(cc);m.to_csv(A/'metrics.csv',index=False);c.to_csv(A/'contrasts.csv',index=False);pd.DataFrame(choices).to_csv(A/'gradients.csv',index=False)
save(A/'CLOSED.json',dict(fitted=sha(A/'FITTED.json'),replay=sha(A/'REPLAY.json'),files={p:sha(A/p)for p in ['metrics.csv','contrasts.csv','gradients.csv','B_scored.parquet','H_scored.parquet']},main_manuscript_changed=False,independent_validation=False))
print(m[m.subset=='all'][['panel','arm','mae','rmse','R2']].to_string(index=False),flush=True)


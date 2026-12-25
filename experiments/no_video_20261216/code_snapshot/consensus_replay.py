from common import *
import torch as t,pandas as pd,numpy as np
t.set_num_threads(2)
meta=read(A/'FITTED.json');assert meta['proof']==proof() and len(meta['runs'])==30
rows=0;peak=0;nulls=[]
for run,digest in meta['runs'].items():
 p=A/'fit'/(run+'.json');r=read(p);assert sha(p)==digest and r['CUDA'] and r['reload'] and r['proof']==proof()
 assert sha(p.with_suffix('.pt'))==r['weights'] and sha(p.with_suffix('.parquet'))==r['pred']
 ck=t.load(p.with_suffix('.pt'),map_location='cpu',weights_only=True)
 o=pd.read_parquet(p.with_suffix('.parquet'));assert len(o)==r['held'] and o.run.eq(run).all()
 ref=t.load(R/'fit'/(run+'.pt'),map_location='cpu',weights_only=True)
 z,c,d,f,ext=[ck[k].numpy()for k in ['z','c','d','f','ext']]
 a=o.area.values/1000;idx=ref['perm'].numpy()
 def pred(b,v):return (np.exp(np.clip(b+.18*np.tanh((c+v)/.18),-3,15))-.1).clip(min=0)*a
 gate=lambda s,v:1+.75*np.tanh(s/.04)*np.tanh(v/.03)
 g=gate(z.T,d)
 for k,delta in dict(Joint=g*d,Plain=g*d,Fixed=d,Strong=1.5*d,Weak=.5*d,Numeric=0,OnlyNet=z.T,Swap=(g*d)[:,idx],NetSwap=gate(z[idx].T,d)*d,Anti=(2-g)*d,Camera=0).items():
  value=pred(f if k in ['Plain','Camera'] else f+ext,delta)
  if value.ndim==2:
   for j,s in enumerate([42,123,2026]):np.testing.assert_allclose(value[j],o[k+str(s)],atol=1e-7,rtol=1e-8)
   value=value.mean(0)
  np.testing.assert_allclose(value,o[k],atol=1e-7,rtol=1e-8)
 null=pred(f+ext,(g*d)[:,ref['p0'].numpy()]).mean(0)
 np.testing.assert_allclose(null,ck['null'].numpy(),atol=1e-7,rtol=1e-8)
 nulls.append(pd.concat([o[['id','yr','run']],pd.DataFrame(null.T,columns=['n'+str(i)for i in range(199)])],axis=1))
 rows+=len(o);peak=max(peak,r['peak'])
pd.concat(nulls,ignore_index=True).to_parquet(A/'null.parquet',index=False)
save(A/'REPLAY.json',dict(fitted=sha(A/'FITTED.json'),null=sha(A/'null.parquet'),rows=rows,peak=peak))

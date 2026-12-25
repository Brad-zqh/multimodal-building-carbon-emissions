from common import *
import torch as t,pandas as pd,numpy as np
t.set_num_threads(2)
meta=read(A/'FITTED.json');assert meta['proof']==proof() and len(meta['runs'])==30
count=0;rows=0;peak=0
for run,digest in meta['runs'].items():
 p=A/'fit'/(run+'.json');r=read(p);assert sha(p)==digest and r['CUDA'] and r['reload'] and r['proof']==proof()
 assert np.isfinite(r['losses']).all() and np.shape(r['losses'])==(24,21)
 assert sha(p.with_suffix('.pt'))==r['weights'] and sha(p.with_suffix('.parquet'))==r['pred']
 ck=t.load(p.with_suffix('.pt'),map_location='cpu',weights_only=True)
 o=pd.read_parquet(p.with_suffix('.parquet'));assert len(o)==r['held'] and o.run.eq(run).all()
 pred=((t.where(t.arange(21)%7==6,ck['fg'][:,None],ck['anchor'][:,None])+.18*t.tanh(ck['raw'].double()/.18)).clip(-3,15).exp()-.1).clip(min=0)*ck['area'][:,None]
 for j,a in enumerate(ARMS[:-1]):
  np.testing.assert_allclose(pred[:,j::7].mean(1).numpy(),o[a],atol=1e-7,rtol=1e-8)
  for i,s in enumerate([42,123,2026]):np.testing.assert_allclose(pred[:,j+i*7].numpy(),o[a+str(s)],atol=1e-7,rtol=1e-8);count+=1
 rows+=len(o);peak=max(peak,r['peak'])
save(A/'REPLAY.json',dict(fitted=sha(A/'FITTED.json'),outputs=count,rows=rows,peak=peak))

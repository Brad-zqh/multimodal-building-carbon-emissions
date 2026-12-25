from common import *
import numpy as np,pandas as pd
m=read(A/'CLOSED.json')
for k,h in m['files'].items():assert sha(A/k)==h
seeds=[];res=[]
for panel in 'BH':
 x=pd.read_parquet(A/(panel+'_scored.parquet'))
 for key,sub in [('all',x),*x.groupby('run')]:
  for a in ['Joint','Plain','OnlyNet','NetSwap','Swap','Anti']:
   for s in ['42','123','2026','']:
    e=(sub[a+s]-sub.obs).abs().groupby(sub.id).mean()
    seeds.append(dict(panel=panel,window=key,arm=a,seed=s or 'average',mae=e.mean(),ids=len(e)))
 assert np.array_equal(x['size'].eq('Large'),x.area>=250000)
 x['gain']=(x.Numeric-x.obs).abs()-(x.Fixed-x.obs).abs()
 x['gain_i']=x.gain*1000/x.area
 x['base']=(x.Numeric-x.obs).abs()
 x['base_i']=x.base*1000/x.area
 for label,z in [('all',x),('withoutDC',x[~x.id.isin(x[x.use=='Data Center'].id)])]:
  for key,g in [('all',z),*z.groupby('size'),*z.groupby('yr'),*z.groupby('usegroup')]:
   v=g.groupby('id')[['gain','gain_i','base','base_i']].mean()
   res.append(dict(panel=panel,sample=label,group=key,rows=len(g),ids=len(v),base=v.base.mean(),gain=v.gain.mean(),percent=100*v.gain.mean()/v.base.mean(),kg_ft2_gain=v.gain_i.mean(),pct_intensity=100*v.gain_i.mean()/v.base_i.mean(),share_improved=(v.gain>0).mean()))
pd.DataFrame(seeds).to_csv(A/'seed_scores.csv',index=False)
z=pd.DataFrame(res);z.to_csv(A/'scale.csv',index=False)
print(z[z.group.isin(['Large','Small','all'])].round(5).to_string(index=False))
save(A/'SCALE.json',dict(closed=sha(A/'CLOSED.json'),code=sha(__file__),files={p:sha(A/p) for p in ['scale.csv','seed_scores.csv']}))

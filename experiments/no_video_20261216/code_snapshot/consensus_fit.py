from common import *
import numpy as np,pandas as pd,sys,torch as t
begin=time.time()
assert t.cuda.is_available() and '5070 Ti' in t.cuda.get_device_name()
t.set_num_threads(2);t.cuda.set_per_process_memory_fraction(650*2**20/t.cuda.get_device_properties(0).total_memory)
reg=read(A/'REGISTRATION.json');assert reg['proof']==proof()
for k,h in reg['files'].items():assert sha(k)==h,k
gpu=lambda x:t.as_tensor(x,device='cuda',dtype=t.float64)
def work(run,digest):
 def fetch(root,folder='fit',receipt='FITTED.json'):
  p=root/folder/(run+'.json');r=read(p);assert sha(p)==read(root/receipt)['runs'][run]
  assert sha(p.with_suffix('.pt'))==r['weights'] and sha(p.with_suffix('.parquet'))==r['pred']
  if folder=='fit':assert r['input']==digest and r['reload']
  return t.load(p.with_suffix('.pt'),map_location='cuda',weights_only=True),pd.read_parquet(p.with_suffix('.parquet')),r
 ex,o,meta=fetch(R);net,q,r=fetch(D);ck,v,h=fetch(V,'factor','FACTORIAL.json')
 for b in [q,v]:np.testing.assert_array_equal(o[['id','yr','area','run']],b[['id','yr','area','run']])
 n=meta['train'];assert n==r['train']
 o=o[['id','yr','area','run','x','y','usegroup','use','prior','FG','Camera','train_peers','ref_cities','swappable','mask','strict','fallback']].copy()
 f=ck['base'];c=ck['delta_C'];d=ck['delta_PST']-c;z=net['raw'][:,6::7].double()
 assert z.shape==(len(o),3) and t.equal(net['perm'][n:]-n,ex['perm'])
 a,b=ex['offset'][n:,1:3].T
 ext=t.where(a*b>0,t.sign(a)*t.minimum(a.abs(),b.abs()),0)*(1-gpu(o.train_peers.values)/6).clip(0,1)
 assert (ext[gpu(o.ref_cities.values)<2]==0).all()
 o['log_ref']=ext.cpu().numpy()
 def gate(y,tok):return 1+.75*t.tanh(y/.04)*t.tanh(tok/.03)
 def tonnes(base,value):return ((base+.18*t.tanh(value/.18)).clip(-3,15).exp()-.1).clip(min=0)*ex['area']
 g=gate(z.T,d);pick=ex['perm'];swap=gate(z[pick].T,d[pick])
 joint=g*d
 ds=dict(Joint=joint,Fixed=d,Strong=1.5*d,Weak=.5*d,Numeric=d*0,OnlyNet=z.T,Plain=joint,NetSwap=gate(z[pick].T,d)*d,Swap=swap*d[pick],Anti=(2-g)*d)
 np.testing.assert_allclose(tonnes(f,c+d).cpu(),o.prior)
 np.testing.assert_allclose(tonnes(f,z.T).mean(0).cpu(),q.FullFG)
 for k,delta in ds.items():
  val=tonnes(f if k=='Plain' else f+ext,c+delta)
  if val.ndim==2:
   for j,s in enumerate([42,123,2026]):o[k+str(s)]=val[j].cpu().numpy()
   val=val.mean(0)
  o[k]=val.cpu().numpy()
 null=t.stack([tonnes(f+ext,c+v[ex['p0']])for v in joint]).mean(0)
 saved=dict(z=z,g=g,ext=ext,c=c,d=d,f=f,area=ex['area'],null=null)
 assert all(a.is_cuda and a.isfinite().all()for a in saved.values())
 p=A/'fit'/(run+'.pt');t.save(saved,p)
 again=t.load(p,map_location='cuda',weights_only=True);assert all(t.equal(v,again[k])for k,v in saved.items())
 o.to_parquet(p.with_suffix('.parquet'),index=False)
 save(p.with_suffix('.json'),dict(proof=proof(),input=digest,weights=sha(p),pred=sha(p.with_suffix('.parquet')),CUDA=True,reload=True,train=n,held=len(o),choices=[dict(adjusted=int((ext!=0).sum()),mean_weight=float(g.mean()),swappable=int(o.swappable.sum()))],peak=t.cuda.max_memory_allocated(),GPU=t.cuda.get_device_name()))
 print(run,round(time.time()-begin,2),flush=True)
runs={}
for run,digest in read(I/'TRAIN_INPUTS.json')['files'].items():
 p=A/'fit'/(run+'.json')
 if p.exists():assert read(p)['proof']==proof() and read(p)['input']==digest
 else:
  if time.time()-begin>195:sys.exit(3)
  work(run,digest);t.cuda.empty_cache()
 runs[run]=sha(p)
save(A/'FITTED.json',dict(proof=proof(),runs=runs,CUDA=True,final_slice=time.time()-begin))

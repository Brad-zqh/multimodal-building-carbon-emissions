from common import *
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import numpy as np,pandas as pd,sys,torch as t
from torch import nn
from torch.nn import functional as F
from scipy.sparse import csr_matrix
begin=time.time()
assert t.cuda.is_available() and '5070 Ti' in t.cuda.get_device_name()
t.set_num_threads(2);t.cuda.set_per_process_memory_fraction(650*2**20/t.cuda.get_device_properties(0).total_memory)
t.backends.cuda.matmul.allow_tf32=False
reg=read(A/'REGISTRATION.json');assert reg['proof']==proof()
for k,h in reg['files'].items():assert sha(k)==h,k
meta=pd.concat([pd.read_parquet(U/(l+'_uses.parquet')) for l in 'BH'])
pts=pd.read_parquet(V/'cache/points.parquet')
pv=np.load(V/'cache/point_v.npy',mmap_mode='r')
photo=np.load(Q/'cache/photos.npy',mmap_mode='r')
topics=np.load(L/'cache/operating.npz')['totals']
sy=pd.read_parquet(M).sort_values('site')
place=pd.factorize(sy.place)[0]
seeds=[42,123,2026];K=21
gpu=lambda x:t.as_tensor(x,device='cuda')
kind=t.arange(K,device='cuda')%7
def netparam(i,j):
 blocks=[]
 for seed in seeds:
  g=t.Generator().manual_seed(seed+i*30+j)
  blocks.append(t.randn((i,j),generator=g)*(.6/i**.5))
 return nn.Parameter(t.stack(blocks).repeat_interleave(7,0))
class Fusion(nn.Module):
 def __init__(self,width):
  super().__init__()
  self.l1=netparam(width,16);self.l2=netparam(16,8);self.l3=netparam(8,3)
  self.b1=nn.Parameter(t.zeros(K,1,16));self.b2=nn.Parameter(t.zeros(K,1,8))
  self.full=nn.ParameterList([nn.Parameter(t.zeros(d,K,5)) for d in (768,768,20)])
  self.pc=nn.ParameterList([nn.Parameter(t.zeros(48,K,5)) for i in range(3)])
 def forward(self,xx,cc,context,use,perm,ii):
  gate=t.tanh(t.bmm(context[ii].expand(K,-1,-1),self.l1)+self.b1)
  gate=1+.6*t.tanh(t.bmm(t.tanh(t.bmm(gate,self.l2)+self.b2),self.l3)).permute(1,0,2)
  vals=[]
  for i in range(3):
   def project(z,w,idx):
    y=(z[idx]@w.flatten(1)).view(len(idx),-1,5)
    return (y*use[ii,None,:]).sum(2)
   term=project(xx[i],self.full[i],ii)
   term[:,3::7]=project(xx[i],self.full[i][:,3::7],perm[ii])
   term[:,2::7]=project(cc[i],self.pc[i][:,2::7],ii)
   term=term*(kind!=(4 if i==2 else 5))
   vals.append(term)
  return (gate*t.stack(vals,2)).sum(2)
 def penalty(self):
  ridge=sum(a.square().sum((0,2))for a in [*self.full,*self.pc])
  weight=sum(a.square().sum((1,2))for a in [self.l1,self.l2,self.l3,self.b1,self.b2])
  return 24*ridge+.015*weight
def fit(run,digest):
 path=I/'inputs'/(run+'.npz');assert sha(path)==digest
 d=np.load(path);n=len(d['y']);m=len(d['base'])
 x=gpu(d['x'][:,:-6]).double();y=gpu(d['y']).double();w=gpu(d['weight']).double();area=gpu(d['area']).double()
 q=meta[meta.run==run].sort_values('row').reset_index(drop=True)
 assert np.array_equal(q.row,np.arange(m)) and q.yr[:n].max()<q.yr[n:].min() and not set(q.id[:n])&set(q.id[n:])
 assert q.role[:n].eq('train').all() and q.role[n:].eq('held').all()
 group,names=pd.factorize(q.usegroup,sort=True);assert len(names)==4
 use=F.one_hot(gpu(group),4).float();year=gpu(q.yr.values)
 p=V/'factor'/(run+'.json');r=read(p)
 assert sha(p)==read(V/'FACTORIAL.json')['runs'][run] and sha(p.with_suffix('.parquet'))==r['pred']
 o=pd.read_parquet(p.with_suffix('.parquet'))[['id','yr','run','x','y','area','FG','PST','usegroup']].copy()
 np.testing.assert_array_equal(q.iloc[n:][['id','yr','usegroup']],o[['id','yr','usegroup']]);o['prior']=o.PST
 area[n:]=gpu(o.area.values)/1000
 assert np.array_equal(q.yr.values[q.role=='held'],o.yr)
 def robust(z):
  a=z[:n];v=w;eye=6*t.eye(z.shape[1],device='cuda',dtype=t.float64)
  for j in range(6):
   xt=a.T*v;b=t.linalg.solve(xt@a+eye,xt@y);v=w*(.35/(y-a@b).abs().clamp(min=.35))
  return b,z@b
 old,check=robust(x);fg=gpu(d['base']).double()
 assert abs(check-fg).max()<2e-4
 fg[n:]=t.log(gpu(o.FG.values)/area[n:]+.1)
 z=x.clone();z[:,4]=0
 parts=[t.relu(t.log(area/k)).clip(max=3) for k in [100,250]]+[x[:,1]*x[:,2]]
 z=t.cat([z,*[.35*a[:,None]*use for a in parts]],1)
 b,anchor=robust(z)
 saved=dict(original=old,numeric=b,fg=fg[n:],anchor=anchor[n:],area=area[n:])
 o['N']=((anchor[n:].clip(-3,15).exp()-.1).clip(min=0)*area[n:]).cpu().numpy()
 del x,z,check
 path=E/'cache'/(run+'.npz');assert sha(path)==read(E/'INPUTS.json')['windows'][run]
 loc=pts[pts['mode']==run[0]].iloc[np.load(path)['idx']].reset_index(drop=True)
 assert np.array_equal(loc[['id','yr']],q[['id','yr']])
 mask=d['mask'];perm=d['perm'].astype(np.int64)
 assert np.array_equal(mask,mask[perm]) and np.array_equal(q[['role','yr','usegroup']],q.iloc[perm][['role','yr','usegroup']])
 ok=mask[:,0];point=loc.point.values
 assert min(point[ok])>=0 and not set(point[:n][ok[:n]])&set(point[n:][ok[n:]])
 root=Q if run[0]=='B'else T
 path=root/'cache'/(run+'.npz');assert sha(path)==read(root/'ATTACH.json')['runs'][run]
 store=np.load(path);inputs=[]
 for j in range(3):
  if j==0:
   vv=t.zeros((m,768),device='cuda')
   for rows in np.array_split(np.flatnonzero(ok),8):
    if len(rows):vv[rows]=gpu(pv[point[rows]]).mean(1)
  else:
   k=str(2-j)+'1';mat=csr_matrix((store[k+'data'],store[k+'indices'],store[k+'indptr']),shape=(m,len(sy)))
   mat.check_format(full_check=True)
   assert np.array_equal(mask[:,j],np.diff(mat.indptr)>0)
   assert not np.intersect1d(place[mat[:n].indices],place[mat[n:].indices]).size
   assert np.array_equal(sy.year.values[mat.indices],np.repeat(q.yr.values,np.diff(mat.indptr)))
   vv=t.zeros((m,768 if j==1 else 20),device='cuda')
   for lo in range(0,m,1024):
    sub=mat[lo:lo+1024];jj=np.unique(sub.indices)
    if not len(jj):continue
    sub=sub[:,jj].tocsr();sub.sort_indices()
    sp=t.sparse_csr_tensor(gpu(sub.indptr),gpu(sub.indices),gpu(sub.data),size=sub.shape,device='cuda',check_invariants=True)
    if j==1:vv[lo:lo+sub.shape[0]]=t.sparse.mm(sp,gpu(photo[jj]))
    else:
     a=gpu(topics[jj]).float()
     v=t.sparse.mm(sp,t.cat([a,a*a],1));vv[lo:lo+sub.shape[0]]=t.stack([v[:,:10],v[:,10:].sqrt()],2).flatten(1)
    del sp
  h=gpu(mask[:,j]);mu=vv[:n][h[:n]].mean(0);saved['mu'+str(j)]=mu
  if j<2:vv=F.normalize(vv-mu)
  else:
   sd=vv[:n][h[:n]].std(0).clamp(min=1e-6);saved['sd']=sd
   vv=.125*((vv-mu)/sd).clip(-3,3)
  vv[~h]=0;inputs.append(vv)
 cc=[F.normalize(gpu(d['new'][:,j]))for j in range(3)]
 inputs0=inputs+cc
 # Only older training rows determine centring and references.
 err=t.stack([y-anchor[:n],y-fg[:n]],1)
 for c in range(4):
  hit=gpu(group==c)
  for yr in t.unique(year[:n]):
   good=hit[:n]&(year[:n]==yr)
   if good.any():err[good]-=(err[good]*w[good,None]).sum(0)/w[good].sum()
  for j,arr in enumerate(inputs0):
   hh=hit&gpu(mask[:,j%3]);h=hh[:n]
   if not h.any():arr[hh]=0;continue
   def mean(flag):return (w[flag,None].float()*arr[:n][flag]).sum(0)/w[flag].float().sum()
   last=mean(h)
   for yr in sorted(t.unique(year[:n][h]).tolist()):
    good=h&(year[:n]==yr);avg=mean(good)
    arr[:n][good]-=avg;saved[f'm{c}_{j}_{yr}']=avg
    if good.sum()>=15:last=avg
   arr[n:][hh[n:]]-=last;saved[f'ref{c}_{j}']=last
 ctx=gpu(d['x']).float();basis=t.exp(-.5*(gpu(d['dist'])+gpu(d['lag']))).float()
 context=t.cat([ctx[:,:7],ctx[:,-6:],basis,use,gpu(mask).float()],1)
 groups=t.cat([t.ones(m,1,device='cuda'),use],1)
 args=(inputs,cc,context,groups,gpu(perm))
 e=err[:,(kind==6).long()]
 target=t.where(kind==1,e.clip(-.35,.35),.35*t.tanh(e/.12)).float()
 scale=t.stack([anchor[:n],fg[:n]],1)[:,(kind==6).long()]
 wt=w[:,None]*(((scale.exp()-.1)*area[:n,None]).clip(100,10000)/1000).sqrt()
 wt=(wt/wt.mean(0)).float()
 assert all(a.is_cuda and a.isfinite().all()for a in [*inputs0,context,target,wt,groups])
 net=Fusion(context.shape[1]).cuda()
 opt=t.optim.Adam(net.parameters(),lr=.008,fused=True)
 losses=[];grads=t.zeros(K,3,device='cuda')
 for epoch in range(24):
  opt.zero_grad(set_to_none=True);ls=t.zeros(K,device='cuda')
  for ii in t.arange(n,device='cuda').split(1024):
   raw=net(*args,ii)
   loss=.5*((raw-target[ii]).square()*wt[ii]).sum(0)
   assert raw.is_cuda and loss.is_cuda
   loss.sum().backward();ls+=loss.detach()
  penalty=net.penalty();penalty.sum().backward()
  assert all(a.is_cuda and a.grad.is_cuda and a.grad.isfinite().all()for a in net.parameters())
  for j in range(3):grads[:,j]+=net.full[j].grad.abs().sum((0,2))+net.pc[j].grad.abs().sum((0,2))
  losses.append((ls+penalty).detach().cpu().tolist());opt.step()
 assert (grads[kind<4]>0).all() and (grads[kind==5,:2]==0).all() and (grads[kind==4,2]==0).all()
 assert (grads[kind==6]>0).all() and (grads[kind==4,:2]>0).all() and (grads[kind==5,2]>0).all()
 def predict(model):
  with t.no_grad():
   raw=t.cat([model(*args,ii)for ii in t.arange(n,m,device='cuda').split(1024)])
   ref=t.where(kind==6,fg[n:,None],anchor[n:,None])
   return raw,((t.exp((ref+.18*t.tanh(raw.double()/.18)).clip(-3,15))-.1).clip(min=0)*area[n:,None])
 raw,pred=predict(net);assert pred.isfinite().all()
 saved.update(perm=gpu(perm),point=gpu(point),net=net.state_dict(),raw=raw,grads=grads,group_names=list(map(str,names)),width=context.shape[1])
 p=A/'fit'/(run+'.pt');t.save(saved,p)
 fresh=Fusion(context.shape[1]).cuda();fresh.load_state_dict(t.load(p,weights_only=True,map_location='cuda')['net'])
 t.testing.assert_close(pred,predict(fresh)[1],atol=1e-7,rtol=1e-8)
 for j,name in enumerate(ARMS[:-1]):
  o[name]=pred[:,j::7].mean(1).cpu().numpy()
  for l,seed in enumerate(seeds):o[name+str(seed)]=pred[:,7*l+j].cpu().numpy()
 o.to_parquet(p.with_suffix('.parquet'),index=False)
 save(p.with_suffix('.json'),dict(proof=proof(),input=digest,weights=sha(p),pred=sha(p.with_suffix('.parquet')),CUDA=True,reload=True,train=n,held=m-n,losses=losses,choices=[dict(arm=ARMS[j%7],seed=seeds[j//7],street=g[0],photo=g[1],review=g[2])for j,g in enumerate(grads.cpu().tolist())],peak=t.cuda.max_memory_allocated(),GPU=t.cuda.get_device_name()))
 print(run,round(time.time()-begin,2),t.cuda.max_memory_allocated(),flush=True)
runs={}
for run,digest in read(I/'TRAIN_INPUTS.json')['files'].items():
 p=A/'fit'/(run+'.json')
 if p.exists():assert read(p)['proof']==proof() and read(p)['input']==digest
 else:
  if time.time()-begin>195:sys.exit(3)
  fit(run,digest);t.cuda.empty_cache()
 runs[run]=sha(p)
save(A/'FITTED.json',dict(proof=proof(),runs=runs,CUDA=True,final_slice=time.time()-begin))



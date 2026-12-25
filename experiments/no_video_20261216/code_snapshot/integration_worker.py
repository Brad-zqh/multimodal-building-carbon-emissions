from pathlib import Path
import os,sys,time,json,hashlib,traceback,threading,subprocess
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import numpy as np
import torch as t
from torch import nn
from torch.nn import functional as F
A=Path(__file__).resolve().parent
smoke='--smoke' in sys.argv
O=A/('smoke' if smoke else 'results');O.mkdir(exist_ok=True)
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):
 q=O/(p+'.pending');q.write_text(json.dumps(d,allow_nan=False));q.replace(O/p)
t.set_num_threads(2)
assert t.cuda.is_available()
name=t.cuda.get_device_name()
assert ('5070 Ti' if sys.platform=='win32' else 'A800') in name
cap=(650*2**20 if sys.platform=='win32' else 8*2**30)
t.cuda.set_per_process_memory_fraction(cap/t.cuda.get_device_properties(0).total_memory)
t.backends.cuda.matmul.allow_tf32=False
t.backends.cudnn.allow_tf32=False
proof=read(A/'TRAIN_INPUTS.json')
assert proof['worker']==sha(Path(__file__))
save('STARTED.json',dict(device=name,torch=str(t.__version__),cuda=True,input=sha(A/'TRAIN_INPUTS.json'),code=sha(Path(__file__)),smoke=smoke))
N=18;arms=['numeric','legacy','uniform','query','shuffled','noText'];seeds=[42,123,2026]
kinds=(t.arange(N,device='cuda')%6)
samples=[];begin=time.time()
def monitor():
 while True:
  try:
   z=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],timeout=4).decode().strip().splitlines()[0]
   samples.append([round(time.time()-begin,2),*[int(i)for i in z.split(',')]])
   save('GPU.json',dict(device=name,samples=samples[-500:],peak_allocated=t.cuda.max_memory_allocated()))
  except Exception:pass
  time.sleep(1)
threading.Thread(target=monitor,daemon=True).start()
class Linear(nn.Module):
 def __init__(self,i,o,zero=False):
  super().__init__()
  gs=[t.Generator().manual_seed(s+991*i+31*o) for s in seeds]
  w=t.stack([t.empty(i,o).uniform_(-np.sqrt(3/i),np.sqrt(3/i),generator=g)for g in gs]).repeat_interleave(6,0)
  self.w=nn.Parameter(w*(0 if zero else 1));self.b=nn.Parameter(t.zeros(N,1,o))
 def forward(self,x):return t.bmm(x,self.w)+self.b
class Norm(nn.Module):
 def __init__(self):
  super().__init__();self.w=nn.Parameter(t.ones(N,1,96));self.b=nn.Parameter(t.zeros(N,1,96))
 def forward(self,x):return F.layer_norm(x,(96,))*self.w+self.b
class Net(nn.Module):
 def __init__(self,d):
  super().__init__()
  self.scale=nn.Parameter(t.zeros(N,1,2))
  self.ctx=nn.Sequential(Linear(d+24,64),nn.GELU(),Linear(64,32),nn.GELU())
  self.src=nn.ModuleList([Linear(48,16)for _ in range(3)])
  self.query=Linear(32,16)
  self.first=nn.Sequential(Linear(81,96),Norm(),nn.GELU())
  self.second=nn.Sequential(Linear(96,96),Norm(),nn.GELU())
  self.coeff=Linear(10,10,True) if False else Linear(96,10,True)
  self.res=Linear(96,1,True)
 def forward(self,d,ii):
  x,new,old,mask,base,area,dist,lag,perm=d
  ex=lambda z:z[ii].unsqueeze(0).expand(N,-1,-1)
  sc=1+.5*self.scale.tanh()
  prox=t.exp(-.5*(ex(dist)*sc[:,:,0:1]+ex(lag)*sc[:,:,1:2]))
  z=self.ctx(t.cat([ex(x),prox],2))
  v=ex(new.flatten(1)).reshape(N,len(ii),3,48)
  v=t.where((kinds==1)[:,None,None,None],ex(old.flatten(1)).reshape(N,len(ii),3,48),v)
  vv=ex(new[perm].flatten(1)).reshape(N,len(ii),3,48)
  v=t.where((kinds==4)[:,None,None,None],vv,v)
  v=v*(kinds!=0)[:,None,None,None]
  mk=ex(mask).bool()&~((kinds==5)[:,None,None]&(t.arange(3,device='cuda')==2)[None,None])
  token=t.stack([h(v[:,:,j]).tanh()for j,h in enumerate(self.src)],2)
  score=(token*self.query(z).unsqueeze(2)).sum(3)/4
  score=t.where((kinds==2)[:,None,None],t.zeros_like(score),score)
  score=score.masked_fill(~mk,-t.inf)
  prob=t.softmax(t.cat([score,t.zeros_like(score[:,:,:1])],2),2)[:,:,:3]
  fused=(token*prob.unsqueeze(-1)).flatten(2)
  b=base[ii].expand(N,-1)
  h=self.first(t.cat([z,fused,b[:,:,None]],2));h=h+self.second(h)
  shift=.03*(self.coeff(h).tanh()*ex(x)[:,:,:10]).sum(2)+.2*self.res(h).tanh().squeeze(2)
  delta=.25*t.tanh(shift/.25)
  return b+delta,delta,prob
done={}
for run,digest in proof['files'].items():
 if smoke and done:break
 out=O/(run+'.json')
 if out.exists():
  r=read(out);assert r['input']==digest and r['worker']==proof['worker'];done[run]=sha(out);continue
 p=(A/'inputs' if (A/'inputs').is_dir() else A)/(run+'.npz')
 assert sha(p)==digest
 a=np.load(p)
 gpu=lambda z:t.as_tensor(z,device='cuda')
 d=tuple(gpu(a[k]).float() for k in ['x','new','old','mask','base','area','dist','lag'])+(gpu(a['perm']).long(),)
 y=gpu(a['y']);w=gpu(a['weight']);n=len(y);m=len(d[0])
 assert all(v.is_cuda and t.isfinite(v).all()for v in d) and y.is_cuda
 assert (d[8][:n]<n).all() and (d[8][n:]>=n).all()
 t.manual_seed(2026);net=Net(a['x'].shape[1]).cuda()
 opt=t.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.02,fused=True)
 epochs=2 if smoke else 48;start=time.time();step=0;grad=t.zeros(N,3,device='cuda')
 for epoch in range(epochs):
  rng=t.Generator(device='cuda').manual_seed(2026+epoch)
  for ii in t.randperm(n,device='cuda',generator=rng).split(512):
   opt.zero_grad(set_to_none=True)
   eta,delta,prob=net(d,ii)
   pred=(eta.clamp(-3,15).exp()-.1).clamp(min=0)*d[5][ii]
   unit=t.quantile((y.exp()-.1)*d[5][:n],.75).clamp(min=1)
   actual=(y[ii].exp()-.1)*d[5][ii]
   loss=((.68*((pred-actual).square()+25).sqrt()/unit+.25*((eta-y[ii]).square()+.0025).sqrt()+.08*delta.square())*w[ii]).mean(1)
   assert loss.is_cuda and loss.isfinite().all()
   loss.sum().backward()
   assert all(p.is_cuda and (p.grad is None or p.grad.is_cuda and p.grad.isfinite().all())for p in net.parameters())
   for j,src in enumerate(net.src):grad[:,j]+=src.w.grad.abs().sum((1,2)).detach()
   norm=t.stack([p.grad.flatten(1).square().sum(1) for p in net.parameters() if p.grad is not None]).sum(0).sqrt().clamp(min=1e-8)
   scale=(5/norm).clamp(max=1)
   for p in net.parameters():
    if p.grad is not None:p.grad.mul_(scale.reshape(N,*([1]*(p.ndim-1))))
   opt.step();step+=1
  if (epoch+1)%8==0:save('PROGRESS.json',dict(run=run,epoch=epoch+1,steps=step,seconds=time.time()-start))
 net.eval()
 with t.inference_mode():
  values=t.cat([net(d,ii)[0]for ii in t.arange(n,m,device='cuda').split(512)],1)
  probs=t.cat([net(d,ii)[2]for ii in t.arange(n,m,device='cuda').split(512)],1)
  pred=(values.clamp(-3,15).exp()-.1).clamp(min=0)*d[5][n:]
 state=O/(run+'.pt')
 t.save(net.state_dict(),state);fresh=Net(a['x'].shape[1]).cuda();fresh.load_state_dict(t.load(state,map_location='cuda',weights_only=True));fresh.eval()
 with t.inference_mode():replay=t.cat([fresh(d,ii)[0]for ii in t.arange(n,m,device='cuda').split(512)],1)
 t.testing.assert_close(replay,values,rtol=1e-6,atol=1e-6)
 assert grad[kinds>=2].sum()>0
 np.savez_compressed(O/(run+'_pred.npz'),pred=pred.cpu().numpy().reshape(3,6,-1),attention=probs.cpu().numpy().reshape(3,6,-1,3),grad=grad.cpu().numpy())
 r=dict(input=digest,worker=proof['worker'],device=name,held=m-n,train=n,seeds=seeds,arms=arms,epochs=epochs,steps=step,CUDA_forward=True,CUDA_backward=True,reload=True,peak=t.cuda.max_memory_allocated(),seconds=time.time()-start,rows_per_second=n*epochs/(time.time()-start),weights=sha(state),pred=sha(O/(run+'_pred.npz')))
 save(run+'.json',r);done[run]=sha(out);print(run,round(r['seconds'],1),flush=True)
 del net,opt,fresh,d,grad,pred,values,probs,y,w,eta,delta,loss
 t.cuda.empty_cache()
save('FINISHED.json',dict(runs=done,smoke=smoke,device=name,seconds=time.time()-begin,input=sha(A/'TRAIN_INPUTS.json'),worker=proof['worker']))

"""Original frozen architecture definition; no fitted weights or training driver."""
import math
def model_type():
    import torch
    from torch import nn
    from torch.nn import functional as F
    class Linear(nn.Module):
        def __init__(self,A,i,o,zero=False):
            super().__init__();one=nn.Linear(i,o)
            if zero:nn.init.zeros_(one.weight);nn.init.zeros_(one.bias)
            self.weight=nn.Parameter(one.weight.T[None].repeat(A,1,1));self.bias=nn.Parameter(one.bias[None,None].repeat(A,1,1))
        def forward(self,x):return torch.bmm(x,self.weight)+self.bias
    class Norm(nn.Module):
        def __init__(self,A,width):super().__init__();self.weight=nn.Parameter(torch.ones(A,1,width));self.bias=nn.Parameter(torch.zeros(A,1,width))
        def forward(self,x):return F.layer_norm(x,(x.shape[-1],),eps=1e-5)*self.weight+self.bias
    class Fusion(nn.Module):
        def __init__(self,A,cw,widths,terms,specs):
            super().__init__();assert A==len(specs);self.context=nn.Sequential(Linear(A,cw+96,64),nn.GELU(),Linear(A,64,32),nn.GELU());self.sources=nn.ModuleList(nn.Sequential(Linear(A,w,16),nn.Tanh())for w in widths);self.query=Linear(A,32,16);self.proximity=nn.Sequential(Linear(A,2,16),nn.GELU(),Linear(A,16,1,True));self.register_buffer('distance_mask',torch.tensor([[1.,float(c['temporal'])]for c in specs])[:,None,None,:])
            self.first=nn.Sequential(Linear(A,145,96),Norm(A,96),nn.GELU());self.second=nn.Sequential(Linear(A,96,96),Norm(A,96),nn.GELU());self.coefficient=Linear(A,96,terms,True);self.residual=Linear(A,96,1,True)
            self.register_buffer('identity',torch.tensor([c['representation']=='identity'for c in specs])[:,None,None]);self.register_buffer('gamma',torch.tensor([c['gamma']for c in specs])[:,None,None])
        def forward(self,f,ix):
            distance=f['distance'][ix][None]*self.distance_mask;shape=distance.shape;modulation=self.proximity(distance.clamp(0,8).flatten(1,2)).reshape(shape[0],shape[1],96);proximity=torch.exp(-.5*distance.square().sum(3))*(1+.5*modulation.tanh());state=self.context(torch.cat((f['context'][:,ix],proximity),2));mask=f['mask'][:,ix];tokens=torch.stack([e(v[:,ix])for e,v in zip(self.sources,f['sources'])],2);tokens=torch.where(mask[:,:,:,None],tokens,0.)
            score=(tokens*self.query(state)[:,:,None]).sum(3)/4.;score=score.masked_fill(~mask,-torch.inf);weight=torch.softmax(torch.cat((score,torch.zeros_like(score[:,:,:1])),2),2)[:,:,:-1]
            weighted=tokens*weight[:,:,:,None];pooled=weighted.sum(2).repeat(1,1,7)/math.sqrt(7);content=torch.where(self.identity,weighted.flatten(2),pooled)
            anchor=f['anchor'][ix][None].expand(state.shape[0],-1);fused=self.first(torch.cat((state,content,anchor[:,:,None].clamp(0,20)),2));fused=fused+self.second(fused)
            w=self.gamma*self.coefficient(fused).tanh();res=.7*self.residual(fused).squeeze(-1).tanh();raw=(w*f['terms'][ix][None]).sum(2)+res;delta=1.5*(raw/1.5).tanh();return anchor+delta,delta,weight
    return torch,Fusion

"""Original frozen architecture definition; no fitted weights or training driver."""
import math
def modules():
    import torch
    from torch import nn
    class Linear(nn.Module):
        def __init__(self,A,i,o,zero=False):
            super().__init__();one=nn.Linear(i,o)
            if zero:nn.init.zeros_(one.weight);nn.init.zeros_(one.bias)
            self.weight=nn.Parameter(one.weight.T[None].repeat(A,1,1));self.bias=nn.Parameter(one.bias[None,None].repeat(A,1,1))
        def forward(self,x):return torch.bmm(x,self.weight)+self.bias
    class Fusion(nn.Module):
        def __init__(self,A,context_width,widths,terms,architecture):
            super().__init__();self.architecture=architecture;self.A=A
            self.context=nn.Sequential(Linear(A,context_width,32),nn.Tanh(),Linear(A,32,16),nn.Tanh())
            self.sources=nn.ModuleList(nn.Sequential(Linear(A,w,16),nn.Tanh()) for w in widths)
            self.query=Linear(A,16,16);self.fusion=nn.Sequential(Linear(A,33,32),nn.Tanh())
            self.residual=Linear(A,32,1,True)
            if architecture=='B':self.coefficient=Linear(A,32,terms,True)
        def forward(self,f,ix):
            state=self.context(f['context'][:,ix]);mask=f['mask'][:,ix]
            tokens=torch.stack([encoder(value[:,ix]) for encoder,value in zip(self.sources,f['sources'])],2)
            tokens=torch.where(mask[:,:,:,None],tokens,0.)
            score=(tokens*self.query(state)[:,:,None]).sum(3)/4.
            score=score.masked_fill(~mask,-torch.inf)
            weight=torch.softmax(torch.cat((score,torch.zeros_like(score[:,:,:1])),2),2)[:,:,:-1]
            content=(tokens*weight[:,:,:,None]).sum(2)
            anchor=f['anchor'][ix][None].expand(self.A,-1)
            fused=self.fusion(torch.cat((state,content,anchor[:,:,None].clamp(0,20)),2))
            if self.architecture=='A':
                delta=.7*self.residual(fused).squeeze(-1).tanh();eta=anchor+delta
            else:
                w=.10*self.coefficient(fused).tanh();res=.35*self.residual(fused).squeeze(-1).tanh()
                eta=((1+w)*f['terms'][ix][None]).sum(2)+res;delta=eta-anchor
            return eta,delta,weight
    return torch,nn,Fusion

"""Documented local scalar colour mappings. Equal values always share a colour.

Values, positions, bin counts, masks, and intervals are not modified. Empty
density cells remain white. A physical zero remains pale in signed maps.
"""
import numpy as np
from matplotlib.colors import Normalize,ListedColormap,to_rgb
ANCHORS=['#116B4E','#58A878','#B8DCC5','#F5F3EF','#DCC5E9','#A467BC','#652C86']
POSITIONS=np.array([0.,.24,.40,.50,.60,.76,1.])
RGB_XYZ=np.array([[.4124564,.3575761,.1804375],[.2126729,.7151522,.0721750],[.0193339,.1191920,.9503041]])
WHITE=np.array([.95047,1.,1.08883])
def rgb_to_lab(rgb):
 rgb=np.asarray(rgb,float);lin=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4);xyz=(lin@RGB_XYZ.T)/WHITE;d=6/29;f=np.where(xyz>d**3,np.cbrt(xyz),xyz/(3*d*d)+4/29);return np.stack([116*f[...,1]-16,500*(f[...,0]-f[...,1]),200*(f[...,1]-f[...,2])],axis=-1)
def lab_to_rgb(lab):
 lab=np.asarray(lab,float);fy=(lab[...,0]+16)/116;f=np.stack([fy+lab[...,1]/500,fy,fy-lab[...,2]/200],axis=-1);d=6/29;xyz=np.where(f>d,f**3,3*d*d*(f-4/29))*WHITE;lin=xyz@np.linalg.inv(RGB_XYZ).T;return np.clip(np.where(lin<=.0031308,12.92*lin,1.055*np.maximum(lin,0)**(1/2.4)-.055),0,1)
LAB=np.array([[39.,-30.,12.],[64.,-29.,13.],[84.,-15.,7.],[97.,0.,0.],[84.,13.,-13.],[64.,25.,-27.],[39.,27.,-30.]]);ANCHORS=['#'+''.join(f'{int(v):02x}'for v in np.rint(c*255))for c in lab_to_rgb(LAB)];SAMPLE=np.linspace(0,1,1537);RAMP=lab_to_rgb(np.column_stack([np.interp(SAMPLE,POSITIONS,LAB[:,i])for i in range(3)]));BALANCED_CMAP=ListedColormap(RAMP,name='Balanced_green_plum_CIELAB')
class QuantileNorm(Normalize):
 def __init__(self,values):
  v=np.asarray(values,float).ravel();v=v[np.isfinite(v)];assert len(v);self.knots,ct=np.unique(v,return_counts=True);self.median=float(np.median(v))
  if len(self.knots)==1:self.probs=np.array([.5])
  else:
   p=np.cumsum(ct)-.5*ct;self.probs=(p-p[0])/(p[-1]-p[0])
  super().__init__(float(v.min()),float(v.max()),clip=False)
 def __call__(self,value,clip=None):
  x=np.ma.asarray(value);return np.ma.array(np.interp(x,self.knots,self.probs),mask=np.ma.getmaskarray(x))
 def inverse(self,value):return np.interp(value,self.probs,self.knots)
class SignedQuantileNorm(Normalize):
 def __init__(self,values):
  v=np.asarray(values,float).ravel();v=v[np.isfinite(v)];assert len(v);neg=v[v<0];pos=v[v>0];xs=[];ts=[]
  for z,lo,hi in [(neg,0.,.45),(pos,.55,1.)]:
   if len(z):
    k,c=np.unique(z,return_counts=True)
    if len(k)==1:t=np.array([lo if lo==0 else hi])
    else:
     p=np.cumsum(c)-.5*c;t=lo+(hi-lo)*(p-p[0])/(p[-1]-p[0])
    xs.extend(k);ts.extend(t)
  xs.append(0.);ts.append(.5);ix=np.argsort(xs);self.knots=np.array(xs)[ix];self.probs=np.array(ts)[ix];super().__init__(float(min(0.,v.min())),float(max(0.,v.max())),clip=False)
 def __call__(self,value,clip=None):
  x=np.ma.asarray(value);return np.ma.array(np.interp(x,self.knots,self.probs),mask=np.ma.getmaskarray(x))
 def inverse(self,value):return np.interp(value,self.probs,self.knots)

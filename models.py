"""Compact original NumPy implementations of causal method adaptations.

SAITS-style: two strictly past (diagonally masked) attention reconstruction
blocks and learned convex mixing, supervised synthetic state target.
CSDI-style: causal attention conditioning and conditional residual DDPM
noise prediction. Not the authors' released implementations.
"""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[key]='1'
import numpy as np
from pathlib import Path
P=Path(__file__).resolve().parent
L=15; D=24; BATCH=96
IDX=[0,3,5]
def sigmoid(x): return 1/(1+np.exp(-np.clip(x,-30,30)))
def flat(a):return a.reshape(-1,a.shape[-1])
class Params:
 def __init__(self,seed):self.rng=np.random.default_rng(seed);self.p={};self.g={}
 def make(self,name,shape,scale=None):
  if len(shape)==1: a=np.zeros(shape,dtype='float32')
  else:a=(self.rng.normal(0,(np.sqrt(2/(shape[0]+shape[1])) if scale is None else scale),shape)).astype('float32')
  self.p[name]=a;return name
 def linear(self,x,w,b): return x@self.p[w]+self.p[b]
 def back(self,x,dy,w,b):
  self.g[w]=flat(x).T@flat(dy);self.g[b]=flat(dy).sum(0)
  return dy@self.p[w].T
 def adam(self,lr=0.001):
  if not hasattr(self,'m'):
   self.m={k:np.zeros_like(v) for k,v in self.p.items()};self.v={k:np.zeros_like(v) for k,v in self.p.items()};self.t=0
  self.t+=1
  mag=np.sqrt(sum(float(np.square(g).sum()) for g in self.g.values()))
  factor=min(1.,3./max(mag,1e-10))
  for k,g in self.g.items():
   g=g*factor;self.m[k]=.9*self.m[k]+.1*g;self.v[k]=.999*self.v[k]+.001*g*g
   self.p[k]-=lr*(self.m[k]/(1-.9**self.t))/(np.sqrt(self.v[k]/(1-.999**self.t))+1e-8)
  self.g={}
 def save(self,path):np.savez_compressed(path,**self.p)
 def load(self,path):
  f=np.load(path);assert set(f.files)==set(self.p);self.p={k:f[k] for k in f.files}
class Linear:
 def __init__(self,m,tag,di,do,scale=None):
  self.m=m;self.w=m.make(tag+'W',(di,do),scale);self.b=m.make(tag+'b',(do,))
 def fw(self,x):return self.m.linear(x,self.w,self.b)
 def bw(self,x,dy):return self.m.back(x,dy,self.w,self.b)
class Block:
 def __init__(self,m,tag,dim,hidden=D):
  self.h=hidden
  self.E=Linear(m,tag+'E',dim,hidden)
  self.Q=Linear(m,tag+'Q',hidden,hidden)
  self.K=Linear(m,tag+'K',hidden,hidden)
  self.V=Linear(m,tag+'V',hidden,hidden)
  self.F=Linear(m,tag+'F',hidden,hidden)
 def fw(self,x,cache=False):
  h=np.tanh(self.E.fw(x));q=self.Q.fw(h);k=self.K.fw(h);v=self.V.fw(h)
  # strictly earlier tokens; no future or diagonal. First token has zero context.
  allowed=np.tril(np.ones((x.shape[1],x.shape[1]),bool),-1)
  score=(q@k.transpose(0,2,1))/np.sqrt(self.h)
  score=np.where(allowed,score,-1e9)
  a=np.exp(score-score.max(-1,keepdims=True))*allowed
  a=a/np.maximum(a.sum(-1,keepdims=True),1e-12)
  z=h+a@v;o=np.tanh(self.F.fw(z))
  return (o,(x,h,q,k,v,a,z,o)) if cache else o
 def bw(self,cache,do):
  x,h,q,k,v,a,z,o=cache
  dz=self.F.bw(z,do*(1-o*o))
  da=dz@v.transpose(0,2,1);dv=a.transpose(0,2,1)@dz
  ds=a*(da-(da*a).sum(-1,keepdims=True))/np.sqrt(self.h)
  dq=ds@k;dk=ds.transpose(0,2,1)@q
  dh=dz+self.Q.bw(h,dq)+self.K.bw(h,dk)+self.V.bw(h,dv)
  return self.E.bw(x,dh*(1-h*h))
class SAITS:
 def __init__(self,seed=81001):
  self.m=Params(seed);self.a=Block(self.m,'A',30);self.h1=Linear(self.m,'O1',D,3,.02)
  self.b=Block(self.m,'B',33);self.h2=Linear(self.m,'O2',D,3,.02)
  self.mix=Linear(self.m,'G',D,3,.02)
 def fw(self,x,cache=False):
  hold=x[:,:,12:18][:,:,IDX]
  a,ca=self.a.fw(x,True);y1=hold+self.h1.fw(a)
  # Feed first reconstruction into block 2, replacing only missing direct features.
  mask=x[:,:,6:12][:,:,IDX];first=np.where(mask>0,x[:,:,:6][:,:,IDX],y1)
  u=np.concatenate([x,first],-1);b,cb=self.b.fw(u,True);y2=hold+self.h2.fw(b)
  g=sigmoid(self.mix.fw(b));out=g*y1+(1-g)*y2
  return (out,(a,ca,y1,mask,u,b,cb,y2,g)) if cache else out
 def train(self,x,y,w,lr):
  out,c=self.fw(x,True);a,ca,y1,mask,u,b,cb,y2,g=c
  den=3*w.sum();dy=2*w*(out-y)/den
  d1=dy*g+.25*2*w*(y1-y)/den;d2=dy*(1-g)+.25*2*w*(y2-y)/den
  dg=dy*(y1-y2)*g*(1-g)
  du=self.b.bw(cb,self.h2.bw(b,d2)+self.mix.bw(b,dg))
  d1+=du[:,:,-3:]*(1-mask)
  self.a.bw(ca,self.h1.bw(a,d1))
  loss=float((w*((out-y)**2)).sum()/den)
  self.m.adam(lr)
  return loss
# Conditional DDPM on residual between clean normalized state and causal hold.
K=16; DRAWS=16
BETA=np.linspace(.002,.44,K,dtype='float32');ALPHA=1-BETA;AB=np.cumprod(ALPHA)
# Fixed sine/cosine encoding of diffusion step
TIME=np.stack([np.sin((np.arange(K)+1)/K*np.pi*f) for f in [1,2,4,8]]+[np.cos((np.arange(K)+1)/K*np.pi*f) for f in [1,2,4,8]],axis=-1).astype('float32')
class CSDI:
 def __init__(self,scale,seed=81002):
  self.m=Params(seed);self.enc=Block(self.m,'C',30);self.scale=np.asarray(scale,dtype='float32')
  self.l1=Linear(self.m,'L1',D+3+8,48);self.l2=Linear(self.m,'L2',48,48);self.l3=Linear(self.m,'L3',48,3)
 def denoise(self,context,xt,k,cache=False):
  u=np.concatenate([context,xt,TIME[k]],axis=-1)
  h=np.tanh(self.l1.fw(u));j=np.tanh(self.l2.fw(h));o=self.l3.fw(j)
  return (o,(u,h,j)) if cache else o
 def train(self,x,y,w,lr,rng):
  ctx,c=self.enc.fw(x,True)
  hold=x[:,:,12:18][:,:,IDX]
  target=(y-hold)/self.scale
  k=rng.integers(0,K,x.shape[:2]);eps=rng.standard_normal(target.shape).astype('float32')
  xt=np.sqrt(AB[k,None])*target+np.sqrt(1-AB[k,None])*eps
  # standard noise-prediction objective.
  out,(u,h,j)=self.denoise(ctx,xt,k,True)
  dy=2*w*(out-eps)/(3*w.sum())
  dh=self.l2.bw(h,self.l3.bw(j,dy)*(1-j*j))
  du=self.l1.bw(u,dh*(1-h*h))
  self.enc.bw(c,du[:,:,:D])
  loss=float((w*((out-eps)**2)).sum()/(3*w.sum()))
  self.m.adam(lr);return loss
 def sample(self,context,hold,rng,draws=DRAWS):
  # context and hold have shape [n, d]. All draws share only the past/now conditioning.
  n=len(hold);c=np.broadcast_to(context[:,None,:],(n,draws,D)).reshape(n*draws,D)
  x=rng.standard_normal((n*draws,3)).astype('float32')
  for i in range(K-1,-1,-1):
   tt=np.full(n*draws,i)
   e=self.denoise(c,x,tt)
   x=(x-(BETA[i]/np.sqrt(1-AB[i]))*e)/np.sqrt(ALPHA[i])
   if i:
    sigma=np.sqrt(BETA[i]*(1-AB[i-1])/(1-AB[i]))
    x+=sigma*rng.standard_normal(x.shape).astype('float32')
  return x.reshape(n,draws,3)*self.scale+hold[:,None,:]
def blocks(x):return x.reshape(-1,L,x.shape[-1])
def train(kind,epochs):
 z=np.load(P/'fit.npz')
 x=blocks(z['features']);y=blocks(z['truth']);w=np.where(z['gap'].reshape(-1,L,1),2,1).astype('float32')
 # deterministic independent split of the development cohort for model validation,
 # preallocated first 12/16 people per factorial cell for fitting, remaining 4 for validation.
 idx=np.arange(len(z['truth']));train_idx=np.repeat(idx%16<12,180//L)
 train=np.flatnonzero(train_idx);val=np.flatnonzero(~train_idx)
 scale=np.std((y-x[:,:,12:18][:,:,IDX])[train],axis=(0,1)).clip(.1)
 m=SAITS() if kind=='saits' else CSDI(scale)
 rng=np.random.default_rng(81011 if kind=='saits' else 81012)
 log=[];best=np.inf
 # Select by development validation loss, NEVER calibration/test. Diffusion noise validation
 # uses a fixed realization for comparable epsilon prediction objective.
 for ep in range(epochs):
  batch=rng.permutation(train)
  lr=.002 if ep<epochs*2/3 else .0008
  losses=[]
  for j in range(0,len(batch),BATCH):
   k=batch[j:j+BATCH]
   loss=m.train(x[k],y[k],w[k],lr) if kind=='saits' else m.train(x[k],y[k],w[k],lr,rng)
   losses.append(loss)
  # validation objective, identical random noise each epoch for diffusion
  vl=[];vr=np.random.default_rng(81022)
  for j in range(0,len(val),BATCH):
   k=val[j:j+BATCH];xx=x[k];yy=y[k];ww=w[k]
   if kind=='saits': e=m.fw(xx)-yy
   else:
    co=m.enc.fw(xx);ki=vr.integers(0,K,xx.shape[:2]);eps=vr.standard_normal(yy.shape).astype('float32')
    target=(yy-xx[:,:,12:18][:,:,IDX])/scale
    xt=np.sqrt(AB[ki,None])*target+np.sqrt(1-AB[ki,None])*eps
    e=m.denoise(co,xt,ki)-eps
   vl.append(float((ww*e**2).sum()/(3*ww.sum())))
  v=np.mean(vl);log.append((ep+1,np.mean(losses),v))
  if v<best:
   best=v;m.m.save(P/f'{kind}_weights.npz')
   if kind=='csdi':np.save(P/'csdi_scale.npy',scale)
  print(kind,ep+1,round(log[-1][1],5),round(v,5),flush=True)
 np.savetxt(P/f'{kind}_training.csv',log,delimiter=',',header='epoch,training_loss,validation_loss',comments='')
 print('selected',kind,int(np.argmin(np.array(log)[:,2])+1),best,'parameters',sum(v.size for v in m.m.p.values()),flush=True)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('kind',choices=['saits','csdi']);p.add_argument('--epochs',type=int,default=30);a=p.parse_args()
 train(a.kind,a.epochs)

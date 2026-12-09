"""Analytic forward-mode tangent propagation for pilot.Model('A', True, 'native').
Exact mathematical JVP for LayerNorm, linear, GELU and masked softmax attention;
FP32 implementation audited against torch.func.jvp and reverse-mode references.
"""
import math
import numpy as np
import torch
from torch.nn import functional as F

@torch.no_grad()
def tangents(m,b,names,pars,basis):
    assert m.resid and not m.edges
    K=len(basis);p=dict(zip(names,pars));D=dict(zip(names,zip(*basis)))
    # Only parameter directions in each layer are nonzero. Track these indices
    # once and add their direct parameter tangents to propagated state tangents.
    nonzero={n:[i for i,d in enumerate(ds) if torch.count_nonzero(d).item()] for n,ds in D.items()}
    def d(n):return torch.stack(D[n])
    def linear(x,dx,n):
        w=p[n];z=F.linear(x,w);dz=F.linear(dx,w)
        for i in nonzero[n]:dz[i].add_(F.linear(x,D[n][i]))
        return z,dz
    def ln(x,dx,n,eps):
        xc=x-x.mean(-1,keepdim=True);iv=(xc.square().mean(-1,keepdim=True)+eps).rsqrt();h=xc*iv
        w=p[n+'.weight'];bias=p[n+'.bias'];dh=(dx-dx.mean(-1,keepdim=True)-h*(h*dx).mean(-1,keepdim=True))*iv
        out=h*w+bias;dy=dh*w
        for i in nonzero[n+'.weight']:dy[i].add_(h*D[n+'.weight'][i])
        for i in nonzero[n+'.bias']:dy[i].add_(D[n+'.bias'][i])
        return out,dy
    src,dst,start,bits,_=b
    x=torch.cat([m.src(src)+m.dst(dst)+m.role.weight[0],(m.src(start)+m.hop(bits)+m.role.weight[1])[:,None]],1)
    dx=torch.cat([d('src.weight')[:,src]+d('dst.weight')[:,dst]+d('role.weight')[:,0,None,None,:],(d('src.weight')[:,start]+torch.einsum('kdi,bi->kbd',d('hop.weight'),bits)+d('role.weight')[:,1,None,:])[:,:,None,:]],2)
    B,T,W=x.shape
    for j,op in enumerate(m.ops):
        n=f'ops.{j}';h,dh=ln(x,dx,n+'.norm',op.norm.eps);z,dz=linear(h,dh,n+'.a.weight')
        if not op.attention:
            # exact GELU: derivative Phi(z)+z*phi(z)
            dg=(.5*(1+torch.erf(z/math.sqrt(2)))+z*torch.exp(-.5*z.square())/math.sqrt(2*math.pi));u,du=linear(F.gelu(z),dz*dg,n+'.b.weight')
        else:
            q,k,v=z.reshape(B,T,3,4,W//4).permute(2,0,3,1,4).unbind(0)
            dq,dk,dv=dz.reshape(K,B,T,3,4,W//4).permute(3,0,1,4,2,5).unbind(0)
            scale=1/math.sqrt(W//4);s=(q@k.transpose(-1,-2))*scale;s=s.masked_fill(~m.mask,float('-inf'));a=s.softmax(-1)
            ds=(dq@k.transpose(-1,-2)+q@dk.transpose(-1,-2))*scale;da=a*(ds-(ds*a).sum(-1,keepdim=True));da=da.masked_fill(~m.mask,0.)
            h=(a@v).transpose(1,2).reshape(B,T,W);dh=(da@v+a@dv).transpose(2,3).reshape(K,B,T,W);u,du=linear(h,dh,n+'.b.weight')
        x=x+u;dx=dx+du
    h,dh=ln(x[:,-1],dx[:,:,-1],'norm',m.norm.eps);z,dz=linear(h,dh,'head.weight')
    return z,dz.permute(1,2,0).contiguous()

@torch.no_grad()
def directional(m,b,names,pars,basis,z):
    zz,T=tangents(m,b,names,pars,basis);T=T.double();p=z.double().softmax(-1);e=p-F.one_hot(b[-1],16);bb=(T*e[...,None]).sum((0,1)).numpy()/len(p);E=T-(p[...,None]*T).sum(1,keepdim=True);A=(p.sqrt()[...,None]*E).reshape(-1,len(basis)).numpy();H=A.T@A/len(p);strength=T.square().sum((0,1)).sqrt().numpy()
    return bb,H,strength,T

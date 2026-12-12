"""Softsign activation variant of the pinned residual branch."""
import numpy as np


def phi(z):
    return z/(1+np.abs(z))


def phi_prime(z):
    return (1+np.abs(z))**-2


def forward(p,m,s,alpha,r):
    u=phi(m@p[:64].reshape(8,8)+p[64:72])
    return (u/r+alpha*s)@p[72:80]+p[80]


def gradient(p,m,s,y,alpha,r):
    z=m@p[:64].reshape(8,8)+p[64:72]
    u=phi(z)
    h=u/r+alpha*s
    e=h@p[72:80]+p[80]-y
    d=(2/len(y))*e
    w=d[:,None]*p[None,72:80]*phi_prime(z)/r
    grad=np.concatenate(((m.T@w).ravel(),w.sum(axis=0),h.T@d,np.array([d.sum()])))
    return float(np.mean(e*e)),grad

"""Frozen local-adjoint diagnostic for the published residual_filter cap rule.
No training, selection, JRGO, or performance comparison.
Source: f1c844d0b645c437286819af359c9e96b66caf98.
"""
import importlib.util
import json
import math
import numpy as np

EPS = 1e-12  # engine.py filtered_branch(kind='cap')
TOL = 2e-12  # expressed after scaling the dot by EPS**2
U = np.array([.1, .2, .4, .6, .9, 1., 1.2, 2., 4.])
C = np.array([-1., -.999, -.95, -.9, -.8, -.75, -.7, -.5, 0., .5, 1.])
u, v, c = np.meshgrid(U, U, C, indexing='ij')
s = EPS * np.stack((u, np.zeros_like(u)), axis=-1)
b = EPS * np.stack((v*c, v*np.sqrt(np.maximum(0., 1.-c*c))), axis=-1)
sn, bn = np.linalg.norm(s, axis=-1), np.linalg.norm(b, axis=-1)
a = np.minimum(1., sn/np.maximum(bn, EPS))
reject = (s+b) * (s+a[..., None]*b)
dot = reject.sum(axis=-1) / EPS**2
formula = u*u + a*v*v + (1.+a)*u*v*c
assert np.max(np.abs(dot-formula)) < TOL

# This alternative is a numerical control, not a training intervention.
# v=0 needs no scaling; np.divide avoids computing an invalid ratio.
ratio = np.divide(sn, bn, out=np.ones_like(sn), where=bn>0)
safe_a = np.minimum(1., ratio)
safe_dot = ((s+b)*(s+safe_a[..., None]*b)).sum(axis=-1) / EPS**2
neg = dot < -TOL
possible = (u<v) & (v<1.)
assert not np.any(neg & ~possible)
assert np.array_equal(neg, formula < -TOL)
assert not np.any(safe_dot < -TOL)
min_idx = np.unravel_index(np.argmin(dot), dot.shape)

# Independent forward loss finite difference and explicit linear pullback.
# Same frozen construction as the repository's cap_geometry_check.py.
J = np.array([[-2., -3.], [0., 0.]])
p = np.array([1.,0.])
def loss(theta):
    x = theta*p
    z = x + J@x
    return .5*z[0]**2
y = p + J@p
skip = np.array([y[0],0.])
branch = J.T@skip
g = skip+branch
gc = skip+(np.linalg.norm(skip)/np.linalg.norm(branch))*branch
fd = (loss(1.+1e-6)-loss(1.-1e-6))/(2e-6)
assert abs(fd-g@p) < 1e-9 and (g@p)*(gc@p)<0
assert g@gc > 0 and loss(1.-.1*(gc@p)) > loss(1.)
threshold = -(0.2**2+0.2*0.4**2)/((1.+0.2)*0.2*0.4)
assert abs(threshold+0.75)<TOL
print(json.dumps({
    "numpy":np.__version__,"torch_import_available":importlib.util.find_spec("torch") is not None,
    "cases":int(dot.size),"published_rule_negative_dots":int(np.sum(neg)),
    "exact_cap_control_negative_dots":int(np.sum(safe_dot < -TOL)),
    "negative_outside_sub_eps_branch":int(np.sum(neg & ~possible)),
    "smallest_dot_over_eps2":float(dot[min_idx]),"min_u_v_cos":[float(x[min_idx]) for x in (u,v,c)],
    "example_cosine_threshold":threshold,
    "max_formula_abs_error_over_eps2":float(np.max(np.abs(dot-formula))),
    "projected_ground_truth":float(g@p),"projected_cap":float(gc@p),
    "finite_difference":float(fd),"local_dot":float(g@gc),"loss_before":loss(1.),
    "loss_after_cap_step":loss(1.-.1*(gc@p))
},allow_nan=False,sort_keys=True))

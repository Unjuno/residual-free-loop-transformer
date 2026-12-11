"""Two-layer scalar counterexample and full-rate-gradient remedy."""
import math, json
x=.35
w1,w2=5.,2.
r0=.5
T=1.82
z=math.tanh(w1*x)
a=w1*(1-z*z)
def factors(r):
    t=math.tanh(w2*(x+r*z))
    b=w2*(1-t*t)
    return t,b
def transfer(r):
    _,b=factors(r)
    return (1+r*a)*(1+b)
def exact_grad(r):
    t,b=factors(r)
    dp=a*(1+b)-(1+r*a)*2*w2*z*t*b
    return 2*(transfer(r)-T)*dp
_,b0=factors(r0)
proposal=(T/(1+b0)-1)/a
loss=lambda r:(transfer(r)-T)**2
pred=((1+proposal*a)*(1+b0)-T)**2
h=1e-6
fd=(loss(r0+h)-loss(r0-h))/(2*h)
assert 0<proposal<1 and pred<loss(r0)<loss(proposal)
assert abs(exact_grad(r0)-fd)<1e-8
assert all(loss(r0+(proposal-r0)*2.**-j)>loss(r0) for j in range(9))
assert loss(r0-.25*exact_grad(r0))<loss(r0)
print(json.dumps({"baseline_r":r0,"candidate_r":proposal,"target":T,"baseline_actual_loss":loss(r0),"candidate_predicted_loss":pred,"candidate_actual_loss":loss(proposal),"actual_rate_loss_gradient":exact_grad(r0),"rate_gradient_finite_difference":fd,"loss_after_actual_gradient_step":loss(r0-.25*exact_grad(r0))},sort_keys=True))

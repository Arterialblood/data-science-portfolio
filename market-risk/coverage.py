"""Exception diagnostics. All p-values are asymptotic, particularly fragile at 99%."""
from math import log, erfc, sqrt
from equity import load, rolling
import sys
import numpy as np


def likelihood(x, p=None):
    if not len(x):
        return 0.
    if p is None:
        p = x.mean()
    k = x.sum()
    return (k*log(p) if k else 0)+((len(x)-k)*log(1-p) if len(x)>k else 0)


def diagnostics(hits, alpha):
    a,b = hits[:-1],hits[1:]
    lr = 2*(likelihood(hits)-likelihood(hits,alpha))
    ind = 2*(likelihood(b[a])+likelihood(b[~a])-likelihood(b))
    return [erfc(sqrt(max(0,x)/2)) for x in (lr,ind)]


if __name__=='__main__':
    _,r = load(sys.argv[1])
    loss = -r.mean(axis=1)*1e6
    rng = np.random.default_rng(42)
    # Multivariate Gaussian simulation as a numerical check on normal VaR
    draws = []
    for i in range(250,len(r)):
        w = r[i-250:i]
        samples = rng.multivariate_normal(w.mean(0),np.cov(w.T),size=20000)
        draws.append(-samples.mean(axis=1)*1e6)
    for level in (.95,.99):
        hist,normal = rolling(loss,level).transpose(1,0,2)
        mc = np.quantile(draws,level,axis=1)
        print(level,'MC vs analytic mean absolute VaR gap',round(abs(mc-normal[:,0]).mean()))
        for name,q in [('Historical',hist[:,0]),('Gaussian',normal[:,0]),('MC',mc)]:
            hit = loss[250:]>q
            print(name,hit.sum(),'Kupiec and independence p-values',np.round(diagnostics(hit,1-level),4))

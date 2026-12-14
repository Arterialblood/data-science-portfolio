"""Zero rates and dividends, T=3 months. Terminal or continuous monitoring."""
from math import log, sqrt
from statistics import NormalDist
import numpy as np

K, H, T = 100., 120., .25
N = NormalDist().cdf


def terminal(s, v):
    a = v * sqrt(T)
    x, y = log(s/K)/a + a/2, log(s/H)/a + a/2
    return s*(N(x)-N(y)) - K*(N(x-a)-N(y-a))


def continuous(s, v):
    # Reflection of the drifted log price at the upper boundary
    return 0. if s >= H else terminal(s, v) - s/H*terminal(H*H/s, v)


def bridge(s, v, n=250000):
    if s >= H:
        return 0., 0.
    z = np.random.default_rng(42).standard_normal(n)
    end = s*np.exp(-v*v*T/2 + v*sqrt(T)*z)
    survival = -np.expm1(-2*log(H/s)*np.maximum(np.log(H/end), 0)/(v*v*T))
    values = np.maximum(end-K, 0)*survival
    return values.mean(), values.std(ddof=1)/sqrt(n)


def greeks(price, s, v=.2, h=.05, b=.0001):
    p = price(s, v)
    up, down = price(s+h, v), price(s-h, v)
    return (p, (up-down)/(2*h), (up+down-2*p)/h**2,
            .01*(price(s, v+b)-price(s, v-b))/(2*b))


if __name__ == '__main__':
    print('spot monitoring price delta gamma vega_per_point')
    for s in (85, 90, 100, 105, 110, 115, 119):
        for f in (terminal, continuous):
            print(s, f.__name__, *np.round(greeks(f, s), 5))
        mc, se = bridge(s, .2)
        print('bridge price, standard error', round(mc, 5), round(se, 5))
    print('Joint shocks from 105 / 20%, continuous P&L per option')
    for s in (95, 105, 115):
        print(s, [round(continuous(s, v)-continuous(105, .2), 4) for v in (.15,.2,.25)])

"""Annual par bonds, full coupon periods, separate yield shocks in bp."""
def value(n, bp):
    return sum(30000/(1.03+bp/10000)**t for t in range(1,n+1)) + 1e6/(1.03+bp/10000)**n


def sensitivities(n):
    up, base, down = [value(n, b) for b in (1,0,-1)]
    dv01 = (down-up)/2
    return dv01, dv01*10000/base, (up+down-2*base)*1e8/base


ratio = sensitivities(10)[0]/sensitivities(2)[0]
scenarios = {'Parallel up':(50,50), 'Parallel down':(-50,-50),
             'Bear steepener':(20,80), 'Bear flattener':(80,20),
             'Bull steepener':(-80,-20), 'Bull flattener':(-20,-80)}


def pnl(short_bp, long_bp):
    long = value(10,long_bp)-value(10,0)
    return long, long-ratio*(value(2,short_bp)-value(2,0))


if __name__ == '__main__':
    for n in (2,10):
        print(n, 'DV01, modified duration, convexity', sensitivities(n))
    print('Short 2Y per unit long 10Y', ratio)
    for name, shocks in scenarios.items():
        print(name, 'unhedged / hedged EUR', *map(round,pnl(*shocks)))

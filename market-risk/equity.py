"""Daily rebalanced equal-weight portfolio. Pass a directory of five price CSVs."""
import csv
from datetime import datetime
from pathlib import Path
from statistics import NormalDist
import sys
import numpy as np


def load(folder):
    prices = {}
    for path in sorted(Path(folder).glob('*.csv')):
        with path.open(encoding='utf-8-sig') as file:
            rows = csv.DictReader(file)
            if not {'Date','Dernier'} <= set(rows.fieldnames or []):
                continue
            data = {}
            for row in rows:
                date = datetime.strptime(row['Date'], '%d/%m/%Y')
                if date in data:
                    raise ValueError('duplicate date')
                data[date] = float(row['Dernier'])
            prices[path.stem.split(' - ')[0]] = data
    if len(prices)!=5 or 'CAC 40' not in prices:
        raise ValueError('Expected CAC 40 and four other index files')
    dates = sorted(set.intersection(*(set(d) for d in prices.values())))
    p = np.array([[d[t] for d in prices.values()] for t in dates])
    if not np.all(np.isfinite(p) & (p>0)) or len(p)<252:
        raise ValueError('Check prices and common history')
    return list(prices), p[1:]/p[:-1]-1


def forecast(loss, level):
    z = NormalDist().inv_cdf(level)
    mu, sd = loss.mean(), loss.std(ddof=1)
    q = np.quantile(loss,level,method='inverted_cdf')
    # Fractional weight at quantile for exact empirical tail mass
    return np.array([[q, q+np.maximum(loss-q,0).mean()/(1-level)],
                     [mu+sd*z, mu+sd*NormalDist().pdf(z)/(1-level)]])


def rolling(loss, level=.95, window=250):
    return np.array([forecast(loss[i-window:i],level)
                     for i in range(window,len(loss))])


def summary(names, r):
    k = int(np.ceil(.05*len(r)))
    worst = [set(col.argsort()[:k]) for col in r.T]
    ref = names.index('CAC 40')
    print(len(r), 'returns. Worst', k, 'days: overlap, correlation')
    for j,name in enumerate(names):
        print(name,len(worst[j]&worst[ref]),round(np.corrcoef(r.T)[ref,j],4))
    loss = -r.mean(axis=1)*1e6
    for level in (.95,.99):
        for name, values in zip(('Historical','Gaussian'),rolling(loss,level).transpose(1,0,2)):
            hits = loss[250:]>values[:,0]
            print(level,name,'exceptions',hits.sum(),'/',len(hits),
                  'mean VaR, ES (EUR)',values.mean(axis=0).round(2))


if __name__=='__main__':
    summary(*load(sys.argv[1]))

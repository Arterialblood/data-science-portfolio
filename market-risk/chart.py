"""Generate a compact SVG from model outputs and local closing prices."""
import sys
from html import escape
from barrier import continuous,terminal,greeks
from rates import scenarios,pnl
from equity import load
from pathlib import Path

svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="780" viewBox="0 0 900 780">',
       '<rect width="900" height="780" fill="#f7fafb"/>']
blue, red, ink = '#007973','#bf492a','#102943'


def label(x,y,t,size=16,c=ink):
    svg.append(f'<text x="{x}" y="{y}" font-family="Arial,sans-serif" font-size="{size}" fill="{c}">{escape(str(t))}</text>')


def bar(x,y,w,c):
    svg.append(f'<rect x="{min(x,x+w)}" y="{y}" width="{abs(w)}" height="12" fill="{c}"/>')


label(35,36,'01    Vega per volatility point  /  three-month up-and-out call',22)
label(90,64,'Maturity only',16,blue)
label(275,64,'Continuous',16,red)
for v in (.1,0,-.1,-.2,-.3):
    y = 113-320*v
    label(35,y+5,v,14)
    bar(90,y,680,'#dfe8ec')
for f,c in [(terminal,blue),(continuous,red)]:
    points = ' '.join(f'{90+20*(s-85)},{113-320*greeks(f,s)[3]:.2f}' for s in range(85,120))
    svg.append(f'<polyline points="{points}" fill="none" stroke="{c}" stroke-width="3"/>')
for s in (85,90,95,100,105,110,115,119):
    label(82+20*(s-85),250,s,14)
label(805,250,'Spot')
label(35,298,'02    Hedged bond P&L  /  EUR, full repricing',22)
for i,(name,shocks) in enumerate(scenarios.items()):
    y = 333+i*30
    p = pnl(*shocks)[1]
    label(35,y,f'{name}  ({shocks[0]:+}/{shocks[1]:+} bp)')
    bar(530,y-12,p/240,blue if p>0 else red)
    label(775,y,f'{p:+,.0f}')
label(35,540,'03    Overlap with the worst CAC 40 days',21)
label(35,570,'Overlap of bottom 26 daily returns in each index with the CAC 40 bottom 26, 2022–23',15)
names,r = load(sys.argv[1])
tails = [set(x.argsort()[:26]) for x in r.T]
for i,(name,t) in enumerate(zip(names,tails)):
    n = len(t & tails[names.index('CAC 40')])
    y = 608+i*33
    label(35,y,name)
    bar(230,y-12,20*n,blue)
    label(775,y,f'{n}/26')
Path('risk.svg').write_text('\n'.join(svg+['</svg>']))

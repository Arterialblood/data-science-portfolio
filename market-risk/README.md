# Market risk | Three small pricing and backtesting studies

How can a call lose value as volatility rises? What is left after matching DV01? Can another index cushion a bad equity day?

![Vega by monitoring rule, full revaluation of a bond hedge and worst-day overlap](risk.svg)

## 1 · Barrier monitoring can change the sign of Vega

[Pricing and Greeks](barrier.py) · Consider a three-month call struck at 100 with an upper knock-out at 120, no rebate, zero rates and dividends, and constant 20% volatility. For maturity-only monitoring the payoff is S − 100 if 100 < S < 120, zero otherwise. For continuous monitoring the contract must also survive the path.

At spot 100, Vega per percentage point is **+0.0354 at maturity-only monitoring and −0.0527 under continuous monitoring**. The second contract can knock out even when it finishes below 120. At spot 115 both Vegas are negative. Sign and magnitude depend on inputs.

The terminal formula integrates the lognormal payoff. For continuous monitoring, subtract the reflected image term. Independently sample 250,000 terminal prices, weighting payoffs by conditional Brownian-bridge survival. At spot 105, the bridge estimate is 3.6583 (SE 0.0079) against 3.6638 analytically. Central differences on analytical prices avoid Monte Carlo noise. The script also reports nine joint shocks from spot 105 and volatility 20%. No smile, jumps or discrete trading costs.

## 2 · Matching DV01 leaves curve risk

[Bond scenarios](rates.py) · Long EUR 1m face of a 10Y annual 3% par bond and short EUR 4.458m of a 2Y equivalent. Divide the 10Y DV01 (853.02 EUR/bp) by the 2Y DV01 (191.35 EUR/bp) to set the short. Reprice every cash flow at the shocked annual yield.

| 2Y / 10Y shift (bp) | Long only, EUR | Hedged, EUR |
|---|---:|---:|
| +50 / +50 | −41,583 | +761 |
| −50 / −50 | +43,760 | +798 |
| +20 / +80 | −65,538 | −48,527 |
| +80 / +20 | −16,888 | +50,571 |
| −80 / −20 | +17,236 | −51,805 |
| −20 / −80 | +71,114 | +54,005 |

Convexity leaves a small residual after parallel shocks. If the short end rallies more, buying back the short can dominate the gain on the long bond. Instantaneous yield scenarios exclude carry, repo and funding.

## 3 · Joint downside and one-day loss forecasts

[Returns and ES](equity.py) · [Coverage tests](coverage.py) · This extends a group Vine Copula coursework example with a separate returns-based analysis. Source: five Investing.com index closing-price series from the coursework, 3 Jan 2022 through 29 Dec 2023. Align by date before computing simple returns. Among 511 returns, the worst 26 CAC 40 days overlap with 25 for SBF 120, 23 for Euronext 100, 18 for CAC Mid & Small and 16 for Next 150. These are sample counts, not asymptotic tail dependence coefficients.

For a daily rebalanced EUR 1m equal-weight portfolio, estimate losses using the previous 250 returns only. Count strict breaches over 261 forecast days. Mean ES is the forecast tail loss, not the realised average of breaches.

| Method | Level | Mean VaR / ES, EUR | Breaches | Kupiec p | Independence p |
|---|---:|---:|---:|---:|---:|
| Historical | 95% | 16,658 / 23,825 | 9 | .224 | .422 |
| Gaussian | 95% | 16,993 / 21,382 | 8 | .124 | .476 |
| Historical | 99% | 28,567 / 33,583 | 2 | .692 | .860 |
| Gaussian | 99% | 24,152 / 27,711 | 3 | .813 | .791 |

A 20,000-draw multivariate normal simulation per day checks the analytical Gaussian VaR (mean absolute gaps EUR 132 and 220 at 95% and 99%). Both share the same distributional assumption. The Christoffersen independence and Kupiec coverage tests have limited power here, especially with just two or three breaches. The sample cannot establish model superiority.

## Run locally

Python 3.12 and NumPy 2.3.5 were used. From this folder:

```sh
python -m pip install numpy==2.3.5
python -m unittest -v
python barrier.py
python rates.py
python equity.py ./prices
python coverage.py ./prices
python chart.py ./prices
```

Only the last three commands need local data. Historical data are excluded. Supply five UTF-8 comma-separated CSVs named CAC 40.csv, CAC Mid & Small.csv, Euronext 100.csv, Next 150 Index.csv and SBF 120.csv. Each needs Date (DD/MM/YYYY) and Dernier (decimal point close). A suffix beginning with " - " before the extension is accepted. The chart captions assume the original window and five series. Simulation outputs may vary slightly by numerical library.

# WIDETREND1: follow trends, up and down, across many markets (idea 234 / 249 with phase 1)

Registered 2026-12-24, before any number was computed. Track: main. A historical screen: it can only reject. Source: a video Amit sent on
2026-12-24, whose author tests 12-month trend following on 41 futures, and Claude's answer that day, which promised this test.

**Question.** Does trend following spread over many markets earn more than its costs, and does it help someone who mostly holds US stocks?

**Seen before.** SLOWMIX1: its long-only trend half on three markets had alpha t 1.66, and about zero on real funds since 2017. The published studies below,
which cover most of these years. How markets broadly went. Nobody here has computed a long-short trend book or one with currencies.

**Mechanism (rule 10).** Other side: hedgers, central banks and investors who change positions slowly, or sell winners early. Moskowitz, Ooi and Pedersen (2012).
Large funds do trade it; it persists, if it does, because it has long flat stretches. Expected decay: weak since about 2010. A $5,000 account can't short or trade
13 futures, so it would hold this through a listed trend fund. The fee of one (0.85% a year) is therefore charged.

## Data

- Stocks: Ken French daily returns for the US, Europe, Japan and Asia Pacific without Japan, in dollars. Bonds: par Treasuries of 5, 10 and 20 years revalued daily from FRED.
  Currencies: euro (from 1999), yen, pound, Canadian and Australian dollar, Swiss franc from FRED's noon rates, each earning its own short rate
  (OECD overnight rate, else the 3-month one, from the month before). Everything is measured over T-bills. No source is new to the project.
- **No commodities:** the project has no free long history of commodity futures. The published version has 24 of them, so this is a narrower test.
- Check before any strategy return; the job stops if a market fails: 5-day returns against its real fund since 2016 correlate >= 0.85, it starts by January 2003, runs to the end of September
  2025 without holes, and its short rate runs to at least June 2025. Nothing from 2025-10-01 on is used.

## Rule (fixed now, nothing tuned)

- At each month's last close: long a market whose last 12 months beat T-bills, else short it. Size = 10% / its own yearly swing (exponentially weighted, 60-day centre).
- Stocks, bonds and currencies each get a third of the risk, split evenly inside; the whole is doubled to give a swing near 9% a year, a guess written now. A market joins after 12 whole months.
- Traded at the first close after the signal. 0.02% of every dollar traded, 0.85% a year in fees. The small daily drift inside a month is ignored.

## Primary test (one run). Pass = all of:

1. mean monthly return over T-bills > 0, Newey-West t >= 3 (6 lags), month-bootstrap 95% interval above 0;
2. alpha on the Fama-French five factors plus momentum > 0, t >= 2;
3. since 2010: mean > 0, t >= 1;
4. beats 1,000 books of the same sizes with coin-flip directions, p < 0.01 (rule 5's control);
5. 70% US stocks and 30% of this book: a higher Sharpe and a smaller largest fall than US stocks alone, over all years and since 2010.

**Near miss:** t >= 1.5 in 1, mean > 0 in 3, and 5.

**Reported, decides nothing.** Growth after 25% tax of the 70/30 mix (taxed yearly, which overstates it) against holding stocks (taxed at the end); by year; each class alone; no fee; costs times five;
a version anyone can do with ordinary funds (same markets, long or cash, no sizing); and four real trend funds (DBMF, KMLM, CTA, WTMF) to September 2025 beside US stocks. Those four are survivors,
so they look better than the group did.

**Prediction (written first).** t between 1.5 and 3 over all years, most of it before 2010. P(pass) 0.10, P(near miss) 0.45. After tax the mix grows more slowly than stocks alone, with a smaller fall.

**If it passes or nearly passes:** a card for Amit on adding a trend fund to the slow portfolio, on paper. **If it fails:** closed, with a diagnosis.

## Bug fix after the first run (2026-12-24, run 51592298166)

The first run's 20-year bond was wrong before October 1993. FRED has no 20-year yield from 1987 to September 1993, and the code filled the gap with the last one. A yield that
never moves looks almost riskless, so the book bet on it with a huge size: +217% in 1993. The check for holes came after the filling, so it saw none.
Fixed: a series starts after its last gap of more than 15 days, so the 20-year bond joins in late 1994. The rule, the costs and the pass conditions don't change.
The first run said FAILED: t 2.47 over all years (inflated by the bug), t 0.18 since 2010 (not touched by it), and conditions 1, 3 and 5 missed.

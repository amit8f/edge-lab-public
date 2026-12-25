# STACK1: stay in the S&P 500 and run the month-end trade on top (main track)

Registered 2026-12-25, before any STACK1 number was computed. Source: the 2026-12-24 research search Amit asked for. His bar for any book is "beat holding the S&P 500
after 25% Israeli tax", and SLOWMIX1 missed it because it was often out of stocks. Count 239 -> 240 (255 with phase 1).

**Seen before.** REBAL1's result on these same months (+0.63% a trade). So the only new question is whether that edge survives being packaged this way. A pass is a better
package, never new proof of the edge, and only the paper record can confirm it (rule 23).

## Mechanism (PROTOCOL rule 10)

SSO moves twice the S&P 500 each day, so half the money in SSO gives about full stock exposure and the other half is free for REBAL1's pick. **Counterparty:** REBAL1's, the
balanced funds that must rebalance near month end. **Cost:** SSO's 0.89% fee and the borrowing inside the fund. **Decay:** as REBAL1.

## Data

REBAL1's: Ken French's US market and T-bills, the 20-year bond from FRED's DGS20, November 1993 to September 2025. The 2x fund before SSO is
2 x the stock return minus T-bills, minus 1.19% a year (0.89% fee and 0.30% borrowing margin). Real funds SPY, SSO and TLT from Alpaca, 2016 on.
Data check, the run stops if it fails: REBAL1's checks, and the made-up 2x of SPY against SSO, daily correlation >= 0.99 and yearly growth within 0.75 points.

## Rule

- Base: 50% 2x fund, 50% T-bills. At the close of day N - 5: 50% 2x fund, 50% REBAL1's pick (US stocks or the bond). At the close of day N: back to base. Both times the 2x
  fund is reset to 50%. Cost 0.02% of every dollar traded. So for five sessions a month the book can hold 150% stocks.

## Primary test (one run). All must hold:

1. monthly book return minus holding US stocks: mean > 0, Newey-West t >= 3.0 (6 lags);
2. growth after 25% tax above holding's (book taxed on every year's gain, holding taxed once at the end);
3. largest fall at most 5 points deeper than holding's;
4. on the real funds, 2016-02 to 2025-09, growth after costs above SPY's.

t from 1.5 to 3 with 2, 3 and 4 is a rule 19 near miss. A pass or near miss goes to Amit as a proposal. He also has to say whether a fund that borrows inside itself fits
"no margin". Prediction: 25%.

## Reported alongside (decides nothing)

The base without the month-end trade (what the 2x fund itself costs); 1993-2009, 2010 on; by year; if REBAL1's edge were half as big; dollars a year on $5,000.

## Result (2026-12-25, run 51698599571, registered in commit a3cb8bf82 before the run): PASS

| | growth a year | after 25% tax | largest fall |
|---|---|---|---|
| Book, 1993-11 to 2025-09 | 13.7% | 10.4% | 49% |
| Holding US stocks | 10.8% | 9.8% | 55% |
| Book on SSO / SPY / TLT, 2016-02 to 2025-09 | 18.0% | 13.6% | 31% |
| Holding SPY | 14.9% | 12.5% | 34% |

Monthly difference +0.22%, t 4.13 (383 months). All four conditions hold. Deflated Sharpe of the difference with 255 trials: 0.89.
The 2x fund costs about 0.7 points a year by itself (base without the trade 10.1% against 10.8%).

**What it means.** As registered, this is no new evidence: the whole gain is REBAL1's, on REBAL1's months. It says the packaging works if the edge is real. If REBAL1's edge were half as
big, the book would earn 8.8% after tax against 9.8% for holding, so it needs most of the edge to survive.

**Correction (2026-12-25, from the blind rebuild V8):** the real-fund lines above start in January 2016, not February as registered. From February: book 18.7% a year (14.1% after tax), SPY 15.4%
(13.0% after tax), monthly difference t 3.70. The condition holds either way.

**After tax on gains actually taken (POST-HOC, run 51699474543, `STACK1_tax_posthoc.json`).** The registered test taxes the book on all of each year's gain, which is too harsh, because half of it sits in a fund that
is mostly just held. Taxing only realised gains, dividends and interest, 1993-2025: book 10.8% a year, holding 9.5%. If REBAL1 keeps 80% of its edge, 10.2%; 66%, 9.7%; 50%, 9.2%; none, 7.5%.
So the book needs about 60% of REBAL1's historical edge to beat holding, and our own rough shrinkage says to expect 39% to 66%. That is close to a coin toss, with a somewhat smaller largest fall.

## Amendment 1 (2026-12-25, before any forward number): the paper book

Amit approved it on 2026-12-25 (card "Start two new paper books in January?", "Both"). Ledger only: no orders. `tracks/main/stack1_live.py`, run after each close by `rebal1-live.yml`, state in
`stack1/` on `state-rebal1`.

- The rule above, unchanged, on SSO, SPY and TLT (Alpaca SIP, adjustment=all), idle money in BIL's total return, 0.02% of every dollar traded, valued with the history study's own code. $5,000
  start, compounded.
- It starts at the close of January 4 2027, the year's first session: half SSO, half T-bills. The start day (`stack_start`) is logged before that close; if the first run comes later, the
  book starts at the next close still ahead. Compared with $5,000 held in SPY from the same close.
- The month's pick (`stack_pick`) is REBAL1's rule on SPY and TLT, logged after its signal day. If it's logged after 4pm ET on the buy day, or a close is missing, that month is marked missed
  and the half stays in T-bills. A month whose buy day isn't after the start is skipped the same way.
- **Verdict, read once after 48 month ends (the end of 2030), like REBAL1's:** passes if the mean of the book's monthly return minus SPY's has a Newey-West t >= 2.0 (3 lags), growth after 25%
  tax is above SPY's by the study's own `after_tax`, and the largest fall is at most 5 points deeper than SPY's. The same after-tax comparison on gains actually taken is reported next to
  it. History's rates give an expected t of about 1.5 to 2.4. Each December the running numbers are reported and decide nothing.
- Stops early if a month ends with the book worth less than 85% of the SPY holding. In the history's yearly numbers it was never more than 8% behind its best lead.
- It trades the same month-end pick as REBAL1 and SLOWMIX1. The three count as one bet.
- Rule 9 is unchanged. Before any real money Amit also has to say whether a fund that borrows inside itself fits "no margin".

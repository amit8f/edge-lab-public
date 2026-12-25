# IBS1: buy an index fund that closes near its low of the day, sell at the next close (main track)

Registered 2026-12-25, before any IBS1 return or spread was computed. Source: the "internal bar strength" rule, best known from trading books and tested by Pagonidis (2013) and
Quantpedia (2026) on these 15 funds; found in the 2026-12-24 research search Amit asked for. Count 240 -> 241 (256 with phase 1).

**Seen before (disclosed).** Quantpedia's published result: Sharpe 2.24 before June 2013 and 1.11 after, to October 2026, before costs. So the years here are
already known to be good before costs. The new questions are whether real costs and a signal taken before the close leave anything. History can only reject.

## Mechanism (PROTOCOL rule 10)

Sellers who must get out before the close push a fund too low, and it recovers the next day. **Counterparty:** them, and market makers paid for taking the other side. **Why it
isn't gone:** the gain per trade is about the size of the cost. **Decay:** the Sharpe halved after it was published. Prediction written now: 10% that it passes.

## Data

- QQQ, IWM, EWJ, EWH, FXI, EWU, EWG, EWQ, EWP, EWA, EPI, EWD, EWS, EWI, EWY from Alpaca (SIP), 2016-01 to 2025-09. 15-minute bars, adjustment=raw, for the signal; daily bars,
  adjustment=all, for returns. Days that close early are left out of the signal.
- Costs are measured first: the quoted spread at 15:59 on 60 random days (seed 20261228). Each fund pays its own median full spread per round trip plus 0.01%. **If the average over the 15
  funds is above 0.05%, the run stops there and no return is computed.**
- Data check: at least 95% of full trading days with a signal for every fund.

## Trade

At 15:45 New York time, IBS = (price - low of the day) / (high - low), all from bars up to 15:45. Below 0.10: buy with 1/15 of the book at that day's close, sell at the next
close. A fund that signals again is simply kept. Idle money earns T-bills. Buys only.

## Primary test (one run). All must hold:

1. daily value added = sum over funds of (weight minus its average weight) x return, minus costs: mean > 0, Newey-West t >= 3.0 (5 lags);
2. p < 0.01 against 5,000 circular shifts of the whole signal pattern;
3. mean return per held fund-day after costs, over T-bills, > 0;
4. five-factor plus momentum alpha of the monthly return over T-bills > 0 with t >= 2 (rule 11).

t from 1.5 to 3 with 3 holding is a rule 19 near miss. A pass or near miss goes to Amit as a proposal; nothing trades without his yes.

## Reported alongside (decides nothing)

The same before costs; with the final close in the signal instead of 15:45 (what the books test); bought at the next open; QQQ and IWM against the 13 country funds; each fund;
2020 on; trades a year; dollars a year on $5,000; the deflated Sharpe, 256 trials.

## Result (2026-12-25, run 51699888660, registered in commit a3cb8bf82): FAILED

(The first run, 51698614691, passed the cost check and then crashed in a reporting line before showing any return. Only that line was fixed.)

Costs passed: 0.039% a round trip on average (QQQ 0.015%, Hong Kong 0.056%). Value added +1.5% a year over holding the same average weights, t 1.07 (3 needed); shift p 0.023; factor alpha t 0.46.
After costs the book earned 2.4% a year over T-bills, $118 on $5,000, with money at work 9% of the time.

Reported alongside: before costs t 1.67; with the final close in the signal, as the books test it, t 2.19; since 2020 t 1.27; QQQ and IWM t 1.49, the 13 country funds t 0.92. Costs are included except in the first.

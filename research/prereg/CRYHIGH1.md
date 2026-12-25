# CRYHIGH1: hold large coins that just made a 20-day high (crypto, outside the three tracks)

Registered 2026-12-25, before any CRYHIGH1 number was computed. Source: a crypto fund manager's interview (Scott Phillips: large coins near their 20-day high, Sharpe about
1.3, no years or costs given), found in the 2026-12-24 research search; Amit asked for crypto too. Count 241 -> 242 (257 with phase 1).

**Seen before (disclosed).** CRY-WIDE (28-day trend on 30 coins) and CRY-MOM ran on the same coins and years, and both beat holding them. This is a close cousin, so
the test asks for more than beating a falling market.

## Mechanism (PROTOCOL rule 10)

New money reaches crypto slowly, and people sell too early into strength. **Counterparty:** early sellers and late buyers. **Why it isn't gone:** it may be; funds trade
it. **Decay:** public for years. Prediction written now: 10% that it passes.

## Data

Daily candles of every USDT perpetual in Binance's public archive (delisted coins included), 2020-01 to 2025-09, through `tracks/crypto/cdata.py`. Universe: each month, the
20 coins with the most trading in the month before, listed at least 60 days. Prices only: the book buys coins, so there is no funding and no borrowing.
Data check: 20 coins on at least 95% of days; Bitcoin's yearly returns 2021 to 2024 within 2 points of +60%, -64%, +156%, +121%.

## Rule

At each day's close (00:00 UTC) a coin has a new high if that close is the highest of the last 20. Hold it from the next open while its last new high is at most 5 days old and
it is in the universe. Each held coin gets 1/20 of the book; the rest is cash at zero interest. Cost 0.25% of every dollar bought or sold (Alpaca's spot fee). The daily drift back
to 1/20 isn't charged, for this book or for the hold it's compared with. A coin that stops trading is sold at its last open.

## Primary test (one run), July 2020 to September 2025. All must hold:

1. daily net return on the 20-coin average's and Bitcoin's daily returns: alpha > 0, Newey-West t >= 3.0 (5 lags). This stands in for rule 11, as in CRY-DAY;
2. p < 0.01 against 5,000 circular shifts of the whole holding pattern in time;
3. net Sharpe above holding all 20 coins and a smaller largest fall, over the whole period and from 2022 on;
4. net mean > 0 from 2022 on.

Alpha t from 1.5 to 3 with 3 and 4 is a rule 19 near miss. A pass or near miss goes to Amit as a proposal. Nothing trades without his yes.

## Reported alongside (decides nothing)

CRY-WIDE's 28-day rule on the same 20 coins and costs, and the correlation between the two; cost 0.10% and 0.80% a side (a cheap exchange, and Kraken's lowest tier); by year;
round trips a year; the deflated Sharpe, 257 trials.

## Result (2026-12-25, run 51699332767, registered in commit a3cb8bf82): NEAR-MISS (rule 19)

(The first run, 51698629752, stopped on a dropped download before any number. Only a retry was added.)

| July 2020 to September 2025, after 0.25% a side | growth a year | Sharpe | largest fall | since 2022, growth a year |
|---|---|---|---|---|
| This rule | 42% | 1.16 | 52% | 4% |
| Holding the 20 coins | 15% | 0.61 | 92% | -28% |
| CRY-WIDE's 28-day trend on the same coins | 27% | 0.73 | 70% | -10% |
| Bitcoin | 62% | 1.11 | 77% | 27% |

Alpha +0.07% a day, t 2.31 (3 needed); shift p 0.016 (0.01 needed). It beats holding the 20 coins on Sharpe and largest fall over both periods, and its mean is above zero since 2022. Alpha since 2022: t 0.74.
At Kraken's lowest tier (0.80% a side) alpha t is 1.32. On average 30% of the money was invested. 160 coins were in the universe at some point; 97% of days had all 20.

**What it means.** Most of the profit is 2020 and 2021. Since 2022 it earned about what T-bills paid, with a 50% fall on the way, while Bitcoin made 27% a year. It moves with CRY-WIDE (0.82), which already has a
paper book, so a second book would be the same bet. No book recommended.

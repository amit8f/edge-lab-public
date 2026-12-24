# SLOWMIX1: one slow book that follows trends and trades the month end (main track)

Registered 2026-12-24, before any SLOWMIX1 number was computed. Source: Amit, 2026-12-24 ("it dosent have to revolve
around news I want to have the best chances to succeedd and make money"), and Claude's answer that day, which promised this
test and said the book "has to beat simply holding the S&P 500". Count 229 -> 230 (245 with phase 1).

**Seen before.** REBAL1's result on these same months (+0.63% a trade, 1993-2025); the published
trend studies below; how markets broadly went. Nobody here has computed a trend rule on these funds or this combination. So the
month-end half is a repeat look, and the new claims are the trend half and that the whole beats holding stocks.

## Mechanism (PROTOCOL rule 10)

1. **Trend.** Investors react slowly and institutions change weights slowly, so a market that rose over the past year tends to keep
   its direction for some months. Counterparty: people who sell winners early and hold losers. Moskowitz, Ooi and Pedersen
   (2012); Faber (2007). Its main known benefit is smaller crashes. Results after about 2010 are weaker.
2. **Month end.** REBAL1's mechanism, unchanged.
3. Why it suits $5,000: a few orders a month in the most liquid funds there are. Large funds can trade it too, so there is no
   hidden edge to expect, only a cheap one.

## Data

- US stocks: Ken French daily market return. Other developed markets: his daily "Developed ex US" market return, in dollars.
  T-bills: his daily risk-free rate. Long Treasuries: REBAL1's 20-year bond from FRED's DGS20.
- Test months: November 1994 (12 months after the bond series starts) to September 2025, 371 months.
- Real funds: SPY, EFA, TLT and GLD from Alpaca (SIP, adjustment=all), 2016 on, so months from February 2017. Gold is only in
  this version, because the project has no long gold series. Gold's rise since 2024 is known, so this version can only support.
- Check before any strategy return is printed, on daily returns against the funds; the run stops if it fails: US >= 0.98, bond >= 0.90,
  Developed ex US against EFA >= 0.60 on daily and >= 0.90 on 5-day returns (the two close at different hours).
- Nothing dated 2025-10-01 or later is used.

## The rule (fixed now, nothing tuned)

- **Trend part.** At each month's last close, an asset is "on" if its total return over the last 12 calendar months is above
  T-bills' over the same months. Each asset has an equal share (a third; a quarter with gold). Off assets' shares sit in T-bills.
- **Month-end part.** From the close of day N - 5 to the close of day N, the whole book holds REBAL1's pick (US stocks or the
  long bond, whichever lagged).
- The trend position is bought at the first close after the signal, so the first session of each month earns T-bills. No
  borrowing, no shorts, whole book always in the above or T-bills.
- **Costs:** 0.02% of every dollar bought or sold, REBAL1's rate, charged on the change in weights. Also reported at 0.05% and
  0.10%.

## Compared with

- **HOLD:** US stocks, always.
- **BASKET:** the three assets in equal parts, rebalanced monthly, same costs.
- **NOTREND:** the same book with every asset always on, plus the month-end part. It shows what trend adds.

## Primary test (all must hold; one run)

1. Yearly growth after costs above HOLD's, and largest fall (daily) smaller than HOLD's.
2. Monthly return over T-bills, regressed on the three assets' returns over T-bills: alpha > 0 with Newey-West t >= 3 (6 lags).
   This asks whether holding fixed amounts of the same assets would have done as well.
3. Trend earns its place: Sharpe above NOTREND's.
4. Real funds, 2017-02 to 2025-09: yearly growth above T-bills' and alpha > 0 on its four funds.

Alpha t between 1.5 and 3 with 1, 3 and 4 holding is a rule 19 near-miss. A pass or near-miss goes to Amit as a proposal for a $5,000
paper book. Nothing trades without his yes.

## Reported alongside (exploratory, decides nothing)

Growth, swing, Sharpe and largest fall for the book, each part alone, HOLD, BASKET and NOTREND; 1994-2009, 2010-2025 and 2017 on;
by year; orders a year; dollars a year on $5,000. **After Israeli tax:** 25% of each year's net gain with losses carried forward,
against HOLD taxed once at the end (T-bill interest taxed the same way, a simplification). From 2018: the fund version
with 10% moved to CRY-TREND's book (its stored history result, not recomputed) is left for the paper book's registration.

## Prediction (written first)

Passes all four: 0.25. Alpha t between 2 and 4, nearly all of it from the month-end part. Growth near HOLD's with about half the
largest fall. Trend's share is most likely to fail condition 3 after 2010.

## Result (2026-12-24, run 51540747730, registered in the commit before the run): NEAR-MISS (rule 19)

Data check passed: US 0.992, bond 0.946, other developed markets 0.802 daily and 0.963 over 5 days. After 0.02% a side:

| 1994-11 to 2025-09, 371 months | growth a year | swing a year | Sharpe | largest fall |
|---|---|---|---|---|
| **Book** | 11.3% | 9.8% | 0.90 | 20.8% |
| US stocks, held | 11.1% | 19.0% | 0.52 | 54.6% |
| Basket, held | 8.1% | 9.8% | 0.61 | 38.2% |
| Same book without the trend rule | 10.1% | 11.5% | 0.69 | 40.9% |
| Trend part alone | 7.1% | 6.9% | 0.69 | 12.3% |
| Month-end part alone (REBAL1) | 9.8% | 7.9% | 0.92 | 15.0% |

1. Beats holding stocks with a smaller fall: yes, by 0.2 points a year. 2. Alpha +0.45% a month, NW t **2.90**: missed the 3
needed. 3. Sharpe above the no-trend book: yes. 4. Real funds, 2017-02 on: 13.4% a year against 2.4% for T-bills, alpha
+0.70%, t 3.58: yes. Three of four with t >= 1.5 is a near-miss.

What counts against it:

- **After Israeli tax, holding stocks earned more:** 10.1% a year against the book's 8.5%, because the book pays 25% every year and
  a holder pays once at the end. On the real funds, 12.5% against 10.1%.
- **Since 2010 holding stocks also won before tax,** 14.2% against 11.4%. The book's lead comes from 2000-02 and 2008.
- Almost all of the alpha is REBAL1's (alone t 4.18). The trend part alone has t 1.66, and on the real funds about zero (t -0.16).
  It mainly cut the largest fall, by half against the no-trend book.
- About 64 orders a year. At 0.05% a side growth drops to 10.2%, at 0.10% to 8.3%. A $0.35 minimum per order would cost about
  $22 a year, 0.45% of $5,000.

**What it means.** Much less risk than holding stocks, for about the same money before tax and less after it. Proposed to Amit as a
paper book under rule 19. The prediction was right about the shape, and right that alpha would land between 2 and 4.

## Amendment 1 (2026-12-24, before any forward number): the paper book

Amit approved it on 2026-12-24 (card "Start a paper book for the slow portfolio in January?", "Start it"). Ledger only: no orders.
`tracks/main/slowmix_live.py`, run after each close by `rebal1-live.yml`, state in `slowmix/` on `state-rebal1`.

- The rule above, unchanged, on the real-funds version (SPY, EFA, TLT, GLD in quarters), 0.02% a side, valued with the history study's own
  code. $5,000 start, compounded. First month January 2027: T-bills over its first session, then the trend funds at that day's close (January 4).
- T-bills are BIL's total return, for the trend comparison and for idle money. The history used Ken French's rate, which is published
  weeks late.
- Each choice is logged before the close it trades at: the trend after the previous month's last close, the month-end pick after its signal
  day. A choice logged after 4pm ET on its buy day is marked missed and that part of the month sits in T-bills.
- Compared with $5,000 held in SPY from the same day.
- **Verdict, read once after 36 months (the end of 2029):** passes if monthly alpha on the four funds, all over T-bills, is > 0 with
  Newey-West t >= 2.0 (3 lags), growth is above T-bills', and the largest fall is smaller than SPY's. History's rates give an expected t
  near 1 (long series) to 2 (funds), so a real effect would fail this more often than not. Each December the running numbers are reported
  and decide nothing.
- Stops early if a month ends with the book having been more than 30% below its peak; the history's worst was 20.8%.
- It overlaps with REBAL1's own book, which trades the same month-end pick. The two count as one bet.
- Rule 9 is unchanged: no real money without Amit's written sign-off in PROTOCOL.md.

# DIL1: don't buy good news from companies that keep selling new shares

Registered 2026-12-23, before any DIL1 number is computed. Source: the 2026-12-22 research review ("dilution veto on
buys"), told to Amit that day as the test after COST-HI; Amit's rule of 2026-12-17 allows history tests without asking.
One idea. Phase-2 count 227 -> 228 (phase 1 + phase 2 = 243).

## Mechanism (rule 10)

1. Other side: the company itself. With a shelf open, a small company that needs cash sells new stock into a jump, so
   the buyer on good news is buying from the issuer. Holders keep buying because the shelf is in a filing, not in the
   headline.
2. Why it stays: these are small stocks. A veto costs a $5,000 account nothing.
3. Published: programme use rises with the quarter's abnormal return (Billett, Floros & Garfinkel, at-the-market
   offerings, 682 programmes 2008-2015); firms short of cash issue equity far more often (Huang & Ritter). No direct
   test of next-day returns was found, so this is a guess about returns.

**What was seen first.** VETO1 (late-filing notices) failed with 54 vetoed buys. NX3-HI's buys are its weak side, in
history and live. The trades and years have been used many times, so this history can only reject.

## Data

EDGAR quarterly form indexes 2016-Q1 to 2025-Q3 (forms and filing dates only). Ticker to company by SEC's insider data
sets as of the trade date (`sec_data.dera_ticker_map`, `map_ciks`), which keeps companies that were later delisted; VETO1's
current-ticker map lost them. Trades: every NX3-ALL-HI buy 2019-01 to 2025-09 (`models5_study` picks), next-close exit, with
COST1's measured half-spreads at entry and exit.

## Rule

A buy on day d is vetoed when, by filing date before d, its company has all of:
- a Form S-3, F-3, S-1 or F-1 (or its /A) filed in the 3 years before d;
- a prospectus 424B3, 424B4 or 424B5 filed in the 365 days before d;
- no S-3ASR or F-3ASR in those 3 years. Those are for large issuers, whose 424Bs are mostly bonds.

Nothing is tuned.

## Primary test (one look, all years)

The funnel is printed first: buys, mapped to a company, vetoed. Under 100 vetoed buys there is no verdict and no return is
computed. Passes only if all hold:
1. Vetoed buys lose on their own: mean net per trade < 0.
2. Vetoed minus kept net per trade < 0 with a day-clustered t <= -3.
3. NX3-HI's three daily long slots with the veto (a vetoed buy frees its slot) minus without it, per day: mean > 0, NW
   (5 lags) t >= 2.

## Reported, no rule

- Does the veto find sellers? Share of vetoed and kept buys whose company files a 424B3/4/5 in the 14 days after d.
- Own net per trade of the long slots with and without the veto (rule 25), per year, median net, best and worst 5%.
- Price: the gap within $5+ and under $5, because diluters are cheap stocks and the veto could be a price rule in disguise.
- Unmapped buys (kept) and their net.

## After

A pass is proposed to Amit as a log-only veto beside NX3-HI's and MERGE1's buys. A failure gets a diagnosis.

## Prediction (written first)

About 10 to 15% of the buys are vetoed and they file more prospectuses soon after. Their net is worse, but these returns are
wild (single days of +50% exist), so t stays near -1. P(pass) about 0.1.

## Result (2026-12-23, run 51221393249): FAILED

Funnel: 6,889 buys, 6,774 mapped to a company, 1,032 vetoed (15%).

1. Vetoed buys: -0.87% a trade. Passed (below 0).
2. Vetoed minus kept (-0.36%): -0.51 points, day-clustered t -1.12 (-3 needed). Failed.
3. NX3-HI's long slots with the veto minus without: +0.0006% a day, NW t 0.02 (2 needed). Failed. The slots lose either way:
   -0.21% a trade with the veto, -0.19% without.

Reported: 13.3% of vetoed companies file another sale prospectus within 14 days, against 3.3% of the kept ones. Median net
-0.83% against -0.32%. Best 5% +35.4% against +20.1%, worst 5% -25.6% against -17.9%. The gap is -0.30 points at $5+ (t -0.69)
and -2.16 points under $5 (t -1.62). By year it runs from -2.0 points (2021) to +2.7 (2023, t 2.37). 115 buys had no company
match and were kept.

The trade data is the 2026-12-22 rebuild described in COSTHI.md's result. The prediction held: 15% vetoed, more sales after,
t near -1.

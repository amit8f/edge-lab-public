# MERGER1: buy companies after an all-cash takeover is signed, hold to the payout (idea 233 / 248 with phase 1)

Registered 2026-12-24, before any deal was collected or any return computed. Track: main. A historical screen: it can only reject. Source:
the 2026-12-24 research review (Test 2 in its small-account notes), told to Amit that day as the next test.

**Question.** After a small account's costs, does buying the target of a signed all-cash takeover pay clearly more than T-bills?

**Mechanism (rule 10).** Other side: shareholders who take most of the offer now so as not to carry the risk that the deal breaks, and funds
that aren't allowed to hold it. The gap pays for that risk. Large funds do this for a living, so the only small-account advantage is
small deals. Published since Mitchell and Pulvino (2001); recent fund returns are T-bills plus 3 to 6 points in good years. It loses
when markets crash and deals break together.

## Deals

- Every 8-K filed 2016-01-04 to 2025-08-31 with item 1.01 (a signed agreement) that EDGAR's full-text search finds for either query:
  `"in cash, without interest" "merger"` or `"per share in cash" "definitive agreement"`.
- Offer price: the dollar amount stated most often as cash per share in the matched documents. Dropped as not all-cash or unclear:
  documents that mention an exchange ratio for shares, stock consideration, a contingent value right or a cash election; no price found.
- The filer's ticker on that day comes from SEC's insider-filing data (forms 3, 4 and 5 filed up to then); delisted names kept.
- The filer must be the target, not the buyer: its close on the filing day is at least 5% above its close six sessions earlier, and between
  80% and 105% of the offer. This also removes blank-cheque companies.
- Close on the filing day >= $5 and median 20-day dollar volume before it >= $500,000. One entry per company per 365 days.

**Checkpoint before any return.** The job stops after building the list. 40 random deals are checked by hand against the filing (right company,
all cash, right price). At least 36 must be right. If not, the extraction may be fixed once, because no return has been seen, and checked again on 40 new ones.

## Rule

- Assumed time to payout, fixed: 45 days if the filing describes a tender offer, 120 days otherwise.
- Yearly spread = (offer / filing-day close - 1) x 365 / days. Buy only if it is 2 to 15 points above T-bills.
- Buy at the next session's open. Ten equal slots, each a tenth of the account at entry, first come first served; ties go to the smaller spread. Idle money earns T-bills.
- Hold until the first of: the stock stops trading (paid at its last close, which is conservative); the next open after the company files an 8-K with item 1.02
  (agreement terminated); the next open after 365 days.
- Costs: 0.1% to buy and 0.1% to sell in the market (`config/risk.yaml`'s 0.2% round trip); nothing at payout.

**Data.** Alpaca daily SIP bars, raw for price and volume, all-adjusted for returns, to 2025-09-30; zero-volume bars dropped; a gap of more than 15
days ends a series. Positions still open then are valued at the last close. T-bills and factors: Ken French. No date from 2025-10-01 on is used; an unfinished deal is not looked up.

## Primary test (one look)

Monthly return of the ten-slot book minus T-bills, 2016-02 to 2025-09. Pass = all of:
1. mean > 0 with Newey-West t >= 3 (3 lags) and a month-bootstrap 95% interval above 0;
2. at least 3 points a year above T-bills;
3. alpha on the Fama-French five factors plus momentum > 0, t >= 2;
4. no calendar year below -10%.

**Control.** A random stock on the same day would only add market noise, so rule 5's control is the factor alpha (3) plus one reported
book: the same slots filled with every deal, whatever its spread. **Near miss:** t >= 1.5 in 1, alpha t >= 1.5, own mean over T-bills > 0.

**Reported, no rule.** Growth, swing, largest fall, against holding SPY; growth after 25% tax; per year; share of deals that broke and their average
loss; days held; five and twenty slots; every-deal book; tender offers against mergers; costs doubled.

**Prediction (written first).** Excess about 2 points a year, t about 1.2 to 2. P(pass) 0.05, P(near miss) 0.35. A swing near 6% a year makes t = 3 need 6 points a year,
so ten years of data can mostly tell us whether it's worth watching.

**If it passes or nearly passes:** a decision card for Amit. **If it fails:** closed, with a diagnosis.

## Amendment 1 (2026-12-24, before any return was computed)

The first list has 315 deals. In the hand check all 40 had the right company, an all-cash offer and the right price, but the tender-offer
flag was wrong: it marked 35 of the 40, while about 12 are tender offers. The words "tender offer" also stand in the no-shop clause of
ordinary merger agreements. The flag sets the assumed time to payout, so it decides which deals the book buys.

- Fixed once, as the checkpoint allows: a deal is a tender offer if its filing defines "the Offer" or an "Offer Price", or says the buyer will commence one.
- Everything else in the list stays. 40 new deals are checked, now for company, all cash, price and the tender flag; at least 36 must be right on all four.
- Data note: a document EDGAR can't serve after five tries is read as empty and logged; a month with more than 5% of them stops the job. One document was (an exhibit in July 2021).
- The first 40 stay in `research/results/MERGER1/MERGER1_sample1.json`.
- Correction: the old flag marked 32 of the first 40, not 35 (20 of 40 flags right). The corrected one is right on all 40.
- **Second check, 2026-12-24: 38 of 40 right on all four, 36 needed: passed.** Wrong: ADT in 2022 (the company's offer for part of its own shares) and Desktop Metal in 2024
  (a price that can be adjusted). Both stay, since the list may only be fixed once. 80 of the 315 deals are tender offers. The return test runs next.

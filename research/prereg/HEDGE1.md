# HEDGE1: the capped news books with the market taken out (news track)

Registered 2026-12-01, before any HEDGE1 number is computed. Source: the long/short split of the forward books
(`/mnt/project-files/reports/Shorts and brokers 2026-12-01.md`, section 1). Over the first 24 forward sessions SPY
fell 12.5%; the capped books' shorts won on down days and their longs on up days, so part of their profit was
the market's direction, not stock picking. Amit chose "Both" on the card "Register HEDGE1 and the per-side
forward report instead?" the same day. One idea. Phase-2 count 210 -> 211 (phase 1 + phase 2 = 226).

The idea comes from forward results, so history can only reject it (PROTOCOL rule 4); the forward copy decides.
No live book changes.

## Question

If each trade of a capped news book is paired with an opposite SPY position of the same dollar size, held over
the same window, does the hedged book still make money after costs?

## Rules

- Books: NXM-ENS (NXM's ENS arm, 3 longs + 3 shorts, `NXM.md`) is the primary arm. NX3-HI (`NX3HI.md`) and
  ENS-HI (`ENSHI.md`) are reported. Their events, walk-forward fits (2019-01 .. 2025-09), firing, slots, entry minute
  and price, next-close exit and costs are unchanged. Holdout from 2025-10-01 untouched.
- Hedge: a long of $500 is paired with a $500 SPY short, and a short with a $500 SPY long, from the same entry
  minute to the same exit close (hedge ratio 1, no beta estimate). SPY's return over that window is NX3's stored
  `spy_ret` (SIP, adjustment all, `nx3_study` minutes stage). Hedged net per trade =
  side x (ret - spy_ret) - the trade's own costs - SPY costs.
- SPY costs: 0.04% of notional round trip (this registration overrides `config/risk.yaml`'s main-track 0.2%,
  which is set for single stocks; SPY's spread is about one cent on ~$600, and IBKR-style commission on $500
  adds about 0.03% round trip). Borrow 0 for a SPY short (easy to borrow). The main-track 0.2% is reported as a
  stress case.

## Primary test (history)

NXM-ENS hedged: daily mean hedged net per trade over test days, mean > 0 with Newey-West (5 lags) t >= 2, AND
positive in at least 5 of the 7 test years (2019 .. 2025-09). Days with no trade don't count.

## Reported, no rule

- The same for NX3-HI and ENS-HI.
- Unhedged vs hedged: mean, daily standard deviation, worst day, and the share of the unhedged profit the hedge
  keeps.
- Beta-scaled hedge (SPY notional = $500 x the stock's 60-day beta, NX1's `beta`) as a check on ratio 1.

## Forward

If NXM-ENS hedged passes: a hedged copy of the forward NXM-ENS book, computed from its own settle files (every
nxm_settle trade carries `spy_ret`), from 2026-12-02. Judged at 100 closed trades: hedged own net per trade > 0
with NW t >= 2 on daily means. NX3-HI and ENS-HI hedged copies are reported beside it.

## Report only (no idea count): per-side forward verdicts

From the same Amit answer: every capped news book (NX3, NX3-HI, ENS-HI and the NXM/NXR/NXK arms) reports its
longs and its shorts separately on the dashboard, and at 100 closed trades on a side, that side's own net per
trade and NW t on daily means. Nothing is decided by it; it says which side carries a book, which matters
because Amit's real account can only buy until margin is approved.

## Prediction (written first)

Most of the November forward profit came from the market's fall, and history's NX3 shorts earn about 0, so the
hedge removes the short side's history profit while costing 0.04% a trade. Probability the primary passes:
about 0.3.

## Run log 2026-12-01 (bug, not a method change)

The first run (46732594928) was dispatched on the work branch, and GitHub restored that branch's own older caches
(nx3-v1 from 2026-11-28, nxvote-v1 from about 2026-11-24) instead of the ones rebuilt on main today that ENS-HI's
run used. Its numbers don't match ENS-HI's on the same rule (ENS-HI 5,358 trades and +0.33%/trade there, against
5,259 and +0.19% in ENS-HI's run), so that run doesn't count. The verdict comes from a rerun on main. The output also
gains a descriptive table (no rule, no count) that Amit asked for: each stored model, plain and HI, as % of $5,000 per
day and in total.

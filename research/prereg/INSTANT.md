# INSTANT: every news model trading pre-open news the moment it decides

Registered 2026-12-07, before any INSTANT number exists. Source: Amit, 2026-12-07 ("for each one in the live tab
just instant ... it does it instantly and sell the same time the next day as usual ... no need to do backtest just
run it"). One idea with nine forward books. Phase-2 count 214 -> 215 (phase 1 + phase 2 = 230). Paper ledger only;
no history test (NX3-EARLY's history run covers NX3's version).

## Books

Nine $5,000 ledger books, one per live news model: NX3 (version 1 XGBoost) and the NXM/NXR/NXK arms LGBM, LIN, MLP,
ENS, XGBR, RFR, KRR, CAT (their frozen version 1 files and fire cuts).

## Rules (NX3-EARLY's rules, applied to each model)

- Events: pre-open events only (first headline after the previous close and before 9:25 ET). In-session events are
  already decided a minute after the news by the existing books, so they are not repeated here.
- Decision time tau = max(first headline, 04:00 ET) + 1 minute; news inputs over the headlines up to tau (the rows
  the NX3 live job logs, with their publish times); stock, market and novelty inputs as NX3 logs them for that
  event; intraday inputs with the open replaced by the last SIP trade before tau (mins_open 0, r_react 0, rv30
  missing; SPY the same way).
- Picks: each model's fired events (|effect| >= its cut) in tau order, ties by symbol, up to 3 longs and 3 shorts;
  a short only where NX3 logged the stock easy to borrow.
- Entry: the first SIP quote at or after tau + 1 minute and before 9:30 with half-spread <= 0.5%; a long pays the
  ask, a short gets the bid. No such quote: no trade. Exit: the next session's close. $500 a trade, commission as
  `config/risk.yaml`.
- Timing: the free real-time feed has no pre-market prices before 8:00, so each day's decisions are computed once
  after 9:46 ET (when 16-minute-delayed SIP data covers 9:30) from data timestamped before each decision, and
  logged to the ledger (kind instant_day) before the exit. Settled after the next close (kind instant_settle).

## Verdict (forward)

For each book at 100 closed trades or 2027-12-31: daily P&L minus its own 9:31 book's pre-open trades on the same
days, mean > 0 with Newey-West t >= 2 (lag 5). Nine books, so a pass needs t >= 2.8 (Bonferroni-style, 9 tests at
5%) before any real money; t >= 2 alone means "keep watching". Reported: each book's own P&L, per side.

## Prediction (written first)

Most books about even with their 9:31 version; pre-market spreads skip many picks. P(any book passes) about 0.2.

## Amendment 1 (2026-12-07, before the first day, no results exist)

Build detail, not a rule change. The picks are computed at 9:47 ET from data timestamped before each decision and
written to `instant/live/<day>.json` for the dashboard. The ledger record (kind instant_day) is written after that
day's close, when the entry quotes are read, and so before the exit at the next close. Both use the same inputs, so
the picks are the same. A model whose pick has no tight pre-market quote before 9:30 has no trade for it.

## Amendment 2 (2026-12-07, before the first day's picks, no results exist)

Amit asked for the books to start today, so the first day moves from 2026-12-08 to 2026-12-07, if this change is
merged before NX3's live job starts that day (9:15 ET). If it is merged later, the first day the job writes is the
first day counted. Nothing else changes.

## Amendment 3 (2026-12-07, before the first day's picks, no results exist)

Amit asked to see the picks as the pre-market happens. A separate job (`tracks/news/instant_early.py`, state branch
state-instant) runs from 04:00 ET to the open and rewrites each model's picks so far every 2 minutes, with the same
inputs and rules as instant_live; the dashboard shows it from 04:00 ET. It is a preview only: the ledger record is
still instant_day, written after the close by NX3's job, and the verdict uses only that. NX3's own job is unchanged.

## Amendment 4 (2026-12-07, before any INSTANT result exists)

Amit asked for an INSTANT version of NX3-HI: a tenth book, INSTANT-NX3-HI, with NX3's model and NX3-HI's bar
(|effect| >= 1.5 x the fire cut, research/prereg/NX3HI.md), otherwise the same rules; judged against NX3-HI's own
9:31 pre-open trades at 100 trades. Also a marking fix for the dashboard only (no ledger effect): open INSTANT trades
are marked at the last SIP minute today, because before 8:00 ET IEX has no trades and the latest-price fallback
was a daily close, which can show a pre-market gap as profit or loss (suspected for MOD -31.8% and EPRX +15.2% on
2026-12-07).

## Amendment 5 (2026-12-10): night preview on the Live tab (display only)

At Amit's request the dashboard's pre-market preview now starts at the Night Session open, 21:00 ET the evening
before (Sun-Thu), instead of 04:00 ET: tau's floor is 21:00 ET until 04:00 ET and the last SIP trade before tau may be a
night trade. **Nothing registered changes**: the ledger books (`instant_day`, `instant_settle`) still use tau =
max(first headline, 04:00 ET) + 1 minute and the first tight quote from then. The preview file is flagged `night` and
is replaced at 04:00 ET by the registered rule's picks. Whether to move the books to the night open is a separate
decision, to be made after seeing how many night picks have a tight quote (half-spread <= 0.5%).

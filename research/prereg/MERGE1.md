# MERGE1: one news book from the votes of eight models (news track)

Registered 2026-12-22, before any MERGE1 trade, return or test statistic is computed. Source: the 2026-12-22 research
review; Amit chose "Merge, stop failed books" on the card the same day. One idea. Phase-2 count 223 -> 224 (phase 1 +
phase 2 = 239).

**What was seen first.** The forward results of every single-model book through 2026-12-21 (`IDEAS.md`), and how
many events pass different bars on full days from Dec 7 to 21 (counts only, no returns; that's how the 1.0 bar was
picked). So nothing before the first session counts, and there is no history test: the models' history has been looked
at many times and could only reject. The forward book decides (rule 23).

## Question

About ten news books trade overlapping picks from the same events, and which one leads keeps changing. Does one book
that averages the models' votes and pays costs once beat the same-day random control, and make money itself?

## Rules

- Events, inputs, entry minute and price, next-close exit, costs and settlement: NX3's, unchanged.
- Voters, equal weight: NX3 (XGBoost), LGBM, LIN, MLP, XGBR, RFR, KRR, CAT, each at its frozen version 1. ENS is left out
  because it is already an average of others. LIN, KRR and CAT vote although their own books failed: dropping voters
  because of their live results would be picking winners after the fact.
- Score: m = mean over the eight of clip(e_i / cut_i, -3, 3), where e_i is the model's effect and cut_i its frozen
  fire cut. The clip stops one model from deciding alone. An event missing any voter's score is skipped.
- Trade when |m| >= 1.0, long if m > 0, short if m < 0 and only where easy to borrow at decision time.
- Up to 3 longs and 3 shorts a day, $500 each, $5,000 book. Slots fill in time order. Events with the same timestamp
  (most pre-open news) go highest |m| first, then by symbol; the older books take them alphabetically.
- Control: as many of the day's decided events at random with the picks' sides, `default_rng(SEED + yyyymmdd + 600)`.
- Ledger only, no orders. Kinds `merge1_day` and `merge1_settle`, in NX3's live job. First session 2026-12-24, or the
  first one whose close is logged by the merged code if that is later.

## Forward test

Read once, at the first day with at least 100 closed trades AND 60 trading days with a pick. Pass: daily picks minus
control, Newey-West (5 lags) t >= 2, AND own mean net per trade > 0 (rule 25). The 60 days are stricter than the older
books' 100 trades: NX3-HI and others passed at 100 trades within 17 to 29 days and then lost money.
If it isn't reached by 2027-12-31 the idea ends as not proven. A pass doesn't mean real money: rules 9 and 18 still hold.

## Reported, no rule

- MERGE1 minus NX3-HI on days both have picks (paired, NW t).
- Median trade, the mean without the best 3 trades, longs and shorts separately.
- An interim line at 100 trades, labelled interim.

## Books stopped with it (Amit's decision, same card)

Last session 2026-12-23. Open trades settle normally and every log stays.
- NXK-KRR and NXK2-CAT: failed their forward tests on 2026-12-22.
- The ten books with no trade cap: NX3-ALL (with its EL-NX3ALL paper orders; held positions are still closed),
  NX3-ALL-HI and the eight NXM-ALL books. Stopped before their 60-day tests because all ten were losing money, so
  they end as STOPPED, not as a test result. NXS-LLM, which only sized NX3-ALL's trades, ends with it.
- NX3-ALL-HI's picks are still written to its log after that, only because COST1 and SURV1-LONG are computed from
  them. Those later days don't count as an NX3-ALL-HI result.

## Prediction (written first)

Averaging should make results steadier but can't remove costs, about 0.65% a trade live, and all the voters lost
together after Nov 24. Probability it passes: about 0.25; probability it beats NX3-HI with paired t >= 2: about 0.1.

# Why ideas lost, and what we could change (standing log, started 2026-11-01)

PROTOCOL rule 24: every FAILED or STOPPED idea gets an entry here in the same PR as its outcome. This file picks up
where `FAILURE_REVIEW_2026-10-24.md` stopped (it covers everything up to Oct 24 and its seven causes: 1 a flexible
model memorised noise, 2 ranks judged instead of money, 3 the model learned "risky" instead of "good", 4 bad
matching between data sources, 5 the edge is real but smaller than the cost, 6 the published effect has faded,
7 not enough data). Other places with diagnoses: `results/V6/REPORT.md` (A1 and M6), `results/META2/META2_diagnosis.json`,
`MECHANISMS.md` (who loses money to each idea). Numbers below are copied from `IDEAS.md` and the result files.
"Shown" means the stored numbers support it; "guess" means they don't.

A fix chosen from these results is a new idea that must be tested forward (rule 23). Nothing here is registered
until Amit says so; section C lists what Claude suggests.

## A. Failed since the Oct 24 review

### W2 (short-seller reports, 303 events, t -0.80) - cause: 3 and 5 together, shown

Post-hoc stage `diagnose` (`results/W2/W2_diagnosis.json`; per-trade means, so slightly different from the per-day
test number of -1.09%):
- The typical trade works. Gross median +0.67%, net median +0.20%. The mean is -0.95% because of the tails: the
  worst 5% of trades (15) lost 52% each, the best 5% gained 29% each. Without both ends the mean is +0.32%.
  2021 (the squeeze year) is the worst: -10.9% a trade. That is consistent with short squeezes in heavily shorted
  names, but the trade-level names weren't looked at, so which names is a guess.
- Costs are 0.46% a trade on average, larger than the typical net gain.
- The move before our entry matters. Where the stock had already fallen more than 3% from the prior close by
  our entry (144 trades) the net was +1.08% a trade (median +0.62%). Where it had risen (85 trades) the net
  was -4.07%. This split was chosen after seeing results, so it is a hint only.
- Article time doesn't matter (before open -0.8%, in session -1.1%, after close +1.8% on 9 trades).
- Not mainly the data: the hand check found 40 of 50 events right, so a fifth of the events are not real short reports; that dilutes the result but doesn't explain the squeeze tail.
What would show it's real: the same rule on days after registration, with a stop that cuts the squeeze tail.

### CH tree arms (chart-reading XGBoost and LightGBM on the 5-minute scanner) - cause: 1, shown for three of four

Scored 2026-11-01 (`results/CH/CH_result.json`; image arms and CHR-P in the next two entries). Under the registered order, rule 21 comes first.
- CHX-M, CHX-P, CHL-P are flagged overfit: their in-sample edge is 2.1x to 4.4x the out-of-sample one. By rule they
  fail before their t is read.
- CHL-M is not overfit but ends at t 2.92 with picks' own mean -0.09% a trade: the edge over random is smaller
  than the cost of trading the flagged stocks at all.
- The penny arms are the interesting ones: out of sample t 3.8 to 4.0, picks' own mean +0.6% a trade after costs,
  factor alpha t 3.6 to 4.4, ahead of the control in 6 or 7 of 7 years, shorts (t ~4) stronger than longs (t ~3).
  The registered rule still calls them failures because the model memorised too (+5% in sample).
- The ORB benchmark didn't reproduce the published result (main +0.01%, t 0.19; penny +0.27%, t 0.83), so any edge
  comes from the models, not from the opening-range idea.
- Pattern: this is NXM-RF again. NX3's tamer trees (NXR: depth 2, large leaves) kept the signal and lost the
  memorising. The same fix is the obvious one here.
Suggested fix (section C, item 3): tamer penny and main arms, history can only reject, a forward book for any that
pass. Odds Claude gives the penny arm: about 0.3 (the out-of-sample number is strong, but costs on penny shorts
depend on borrow, which P1 showed is often missing); the main arm about 0.1.

### CH picture arms (CHI-M, CHI-P: a small CNN reading the chart) - cause: 1 and 7, partly shown

Scored 2026-11-01 after Amendment 1 shrank the net (`results/CH/CH_result.json`). Rule 21 comes first.
- CHI-M: in sample +0.22% a day over the control, out of sample -0.04%, so it learned something in sample and nothing
  that carried over. t -0.60, picks' own mean -0.72% a trade. It made no picks at all in 2025 (why is a guess: the
  model's predictions may all have sat under the cut; the saved predictions weren't inspected).
- CHI-P: +0.82% in sample vs +0.36% out (2.3x, flagged), t 1.90, CI just under zero, picks' own mean -0.81% a trade.
  Its 2025 daily mean is +16%, so a few huge days likely carry the t of 1.90 (not checked).
- Why it lost: guess, two ways. (1) The net was cut down to fit free compute (100,000 sampled training rows a fit,
  3 passes, 8/16/32 filters), and the paper it copies used far more data and larger nets; a fair test of the picture
  idea wasn't possible here. (2) The tree arms on the same rows found the penny signal, so the signal exists in
  numbers; the picture adds nothing the 68 numbers don't already hold. Neither is proven.
- What would change it: more compute (a paid GPU, which Plan v3 says to flag) or a different picture. Odds Claude
  gives either: about 0.05, because the tree arms already hold the same information. Closed; no fix suggested.

### CHR-P (penny tamer LightGBM on the chart scanner) - cause: 5, shown

Scored 2026-11-01 (`results/CH/CH_result.json`), registered the same day as `prereg/CHR.md`.
- The fix worked on the thing it targeted: in sample +1.75% vs out of sample +0.97% (1.8x, under the 2x limit), where
  CHX-P and CHL-P were at 4.3x to 4.4x.
- It paid for that. The out-of-sample edge over the control fell from +1.2% a day to +0.97%, and t from about 3.9 to
  2.91 (rule 12 needs 3.0). Picks' own mean after costs fell from +0.6% a trade to +0.01%. The edge over random is
  real (CI +0.26%..+1.66%, alpha t 3.05) but is about the size of what trading these stocks costs.
- Longs carry it (t 2.80); shorts are weak (t 1.52), and penny shorts also depend on Alpaca having borrow, which P1
  showed it often doesn't.
- Rule 19 on paper: hand check passed, t >= 1.5, picks' own mean > 0 (by 0.01%), so it counts as a near-miss.
  CHR.md says a fail closes, so Amit decides whether it gets a near-miss shadow book (his Oct 24 rule).
- Not checked: the by-year means are 3% to 4% a day in 2021 and 2023 and 3% in 2025 against about 0.2% in other years,
  so a few extreme days may carry the result (rule 22 asks for means and the extreme 5%).
- Rule 22 check, done 2026-11-02 (post-hoc, `results/CH/CH_diagnosis.json`, not pre-registered): the edge over
  control is +0.97% a trade (t 2.91), median +0.57%, winsorised at 1% t 3.25, so it is not one outlier trade. It
  is partly a few big days: the top 10 days give 40% of the total, and without the best 25 days t falls to 0.49.
  Picks' median trade is -1.2% (win rate 46% vs control 44%).
  Splits (diff over control, per trade): wild-ATR tercile +1.06% (calm +0.15%, mid -0.05%); lowest-price tercile
  +0.75%; shorts +0.83% but picks' own short mean -1.31% (longs +0.26% own); top prediction quintile own mean
  +0.61%, bottom two -0.7% to -0.8%. Years 2019 negative, 2024-25 +0.8% to +1.2%.
  Reading: the signal is real against random picks, concentrated in volatile, cheap names, and the picks' own return
  is near zero because shorts lose less than control shorts but still lose. The top-quintile own mean suggests a
  higher cut helps; that is a fix chosen from results, so forward test only (rule 23).

### G2 (customer-supplier links, exact-name matcher, t 0.10) - cause: 6 (faded), shown

The matcher was fixed (46 of 50 links right, 1,759 links) and the effect still isn't there: +0.04% a month, FF5 +
momentum alpha t 0.38, over 103 months with about 96 ranked suppliers a month. G1's 15 of 50 was not the reason it
failed. Same story as M1, M7 and M13: published effects from the 1990s-2010s have faded in 2017-2025 on free data.
Fix: none worth a registration. Closed.

### RL1 and RL2 (monthly rank-label XGBoost, long-short) - cause: 1 and 5, shown

Both flagged by rule 21 (in-sample +7.4% to +8.0% a month against -1.06% out of sample). RL2 cut the memorising
(+1.67% in sample) and added four event inputs (+0.15% a month, t 0.87), but its picks are still about even with
a random long-short before costs, and the 0.65% round trip does the rest. Closed: the monthly cross-section with
free data holds no signal that a model can find, whichever label it learns.

### TB1 (TabICLv2 as META1's take-or-skip model) - cause: 1, shown

Out-of-sample AUC 0.50 against 1.00 in sample; it takes 93% of picks. A bigger model memorises more. Same family as
META1, META2 and NXS-ML. Closed.

### SD1 (fresh vs stale accounting composite) - cause: 6, shown

The fresh composite lost -0.18% a month (alpha t -1.37), the stale one -0.08%. Nothing to replicate in $300M+
stocks. Closed.

### PD1 (post-earnings drift in penny stocks, t 1.37) - cause: 7, partly shown

+3.6% per 60 sessions after costs, but picks' own mean +2.3% (t 0.63) and factor alpha -1.1%. 967 events over 91
months is enough; the spread is wide (CI -1.5% to +9.2%). Exploratory 40-session hold +4.1% (t 1.73) was
read from the same results. Fix: a 40-session forward book would be a new idea with low odds (about 0.15).
Not suggested.

### EAP1 (earnings announcement premium) - cause: 6, shown

+0.01% a week (t 0.10). Only 65% of picks really reported in the hold week, but those that did beat the control
by just +0.06% (t 0.44). So getting the dates right doesn't bring it back. Closed.

### INS1 (insider buys, $5+ stocks, t 0.60) - cause: 5 and 6, guess

+0.19% per 20-session hold vs control, picks' own mean +0.52% against control +0.34%. Right size for a faded effect. Whether
clustering buys (2 or more insiders) helps is untested for $5+ stocks; P4 tested clusters in pennies and found
nothing (t -0.02). Fix: low odds (about 0.1). Not suggested.

### NXS-ML and EXQ (a second model on top of NX3's picks) - cause: 1, shown

NXS-ML: rank correlation 0.23 in sample, 0.022 out of sample. EXQ: overfit and -0.22% a day against EXA1. NX3's
few thousand useful days can't carry a second learned layer. Fixed by using the plain formula (NX3-ALL) and the
fixed ATR exit (EXA1). The successful version of this lesson: NXM-RF failed rule 21, and the tamer NXR models
(depth 2, large leaves) passed.

### AI bot C and its Groq copy (K4, K7) - cause: 5 and a pick bias, partly shown

-13.3% and -17.9% over 8 sessions against -3.4% and -7.4% for coin flips on the same picks. A coin flip losing 3-7%
is the cost of trading every 10 minutes (shown). C winning 21 of 96 trades against about half for the coin is more
than luck would give (shown at that size; 8 sessions is short). Why it picks the losing side is a guess (buying
surges that fade). Already in motion: K8 (once a day) and the proposed C-INV (registered 2026-11-01).

### P1 (shorts after bad penny news) - cause: the filter, shown

71% of signals can't be shorted on Alpaca (35 of 49), 16% hit the position cap. The idea is untested as much as
failed. Proposed in the monthly review: log skipped signals as hypothetical shorts (no idea count).

### CRY-NEWMEME (brand-new Solana/Base meme tokens, -36.8% a trade) - cause: 5 and a pick bias, partly shown

360 closed trades at $25 by 2026-12-01: mean -36.8% a trade against -5.2% for random new tokens at the same time
(dashboard summary, `state-newmeme`), -$3,310 in all. The 3% round trip explains only a small part (shown). Losing
31 points more than a random token is a pick bias: the entry rule (price up over the hour, more buys than sells,
$50k+ volume) buys tokens at the top of their first pump, and the 0.5x stop and rugs take the rest (guess; the
rug and stop shares aren't summarised yet). The prediction written first gave it 0.1 to pass. Fix: closed. A
model fitted on the watcher's records would be a new registered idea (the prereg allows it); Claude gives a fresh
rule on this data low odds and suggests none now.

## B. Fixes named in the Oct 24 review that were never registered

- **B0 / M10 / P3 as an "avoid" flag.** M11 then tested the filter form: it halved the share of picks falling
  30%+ and added no mean. Low odds, not suggested.
- **M5 and P4 "insider buying after a drop, combined with R1".** INS1 and P4 cover insiders alone and found
  nothing. Combining two weak signals on a few hundred events won't have power. Not suggested.
- **W1a's big-outlet group.** Dropped at the hand check (1 of 21 right). A fix needs a parser for who the target of
  a rumour is, which we don't have. Parked.
- **M6 factor-neutral twin.** Waits for M8's 26-week read, as decided.
- **Registered but not run yet** (not failures): W1b, W1c, N1, COMBO1.

## C. Suggested adjustments (not registered)

1. **W2F** (forward only, 1 idea) - **skipped by Amit, 2026-11-01**; W2 stays closed: the W2 events, but enter only if the stock is already down more than 3% from the
   prior close at entry, and stop out if it rises 15% against us; shorts only in names Alpaca can borrow. Judged
   after 60 trading days and 30 closed trades, minus a same-day random control, NW t >= 1.5. Why: it targets
   the two things the diagnosis found (a squeeze tail and entries after the move). Odds Claude gives it: about 0.15,
   because the 3% rule was picked from these results and the stop may cost the best winners too. It also needs
   short sellers' reports to keep coming (about 40 events a year).
2. **P1 skipped-signal log** (no idea count), already in the monthly review.

3. **CHR-P** (registered 2026-11-01, `prereg/CHR.md`; Amit chose penny only, CHR-M not registered) (was: CHR-P and CHR-M, 2 ideas): CH's tree arms with NXR-style regularisation (LightGBM depth 2, 500-row leaves,
   L2 10, the same 68 inputs and rows), rule 21 first, then rule 12 and 11; history can only reject (as NXR); passing
   arms get a $1,000 (penny) or $5,000 (main) shadow book judged by rule 20. Cost: about 30 minutes of GitHub time.
   Odds: CHR-P about 0.3, CHR-M about 0.1. Shorts in penny stocks only where Alpaca allows borrowing.

Everything else above is closed with a reason.

## NXM-LIN, NXK-KRR, NXK2-CAT forward (2026-12-22)

All three failed at 100 trades (LIN t 1.08, KRR t -1.03, CAT t -0.15), and all lost money themselves. Post-hoc
notes, not tests:

- **History's ranking didn't carry forward.** CatBoost was first in history (t 5.30) and is among the worst live.
- **Buys did the damage:** LIN -2.03% a trade on 16 buys, KRR -2.91% on 57, CAT -1.71% on 73. Shorts were near zero
  (+0.07%, -0.23%, -0.44%).
- **After Nov 24 every capped news book lost**, the earlier passes included (NX3-HI -0.55% a trade, ENS -1.30%, LGBM
  -1.98%, XGBR -0.15%, RFR -0.48%). A pass at 100 trades covered 17 to 29 trading days, one kind of market.
- **Costs are about 0.65% a trade live**, over half of NX3-HI's gross (+1.24%).

No fix is proposed here: any change picked from these numbers is a new counted idea (rule 23).

## NX3-ALL, NX3-ALL-HI and the eight NXM-ALL books, stopped (2026-12-22)

Stopped by Amit before their 60-day tests; numbers are settled trades through 2026-12-18. Post-hoc notes, not tests:

- **Most beat random but none made money.** NX3-ALL was +0.31% a day ahead of its control (t 1.54) while its average
  trade lost 0.83%. Seven of the eight model copies sat level with or ahead of random; all lost, -0.09% to -1.08% a trade.
- **Taking everything means paying costs on weak signals.** NX3-ALL took about 90 trades a day. The high-bar copy
  took about 25 and lost less per trade (-0.57%).
- MERGE1 trades at most six a day, which limits this. The cost limit on NX3-HI is a separate idea, not registered yet.

## COST-HI, cost limit on NX3-HI (2026-12-23)

Taking only trades whose expected move was at least 3 times the real cost made the losses go away but left nothing: from
-0.20% a trade to +0.10%, daily t 0.30. Post-hoc notes, not tests:

- **The size of the forecast doesn't say how big the return will be** (shown by the data). Mean gross return by fifth of
  expected move: +0.34%, +0.52%, +0.53%, +0.91%, +0.27%. The top fifth, forecast at about 3.3%, earned the least. The
  expected move is the forecast times the stock's volatility, so the top is mostly the wildest stocks.
- **So all the gain came from avoiding wide spreads.** Skipped trades earned as much before costs as kept ones (+0.52%
  against +0.49%), but cost a median 1.45% against 0.45%.
- **The simple rule does the same job**: a half-spread limit of 0.5% kept 4,113 trades at +0.19% each (own t 1.13).
- **2020 and 2022 lost with every version**; COST-HI made money in 2019 and 2023 to 2025.
- **With real spreads, plain NX3-HI loses in history** (-0.20% a trade), where the flat cost showed a profit.

Closed. A rule based on the forecast's size has no support. COST1's forward copy already tests the spread limit, so no new
fix is proposed.

## DIL1, skip buys from companies that keep selling shares (2026-12-23)

The veto finds the right companies but doesn't make the buys profitable. Post-hoc notes, not tests:

- **The filings work as a warning of a sale** (shown by the data): 13.3% of vetoed companies filed a new sale within 14 days,
  against 3.3% of the others.
- **Most sales come too late to matter.** The trade is out at the next close, and about 87% of vetoed companies file nothing
  within two weeks. That a later sale costs the longer holder is a guess; it wasn't measured.
- **These stocks also hold the biggest winners**: the best 5% of vetoed buys made +35% against +20%, so skipping them drops the
  jackpots with the losers. In 2023 the vetoed buys were the good ones.
- **The kept buys lose too** (-0.36% a trade with real spreads). NX3's buys are weak across the board, not because of one bad
  group. VETO1, LONG1-5, LONG-ENS5 and COST-HI point the same way.

Closed. Under $5 the gap was -2.2 points (t -1.6), which is a hint seen after the fact and not a finding. No fix is proposed.

## SLOWNEWS1, monthly ranking on six months of headlines (2026-12-24)

Nothing was lost to costs, because there was nothing before costs: +0.04% a month against the average stock, t 0.17. Post-hoc
notes, not tests:

- **The word model can't tell next month's winners from losers** (shown by the data): given a stock that beat the
  month's median and one that didn't, it scores the right one higher 51% of the time, 50% in 2021, 2022 and 2025. A monthly rank correlation near 0.02 was there, but
  not in the top 50 or the top and bottom tenths.
- **It learned what kind of stock it was, not what the news said.** Its lowest words are biotech terms and its highest are big
  brokers' names. That makes it a sector and size tilt, which fits a factor alpha below zero.
- **Counting positive and negative words does no better** (-0.06% a month).
- The paper behind this used a language model on full Reuters articles, 26 years and short positions. Ours had Benzinga
  headlines, word counts and buys only. Which of these gaps matters is a guess. The interval's top end, +0.39% a month, still
  allows a small effect.

Closed. No fix is proposed: a better reader would need a model trained only on text from before each test year, which we don't
have.

## SLOWMIX1, slow trend and month-end book (2026-12-24, near miss) - cause: 6 for the trend half, shown

- Alpha t 2.90, 3 needed. The month-end half alone has t 4.18; the trend half alone 1.66 over 1994-2025 and about zero on the real funds since 2017.
- What trend did do is halve the largest fall (21% against 41% without it), mostly in 2000-02 and 2008.
- Lost to holding US stocks since 2010 (11.4% against 14.2% a year) and after tax over the whole period. Sitting out rebounds is the likely reason, a guess.

No fix proposed. It runs forward unchanged as a paper book (Amit, 2026-12-24).

## SPYDAY1, day trading SPY out of its normal range (2026-12-24) - cause: 5, shown

- +0.030% a trade before costs, 0.02% to trade it. The direction beats random sides (t 3.44), so the signal exists; it is about the size of the cost.
- Median trade -0.04% before costs, 37% winners, and the best 5% of trades (+1.4% each) make all the profit. The worst 5% lose 0.8% each.
- It earns in panicky years (2018, 2022) and leaks in calm ones, like insurance.
- Same family as MKTMOM1: the published intraday follow-through is there, and too small for anyone paying a small account's costs.

SPY is closed. One fix, picked from results, so forward only and only with Amit's yes: the same rule on QQQ, which moves more for the same cost
(reported line: t 3.03). Odds that it beats T-bills after costs over the next three years: about 35%.

## MERGER1, buying companies after an all-cash takeover is signed (2026-12-24) - cause: 6, shown for this sample; why it faded is a guess

- The typical deal works: 127 of 145 paid out, +2.1% each in 107 days, roughly 7% a year on the money in use.
- The rare break pays it all back: the other 18 deals lost 5.6% each on average. CPRI (-43%), IRBT (-34%), SPA (-27%) and CCRN (-22%, not finished) alone cost 12.5% of the account.
- What's left is 0.5 points a year over T-bills (t 0.54), with half the slots empty. Picking by spread helps little (every deal: t 0.03).
- Guess: large funds price these gaps, so what remains is about fair pay for the risk. Published returns come mostly from before 2010.
- Not the data: 38 of 40 deals passed the second hand check, and the one known price error in the book flatters it.

Closed, no fix proposed. Judging which deals will break is an antitrust lawyer's job, and 18 bad endings are far too few to train on.

## WIDETREND1, 12-month trends in 13 markets (2026-12-24) - cause: 6, shown

- It worked until 2009 and stopped: t 2.98 over 34 years, but +0.03% a month (t 0.18) since 2010. Stocks, bonds and currencies all faded together.
- It isn't cost: adding the fund fee back gives only about +0.10% a month since 2010. It isn't our build either: it moves with the listed fund DBMF (0.65), and four real trend funds also trailed stocks badly.
- What's left is crash insurance: +25% in 2008 and +19% in 2022. Holding 30% of it cost about 3.6 points a year since 2010.

Closed, no fix proposed. SLOWMIX1's paper book keeps its own small trend part unchanged; this result is a warning that the part adds safety, not profit.

## REBAL2, the month-end rule on foreign stocks (2026-12-24, near miss) - cause: 6 since 2015, shown; and not a new bet

- t 2.89 over 32 years, but it pays only in months when REBAL1 was already in US stocks (+1.02%, t 5.13, 139 months). In the other 93 months it lost 0.29%.
- Since 2015 nothing is left (t -0.04), and the real funds since 2016 give +0.09% over their average window (t 0.28). REBAL1's own US version still had t 3.52 over 2015-2025.
- Why the US part lasted and this one didn't is a guess: more money follows fixed US stock and bond weights.
- What it says about REBAL1: some support before 2015, none after. Its paper record still decides.

No fix proposed. "Foreign stocks only when US stocks lag too" is chosen from this result, and it would be REBAL1 with a different fund.

## AUCTION1, long Treasuries after an auction (2026-12-24, near miss) - cause: 6, shown

- 1993-2009 +0.50% a trade over the usual window (t 2.29), 2010-2025 exactly nothing (t 0.00), and TLT lost 0.23% a trade since 2016.
- The dip before the auction is still in the 32-year average; it wasn't split by period. A sale before auctions would need shorting and is a different idea.
- Cost isn't the reason: 0.04% a trade.

No fix proposed.

## NUM1, the Numerai Signals ranker (stopped 2026-12-24, no verdict) - cause: none of the seven

The contest it was scored by ends on 2026-12-31, about halfway to the 60 rounds needed. What we do know: on validation it scored 0.029 against 0.036 for Numerai's own
free example, after training on a third of the rows and a quarter of the features. No follow-up planned.

## THRESH1, buying stocks when balanced funds are short of them (2026-12-25) - cause: 5, partly shown

- The paper measures the day right after the signal with futures. At the signal's own close we get +0.04 points a held day (t 0.67); one close later -0.05 points (t -0.90). So what little is there goes before we can trade it.
- It held stocks through long falls: 2008 cost 28 points and 2002 13 points.
- The paper's own year ranges look better than ours. Whether that's the futures data or the way they scale the signal is a guess; we didn't have their data.

Closed. REBAL1's calendar half stays the only part of this paper that works for us.

## VRP1, selling crash insurance with two funds (2026-12-25) - cause: 5 and 7, shown

- One day's wait takes a third of the return: 14.3% a year at the signal's close, 9.0% a day later. The signal comes from closing prices, so the paper's version can't be traded as written.
- What is left is mostly stock risk: beta 0.27, alpha t 0.81, and a fall as deep as SPY's.
- The panic side (VIXY, 3% of days) made nothing. The selling side alone had a Sharpe of 0.64 and a 17% fall, better than the whole. That is picked from this result, so it's a hint, not a finding.

No fix proposed. A version that trades at 15:45 on live VIX would need intraday index data we don't have.

## FEDTLT1, long Treasuries around Fed meetings (2026-12-25, near miss) - cause: 7, shown

- Every condition holds except t >= 3 (2.83). With 253 trades and a 1.5% swing per trade, a true edge of 0.27% gives an expected t of about 2.9, so this exam is close to a coin toss for an edge of this size.
- It isn't fading: t 3.11 since 2015, and +0.51% over the usual window on the real TLT since 2016.
- What could still make it false: the paper found it on most of these years, and 2019-2023 had been seen here.

Only new meetings can settle it. A paper book is the honest next step, and it's Amit's call.

## BONDFADE1, shorting long Treasuries after month end (2026-12-30) - cause: 7, partly shown

- Before costs the short made 0.26% a trade, 0.21% after. The typical trade made 0.21% too, so no few trades carry it. The five worst lost 4% to 7%, the five best made 4% to 5%.
- It failed on the 64 trades before August 2002: -0.08% each after costs, against +0.32% since. The gap between the two periods is only 1.6 standard errors, so 64 trades can't prove the effect was missing then.
- Bonds were rising in the 1990s, which eats a short's return: against that year's usual short those trades were still 0.11 points ahead (t 0.61).
- The part since 2002 looks good partly because the source chose the five days on those same years. How much of it is that choice is a guess.
- It only works after months when stocks won, so it does look like the other side of REBAL1's trade and wouldn't spread the risk much.

No fix proposed: dropping the early years or shorting only the first session would be picked from this result.

## IBS1, buying index funds that close near their low (2026-12-25) - cause: 5 and 6, shown

- The effect points the right way but it's small: t 2.19 with the final close in the signal, 1.67 before costs with the 15:45 price, 1.07 after costs. So about half is lost to not knowing the close, and half of the rest to costs.
- Most of the money came in 2017, 2020 and 2025; 2018 and 2023 lost about 3%.
- Three Asian funds (Korea, India, Japan) had t 2.2 to 2.5 each. They trade in New York while their home market sleeps, which would be a reason, but they are the best 3 of 15 and were picked after looking.

No fix proposed.

## CRYHIGH1, large coins near a 20-day high (2026-12-25, near miss) - cause: 6 and 7, shown

- Alpha t 2.31 over five years, but 0.74 since 2022. The money was made in 2020 and 2021 (+61% in half a year, then +238%).
- It avoids falls better than the 28-day trend rule (52% against 70%), mainly because it holds only 30% on average.
- Cost matters: alpha t is 2.76 with no cost, 2.31 at Alpaca's fee and 1.32 at Kraken's lowest tier.

No fix proposed, no book: it moves with CRY-WIDE (0.82), which is already on paper.

## N1B, shorting stocks when two AIs both call a headline bad news (2026-12-28) - cause: 5, partly shown, and 7

- The labels are fine: the hand check found all 15 headlines that both called bad really were bad. The price just doesn't keep falling much after we can trade.
- Before costs a trade day made +0.14% over three days, against a cost of 0.24%. That +0.14% is itself not clearly above zero (t about 0.7).
- The entry is the next open at least 30 minutes after the headline. That most of the fall is over by then is a guess that fits the published work named in the registration; this test didn't measure the first minutes.
- The buying side didn't work either: good-news stocks lost 0.11% after costs (4,431 trades). One-day and five-day holds lose too, and so does each AI alone.
- The AI isn't shown to beat a word list from 2011 on the same headlines (+0.16 points a day, t 0.61).
- Eight months is a short exam: with this much noise the average had to be about +0.58% a trade day to reach t 3. So it rules out a big edge and can't rule out a small one, and a small one wouldn't cover the cost.

No fix proposed. New models on the 2015-2025 headlines are paused until 2027-03-24 (Amit, 2026-12-24).

## COST1, NX3-5X5 and NX3-FRESH, three trims of the news books (live, 2027-01-01) - cause: 5 and 6, shown

- All three helped a little and none was enough, because the trades underneath lost money. In December the nine 3 + 3 news books lost $3,109 together, after making $1,628 in November (same $5,000 size each, signal days to Dec 30).
- COST1: wide-spread entries really are worse (-2.2% a trade against -1.2% for the kept ones), so the history was right about that. It was wrong about the kept ones: +0.65% a trade in 2024-Sep 2025, -1.2% live.
- NX3-FRESH: picks decided on an old price lost 1.0% each, no worse than the rest (-1.3%). It lost less because it traded less.
- NX3-5X5 lost 0.59% a trade against NX3's 1.27% on the same days. It differs in two ways (more names, and shorts only where the stock is easy to borrow), so which one helped isn't shown.
- The random same-day trades lost about as much in December (-1.2% against NX3's -1.3%), so most of the loss is what any trade on these news stocks would have lost after costs. In November the picks were better than random; in December they weren't.

No fix proposed: a filter that only loses less isn't an edge, and picking a fourth trim from these weeks would fit noise. New news models are paused until 2027-03-24 (Amit, 2026-12-24).

## AUTO5-AUTO7, self-improving loops with stricter rules (2027-01-01) - cause: 7, shown

- 200 tries each. The stricter rules worked as a brake: the Ensemble and LightGBM loops and the shuffled control kept nothing. The NX3-HI loop kept four changes.
- Those four looked like a large gain on 2020-2022 (Sharpe 0.20 to 2.37) and were a small loss on 2023 (1.40 to 0.97). Same story as AUTO2-4 on 2026-12-17: the loop learned those three years.
- At double costs the tuned recipe loses money in 2023 (-0.21% a day); the start breaks even.

Closed. Seven loops and about 1,400 tries found nothing that held in a new year, so the limit is the signal in the data, not the search.

## SCOUT-MAIN, AI scouts that argue cases and a picker that decides (live, 2027-01-01) - cause: 5, partly shown

- It beat its coin twin (same stocks and moments, random side) by $4.48 a day, t 0.83, and lost $281 over 102 trades. The twin lost more, so entering these stocks at these moments costs money whichever side you take.
- The book was 10% below its peak on 2026-11-23 and paused itself, so the sample stops there.

No fix proposed. Its jobs still run on market days without being able to trade; stopping them is Amit's call.

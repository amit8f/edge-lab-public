# WIRE1: NX3-HI and NX3 on the wire's clock (news track)

Registered 2026-11-28, before any WIRE1 trade exists. Source: Amit, 2026-11-28: "if all of them test them on the
instantly one" and "I want to have it the moment it comes out to get the best edge", after WIRE0's lead check
(Benzinga's same-stock article comes a median 3.5 hours after the press-release wire). One idea. Phase-2 count
207 -> 208 (phase 1 + phase 2 = 223). NX3, NX3-HI and every other book are unchanged.

## Question

NX3 and NX3-HI react to Benzinga's article. If they react to the press release itself, the moment our listener
reads it on a wire, does the earlier entry earn more?

## Rules

- Source: press releases on the wires the listener reads (PR Newswire and Newsfile now; any wire added later from
  the 2026-11-28 sources report counts from the day it's added), read every 20 s by NX3's live job during its
  session. A release counts only if its title or summary names a ticker the way the listener finds them
  (exchange:ticker or $TAG), and the stock is in NX3's universe.
- Scoring: NX3's live model and firing cut, with the wire title as the headline and every other input computed
  at first sight exactly as NX3 computes them at decision (IEX inputs, previous close). An item seen before 9:30
  ET is decided at 9:31 like NX3's pre-open news; one seen in the session is decided one minute after first sight.
  A stock already decided that day by NX3 (from Benzinga) or by WIRE1 is not decided again.
- Books: WIRE1-HI (NX3-HI's rule: |e|/cut >= 1.5, 3 long + 3 short slots in time order) is the primary arm;
  WIRE1-NX3 (NX3's rule, 3 + 3) is reported. Shorts only where easy to borrow. $500 a trade, next-close exit on
  SIP prices, NX3's costs. Same-day random control: as many of the day's decided wire events at random, same sides.
- Ledger only, no orders. First day: the first session after the build merges (written in an amendment then).

## Verdict (forward only; there is no wire history)

At 4 weeks and 30 WIRE1-HI trades: WIRE1-HI book minus control, daily mean > 0 with NW t >= 1.5, and its own net
> 0. Reported, no rule: WIRE1-HI minus NX3-HI on the same stocks where both traded (did the earlier entry help?),
lead time per trade (first sight vs Benzinga's created_at), the share of picks whose Benzinga article came after
the open, and WIRE1-NX3 the same way.

## Prediction (written first)

Most of NX3's picks are pre-open news entered at 9:31, and a wire release seen at 7am is still entered at 9:31,
so the gain is only where Benzinga's article landed after the open or the release came out in the session. Wire
titles are written by the company (more upbeat) and the model was trained on Benzinga's headlines, so the firing
mix will shift. Probability the primary test passes: about 0.3.

## Amendment 1 (2026-11-28, build notes, before any WIRE1 day exists)

- WIRE1 runs as its own job (`tracks/news/wire1_live.py`, workflow wire1-live.yml, state branch state-wire1),
  because the wire feeds hold only their newest 20-25 releases and NX3's job starts 15 minutes before the open.
  So it decides independently of NX3: a stock NX3 decided from Benzinga is still decided by WIRE1 when a wire
  release names it. The "same stocks" comparison with NX3-HI is reported as planned.
- A release with more than one ticker is left out (NX3's headline rows are single-symbol). A release whose wire
  time is before the previous close is dropped as feed backlog.
- Seeds: WIRE1-NX3 control default_rng(SEED + yyyymmdd + 400), WIRE1-HI's own draw + 500.
- First day: the first session wire1-live logs after this merges (the dashboard card shows it).

## Amendment 2 (2026-12-01, before any WIRE1 day is settled)

GitHub's two crons for wire1-live fired about 12 hours late on Monday 2026-11-30, so the job first ran at 3:31pm ET
and decided only the 90 releases seen in the last half hour (2 picks). That day is settled and kept but left out of
the forward test (`BUG_DAYS`), like NX3's bug days. From 2026-12-01 the listener's job, which runs from 4am ET,
starts wire1-live whenever it isn't running (listen.yml), and it was started by hand for 2026-12-01.

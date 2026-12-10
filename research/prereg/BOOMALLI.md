# BOOM-ALL-I: BOOM-ALL's picks entered the moment they are chosen, from the pre-market (idea 217 / 232 with phase 1)

Registered 2026-12-10 at Amit's request ("the BOOM ones will also have instant ... not at 9:30 but when it starts"),
before any result exists. Same shape as INSTANT (idea 215): forward ledger book, no history test.

**Question.** Does BOOM-ALL's rule make money when its picks are entered at the first tight pre-market quote after they
are chosen, instead of at the 9:30 open?

**Rule.** Frozen BOOM1 + D6 models (`models/boom_short`) and BOOM-ALL's frozen choice file (top 1% by BOOM1 score,
k_short 3, k_long 3), unchanged. From 04:00 ET, every pass (about every 10 minutes, until the open) re-scores the
previous close's universe with the news so far and the pre-market bars up to 16 minutes old, and applies BOOM-ALL's
choice (shorts: the 3 lowest D6 among picks that are shortable and easy to borrow; longs: the 3 highest of the rest).
A stock is **committed** the first time a pass chooses it while its side has a free slot (3 shorts, 3 longs a day); a
committed stock is never swapped out. Entry: the first SIP quote at or after the commit pass's time with a positive
bid and ask and half-spread <= 0.5% (ask for a long, bid for a short); none before 9:30 means no trade. $500 a trade.
Exit: the first minute whose high or low touches entry +-8%, else the close; the first minute after the entry minute
onward. Costs: NX3's cost model (borrow on shorts), as BOOM-ALL. Ledger only, no orders.

**Known differences from BOOM-ALL (stated before results).** Pre-market inputs are thinner early in the morning
(few pre-market bars: gap and dollar volume are 0 when there is no bar by the pass time, as BOOM-ALL's 9:28 rule does
for stocks with none by 9:14), so the D6 ranking early on rests mostly on chart and news inputs. The headline
de-duplication against earlier days is not carried over: this book keeps only today's headlines. An ambiguous bar
(both barriers inside one minute) drops the trade, as BOOM-ALL.

**Start.** 2026-12-10, the day this is merged; days on which the pre-market job did not run (no live file) are not
counted. The fill and the settlement are written the next morning, from history.

**Primary test (forward).** At 100 closed trades (shorts and longs together) or 2027-12-31: own daily P&L mean > 0
with Newey-West t (5 lags) >= 2, and its daily mean minus BOOM-ALL's own book on the same days > 0. Real money
(rule 9) is a separate gate. Exploratory: shorts and longs separately; commit hour.

**Dashboard.** Book card BOOM-ALL-I on Books (BOOM group); today's committed picks as chips in the Live tab's day list
(INSTANT tab), marked from the last SIP trade against the price at commit until the quote is read at 9:30.

# OPPS2: daily lab report, NX3 loss attribution, weekly summary and alerts (research lab stage 2)

Registered 2026-12-17, before any number for it is computed. Source: Amit, 2026-12-17 ("do stage 2"), on the roadmap
he approved the same day: a daily dashboard report, a weekly research summary, and notifications only for significant
findings, validation results or system failures. **Descriptive only: no trading rule, no test, no p-values.** Not
counted (count stays 221, 236 with phase 1). Builds only on OPPS1's files and NX3's own order logs; changes nothing.

## Attribution (`lab/attrib.py`), per NX3 book day d, from OPPS1's `news/<d>` and `state-nx3: nx3/nx3/orders/`
- Prediction: Spearman rank correlation of `e` with the market-adjusted outcome over every decided event; mean net
  per trade of everything that fired; mean net of the decided events below the bar (side = sign of `e`).
- Selection: mean net of the 6 picked (NX3's live rule: first come, ties at the open in symbol order) against the
  6 a ranking by score would hold (3 highest `e` among fired longs, 3 lowest among fired shorts that were easy to
  borrow), against everything fired (the cap's effect), and how many picks were also in the ranked 6.
- Execution: for picked trades with a paper fill, entry fill against the ledger's entry price and the next day's exit
  fill against the ledger's exit price, signed so positive = the fill was better than booked; rejected orders and why.
- One sentence naming the step with the worst average that day.
Known context, stated before any forward number: NX3-TIE (ranking ties by confidence) FAILED in history on 2026-11-24
(+0.015%/day, t 0.20). A forward gap between picked and ranked is therefore treated as noise until a registered test
on data it was not seen on says otherwise; OPPS2 never changes NX3.

## Daily report (`lab/report.py`), per session d
Health; 8% movers by tier and direction; main and penny movers by miss label; the reactive 5-minute view; NX3's
attribution for the session before d. Written to `state-lab: lab/report/<d>.json` (with the Markdown) and shown on the
dashboard's Report tab. An optional 5-sentence summary from the Gemini free tier gets only the report's Markdown (no
headline text) and is dropped when it states a number the report does not contain. Not written for backfilled days.

## Weekly summary
On the week's last session: the week's movers by miss label, the average attribution, and IDEAS.md rows registered or
decided that week (`lab/weekly/<d>.md`), on the Report tab.

## Alerts
When a night's health check is `fail` (an input missing, or a watched live workflow failed in the past 24 hours), the
lab job opens one GitHub issue labelled `lab-alert` (GitHub emails the owner); an open issue with the same title is not
repeated. Routine study failures never alert. Significant findings and validation results keep being reported in the
project thread with their PRs.

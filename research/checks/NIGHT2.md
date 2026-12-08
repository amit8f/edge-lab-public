# NIGHT2: Mon 2026-12-07 daily bars vs the Nasdaq Night Session

Bars: `NIGHT2_bars.json` (hand-check run 47971477235), 10 liquid + 10 small stocks, SIP raw, daily 2026-12-03..07 and
1-minute bars 2026-12-07 00:00Z to 2026-12-08 02:00Z.

1. Daily open and close are still the regular session's. Daily `o` equals the 9:30 minute bar's open on 15 of 20
   (others differ by cents: official auction price vs first-minute open); daily `c` matches the last regular minute
   within cents. Night trades are not folded into o/c.
2. Daily `v` does not include Sunday night's volume: for NVDA and QQQ the daily volume (328.6M, 39.26M) is below the
   sum of Monday's minute bars including Sunday night (332.0M, 39.83M) and above the sum without them. Effect on
   dv20 would be under 2% anyway.
3. Minute bars now run Sunday 21:00 ET onward (AAPL 168 bars Sun night, NVDA 420, small caps 0-71). Our minute pulls
   start at 9:30 (NX3, studies) or 04:00 ET (INSTANT, sip_last, ch_data), so none read night bars, except
   dashboard `sip_last` after 21:00 ET, which marks open trades at the night price (display only).
4. Weekend news is priced from Sunday 21:00: MOD Fri close 142.59, Sunday night 227 -> open 207.76; EPRX 6.27 ->
   7.88 Sunday night -> 2.38 by the open. NX3 sees this through r_open (price at decision / previous close), as it
   did with the 04:00 pre-market. No code change needed.

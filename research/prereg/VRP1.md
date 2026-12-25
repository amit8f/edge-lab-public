# VRP1: get paid for other people's crash insurance, with two funds that can only be bought (main track)

Registered 2026-12-25, before any VRP1 return was computed. Source: Mele, Aziz and Zarattini, "The Volatility Edge" (2025), strategy 4, found in the 2026-12-24
research search Amit asked for. Its two signals were public in Cooper, "Easy Volatility Investing" (February 2013). Count 238 -> 239 (254 with phase 1).

## Mechanism (PROTOCOL rule 10)

VIX is the price of 30-day insurance on the S&P 500. On most days it costs more than the swings that follow. **Counterparty:** investors who pay for protection
and accept a loss on it. **Why it isn't gone:** the seller carries rare, very large losses. **Decay:** a stranger's rebuild of the paper found a Sharpe of 0.67 since 2018 against
1.33 before; a 2025 Chicago Fed paper finds the pay for selling index options near zero after 2012.

## Data and rule (copied; nothing to choose)

- VIX and VIX3M closes (FRED VIXCLS, VXVCLS). SPY, SVXY and VIXY, Alpaca SIP, adjustment=all, 2016-01 to 2025-09. SVXY rises when short-term VIX futures
  fall, VIXY when they rise. SVXY was full strength up to 27 February 2018 and half strength from the 28th.
- Gap = VIX minus the last 10 daily SPY returns' standard deviation x sqrt(252) x 100.
- Gap > 0 and VIX < VIX3M: short volatility worth VIX/100 of the book. Gap <= 0 and VIX < VIX3M: half that. Gap <= 0 and VIX > VIX3M: VIXY worth VIX/100.
  Otherwise T-bills. The short side is SVXY at VIX/100 before 28 February 2018 and at 2 x VIX/100 from then, at most 100%.
- Signals at close t, trades at close t+1 (the paper trades at the signal's own close). A position is only changed when its target is more than 2 points
  away or its fund changes. Idle money earns T-bills. Cost 0.10% of every dollar bought or sold (the paper uses 0.05%).
- Data check; the run stops if it fails: no gap over 5 calendar days in any series; SVXY against minus VIXY daily correlation >= 0.95.

## Primary test (one run), February 2016 to September 2025. All must hold:

1. monthly return over T-bills after costs: mean > 0, Newey-West t >= 3.0 (6 lags), bootstrap 95% interval above 0;
2. Fama-French five-factor plus momentum alpha > 0 with t >= 2 (rule 11), because short volatility is partly a stock bet;
3. p < 0.01 against 5,000 circular shifts of the same weights;
4. largest fall no bigger than SPY's over the same days.

Mean t from 1.5 to 3 with alpha > 0 and condition 4 is a rule 19 near miss. A pass or near miss goes to Amit as a proposal; nothing trades without his yes.

**Honest odds.** The real funds only give 116 months. If the true Sharpe is 0.67 the expected t is 2.1, so even a real edge fails this bar about four
times in five. Prediction: 5% pass, 30% near miss.

## Reported alongside (decides nothing)

Trading at the signal's own close; cost 0.05% and 0.15%; short side and long side apart; from March 2018 only; always short at the same average size; the slope signal
alone; February 2018, March 2020 and August 2024; 10% of the book beside 90% SPY; growth after 25% yearly tax against holding SPY; deflated Sharpe, 254 trials.

## Amendment 1, 2026-12-25 (no strategy return had been computed)

Run 51698583264 stopped at the data check: SVXY against minus VIXY had a daily correlation of 0.81, below 0.95. The check was badly written. It pools two strengths of SVXY, and it
includes 5 and 6 February 2018, when volatility futures jumped after the 16:00 close and SVXY took most of its loss a day later than VIXY's price showed. The check now asks for 0.95
separately before and after 28 February 2018, leaving those two days out, and prints the five days where the funds disagree most. The strategy still trades through both days
at their real prices. If the new check fails too, the run stops again. Nothing else changes.

## Result (2026-12-25, run 51698918369, registered in commit a3cb8bf82 before the run): FAILED

116 months: +0.65% a month over T-bills, t 1.83 (3 needed); factor alpha +0.32% a month, t 0.81; shift p 0.09; largest fall 34.3% against SPY's 33.8%. All four conditions fail. By rule 19 it isn't
a near miss either, because it fell further than SPY.

Reported alongside: 9.0% a year against 15.5% for holding SPY (after tax 6.7% against 13.0%). Trading at the signal's own close, as the paper does, gives 14.3% a year; one day later it gives 9.0%, so
a third of the paper's result is in a price nobody can both see and trade. The VIXY side earned nothing over T-bills. 90% SPY plus 10% of this book: Sharpe 0.81 against 0.78. February 2018 cost 8.8%.

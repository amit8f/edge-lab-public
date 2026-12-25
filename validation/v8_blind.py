"""V8: independent rebuild of REBAL1, STACK1 and FEDTLT1 from SPEC.md alone.

Run: python -m validation.v8_blind --cache <dir> [--budget-min N] [--out <dir>]

How ambiguous lines of the spec were read:
 1. FRED has no 20-year yield from 1987 to September 1993. "Carries the last one" is applied literally, so
    the bond's 1993 benchmark windows before October use the 1986 yield. It can only touch bond trades in
    Nov/Dec 1993; the same numbers without those windows are reported as "without_fred_gap".
 2. Costs are subtracted (net = gross - 0.04%). Benchmark windows must end inside the data.
 3. The 1993 benchmark uses all of 1993, not just November on.
 4. SPY/TLT runs make their own pick from SPY and TLT. January 2016 has no December close, so A and B start
    in February 2016 there. "The same three means" is reported as all four numbers.
 5. The book pays 0.02% on its first purchase of the 2x fund. Costs come off both halves, so each half is
    equal after costs. A close's value is after that close's trades. Holding stocks pays no cost.
 6. Each tax year is a calendar year; the first (Nov-Dec 1993) and last (to Sep 2025) are part years.
 7. The real-fund book keeps T-bills at French's RF.
"""
import argparse
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

FRENCH = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
          "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip")
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS20"
ALPACA = "https://data.alpaca.markets/v2/stocks/bars"
FED_DATES = Path(__file__).with_name("v8_fed_dates.csv")

END = pd.Timestamp("2025-10-01")  # nothing on or after this date is used
FRED_BACK = pd.Timestamp("1993-10-01")  # DGS20 resumes
TRADE_COST = 0.0004  # per round trip, parts A and C
BOOK_COST = 0.0002  # per dollar bought or sold, part B
FUND_FEE = 0.0119 / 252
TAX = 0.25


class V8Error(Exception):
    """A download or a data check failed."""


def check(ok, message):
    if not ok:
        raise V8Error(message)


# ---------- downloads ----------

def fetch(name, url, params=None, headers=None, tries=4):
    """GET with retries. Errors name the source only, never the headers."""
    why = ""
    for attempt in range(tries):
        if attempt:
            time.sleep(5 * attempt)
        try:
            r = requests.get(url, params=params, headers=headers, timeout=60)
            if r.status_code == 200:
                return r
            why = f"HTTP {r.status_code}"
        except requests.RequestException as e:
            why = type(e).__name__
    raise V8Error(f"download failed: {name} ({why}, {tries} tries)")


def parse_french(blob):
    """Daily stock return and T-bill return as fractions; skips the text header and footer."""
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        lines = z.read(z.namelist()[0]).decode("latin-1").splitlines()
    cols, rows = None, []
    for line in lines:
        cells = [c.strip() for c in line.split(",")]
        if "Mkt-RF" in cells:
            cols = cells
        elif cols and len(cells[0]) == 8 and cells[0].isdigit():
            rows.append((cells[0], float(cells[cols.index("Mkt-RF")]), float(cells[cols.index("RF")])))
    check(rows, "French file: no daily rows found")
    f = pd.DataFrame(rows, columns=["date", "mkt", "rf"])
    f.index = pd.to_datetime(f.pop("date"), format="%Y%m%d")
    check((f > -99).all().all(), "French file: missing-value codes in the data")
    return pd.DataFrame({"stock": (f.mkt + f.rf) / 100, "bill": f.rf / 100})


def parse_fred(text):
    """Yield as a fraction, blanks dropped."""
    f = pd.read_csv(io.StringIO(text))
    check("DGS20" in f.columns, "FRED file: no DGS20 column")
    y = pd.to_numeric(f["DGS20"], errors="coerce")
    y.index = pd.to_datetime(f.iloc[:, 0])
    return y.dropna() / 100


def load_funds():
    key, secret = os.environ.get("ALPACA_API_KEY_ID"), os.environ.get("ALPACA_API_SECRET_KEY")
    check(key and secret, "ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY must be set")
    params = {"symbols": "SPY,TLT,SSO", "timeframe": "1Day", "feed": "sip", "adjustment": "all",
              "start": "2016-01-04", "end": "2025-09-30T23:59:59Z", "limit": 10000}
    headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
    rows = []
    while True:
        page = fetch("Alpaca daily bars", ALPACA, params, headers).json()
        for sym, bars in (page.get("bars") or {}).items():
            rows += [(sym, b["t"], float(b["c"])) for b in bars]
        if not page.get("next_page_token"):
            break
        params = {**params, "page_token": page["next_page_token"]}
    check(rows, "Alpaca: no bars returned")
    f = pd.DataFrame(rows, columns=["sym", "t", "close"])
    f["date"] = pd.to_datetime(f.t, utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    check(not f.duplicated(["sym", "date"]).any(), "Alpaca: duplicate bars")
    f = f.pivot(index="date", columns="sym", values="close")
    return f[f.index < END]


# ---------- data checks ----------

def check_long(f, y):
    d = f.index
    check(d.is_monotonic_increasing and d.is_unique, "French file: dates out of order or repeated")
    check(d[-1] == END - pd.Timedelta(days=1), f"French file: last day is {d[-1].date()}, not 2025-09-30")
    check(d[0] <= pd.Timestamp("1993-01-04"), "French file: starts after January 1993")
    recent = d[d >= "1993-01-01"]
    check(recent.to_series().diff().max() <= pd.Timedelta(days=7), "French file: a gap of over 7 days")
    check(f.stock.abs().max() < 0.25, "French file: a daily return over 25%")
    check(f.bill.between(-0.0002, 0.001).all(), "French file: T-bill return out of range")
    check(y.between(0.005, 0.20).all(), "FRED: a yield outside 0.5%-20%")
    check(y.index.is_monotonic_increasing and y.index.is_unique, "FRED: dates out of order or repeated")
    used = d[d >= "1993-10-29"]
    last_seen = y.index[y.index.searchsorted(used, side="right") - 1]
    stale = (used - last_seen).max()
    check(stale <= pd.Timedelta(days=7), f"FRED: a yield is carried for {stale.days} days")


def check_funds(p, long):
    check(sorted(p.columns) == ["SPY", "SSO", "TLT"], "Alpaca: a fund is missing")
    check(p.index[0] == pd.Timestamp("2016-01-04"), f"Alpaca: first day is {p.index[0].date()}")
    odd = p.index.symmetric_difference(long.index[long.index >= "2016-01-04"])
    check(len(odd) == 0, f"Alpaca and French dates differ: {[str(x.date()) for x in odd[:10]]}")
    check(p.notna().all().all() and (p > 0).all().all(), "Alpaca: a missing or non-positive close")
    r = p.pct_change().iloc[1:]
    ref = long.loc[r.index]
    for a, b, low in ((r.SPY, ref.stock, 0.95), (r.TLT, ref.bond, 0.80), (r.SSO, r.SPY, 0.95)):
        c = np.corrcoef(a, b)[0, 1]
        check(c > low, f"{a.name} doesn't track {b.name}: correlation {c:.2f}")
    beta = np.polyfit(r.SPY, r.SSO, 1)[0]
    check(1.8 < beta < 2.2, f"SSO moves {beta:.2f}x SPY, not 2x")


# ---------- building blocks ----------

def bond_returns(dates, yields):
    """Return into each date; the first is NaN, as is any without a yield on the day before."""
    y = yields.reindex(dates.union(yields.index)).ffill().reindex(dates).to_numpy()
    a, b = y[:-1], y[1:]
    disc = (1 + b / 2) ** -40
    price = a / b * (1 - disc) + disc
    days = np.diff(dates.to_numpy()) / np.timedelta64(1, "D")
    return np.concatenate([[np.nan], price - 1 + a * days / 365])


def to_index(returns):
    """Value of 1 invested at the close before the first known return; NaN before that."""
    r = np.asarray(returns, float)
    k = np.flatnonzero(~np.isnan(r))[0]
    v = np.full(len(r), np.nan)
    v[k:] = np.cumprod(1 + r[k:])
    if k:
        v[k - 1] = 1.0
    return v


def newey_west_t(x, lags):
    x = np.asarray(x, float)
    e = x - x.mean()
    s = e @ e
    for k in range(1, lags + 1):
        s += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k])
    return float(x.mean() / np.sqrt(s / len(x) ** 2))


def month_trades(dates, stock, bond, first, last):
    """Part A's trades, as positions in `dates`. stock and bond are value indexes."""
    out = []
    pos = pd.Series(np.arange(len(dates)), index=dates)
    for month, p in pos.groupby(dates.to_period("M")):
        p, n = p.to_numpy(), len(p)
        if not pd.Period(first) <= month <= pd.Period(last) or n < 13 or p[0] == 0:
            continue
        before, seen = p[0] - 1, p[min(15, n - 6) - 1]
        worse = "stock" if stock[seen] / stock[before] < bond[seen] / bond[before] else "bond"
        out.append((p[n - 6], p[n - 1], worse))  # closes of day N-5 and day N
    return out


def net_and_excess(dates, value, buys, sells, hold):
    """Net return of each trade, and net minus the mean net of all `hold`-session windows bought that year."""
    buys, sells = np.asarray(buys), np.asarray(sells)
    window = value[hold:] / value[:-hold] - 1 - TRADE_COST
    by_year = pd.Series(window).groupby(dates.year[:-hold]).mean()  # skips NaN
    net = value[sells] / value[buys] - 1 - TRADE_COST
    return net, net - by_year.loc[dates.year[buys]].to_numpy()


def trade_report(net, excess):
    return {"trades": len(net), "mean_net_pct": 100 * float(np.mean(net)),
            "mean_excess_pct": 100 * float(np.mean(excess)), "t_excess_nw3": newey_west_t(excess, 3)}


# ---------- A and C ----------

def month_end(dates, stock, bond, first, last):
    trades = month_trades(dates, stock, bond, first, last)
    net, excess = np.empty(len(trades)), np.empty(len(trades))
    for name, value in (("stock", stock), ("bond", bond)):
        k = [i for i, t in enumerate(trades) if t[2] == name]
        if k:
            net[k], excess[k] = net_and_excess(dates, value, [trades[i][0] for i in k],
                                               [trades[i][1] for i in k], 5)
    return {**trade_report(net, excess), "stock_picks": sum(t[2] == "stock" for t in trades)}


def fed_trades(dates, meetings):
    """(buy, sell) positions: two sessions before the meeting's last day, one after."""
    out = []
    for m in meetings:
        if m < dates[0]:
            continue
        check(m in dates, f"Fed date {m.date()} is not a trading day")
        i = dates.get_loc(m)
        check(i + 1 < len(dates), f"no close after Fed date {m.date()}")
        if i >= 2:
            out.append((i - 2, i + 1))
    return out


def fed(dates, bond, meetings):
    buys, sells = zip(*fed_trades(dates, meetings))
    return trade_report(*net_and_excess(dates, bond, buys, sells, 3))


# ---------- B ----------

def run_book(r, trades, start, end):
    """Book value at each close from start-1 (before the first purchase, = 1) to end.

    r: dict of daily return arrays: lev, stock, bond, bill.
    """
    buy = {b: pick for b, _, pick in trades}
    sell = {s for _, s, _ in trades}
    lev = other = (1 - BOOK_COST * 0.5) / 2
    held, path = "bill", [1.0]
    for i in range(start, end + 1):
        lev *= 1 + r["lev"][i]
        other *= 1 + r[held][i]
        if i in buy or (i in sell and i != end):
            total = lev + other
            # Dollars traded are sized on the value before costs (the difference is under 0.00001%).
            dollars = abs(total / 2 - lev) + (total / 2 if i in buy else other)
            lev = other = (total - BOOK_COST * dollars) / 2
            held = buy.get(i, "bill")
        path.append(lev + other)
    return np.array(path)


def taxed_yearly(growth):
    """End wealth from 1 when each year's gain is taxed and losses are carried forward."""
    w, losses = 1.0, 0.0
    for g in growth:
        gain = w * (g - 1)
        taxable = max(0.0, gain - losses)
        losses = max(0.0, losses - gain)
        w += gain - TAX * taxable
    return w


def stacked(dates, r, trades, first, last):
    months = dates.to_period("M")
    start = int(np.argmax(months == pd.Period(first)))
    end = len(dates) - 1 - int(np.argmax(months[::-1] == pd.Period(last)))
    check(start > 0, "the book needs a close before its first day")
    book = run_book(r, trades, start, end)
    hold = np.concatenate([[1.0], np.cumprod(1 + r["stock"][start:end + 1])])
    m, yr = months[start:end + 1], dates.year[start:end + 1]
    n = m.nunique()

    def ends(path, group):
        v = pd.Series(path[1:]).groupby(group).last().to_numpy()
        return v / np.concatenate([[1.0], v[:-1]])

    def line(path, after_tax):
        growth = lambda w: 100 * float(w ** (12 / n) - 1)
        fall = (path / np.maximum.accumulate(path) - 1).min()
        return {"growth_pct": growth(path[-1]), "largest_fall_pct": 100 * float(fall),
                "growth_after_tax_pct": growth(after_tax)}

    diff = ends(book, m) - ends(hold, m)
    return {"months": n, "first_day": str(dates[start].date()), "last_day": str(dates[end].date()),
            "book": line(book, taxed_yearly(ends(book, yr))),
            "hold_stocks": line(hold, hold[-1] - TAX * max(0.0, hold[-1] - 1)),
            "monthly_diff_mean_pct": 100 * float(diff.mean()), "monthly_diff_t_nw6": newey_west_t(diff, 6)}


# ---------- all of it ----------

def evaluate(long, yields, funds, meetings):
    d = long.index
    stock, bond = to_index(long.stock), to_index(long.bond)
    no_gap = to_index(bond_returns(d, yields[yields.index >= FRED_BACK]))
    lev = 2 * long.stock - long.bill - FUND_FEE
    r = {"lev": lev.to_numpy(), **{c: long[c].to_numpy() for c in ("stock", "bond", "bill")}}
    span = ("1993-11", "2025-09")

    fd = funds.index
    spy, tlt = funds.SPY.to_numpy(), funds.TLT.to_numpy()
    fr = funds.pct_change()
    real = {"lev": fr.SSO.to_numpy(), "stock": fr.SPY.to_numpy(), "bond": fr.TLT.to_numpy(),
            "bill": long.bill.reindex(fd).to_numpy()}
    real_span = ("2016-02", "2025-09")

    a = month_end(d, stock, bond, *span)
    check(a["trades"] == 383, f"month-end trades: {a['trades']}, expected one in each of 383 months")
    a_no_gap = month_end(d, stock, no_gap, *span)
    return {
        "A_REBAL1": {"long_history": a,
                     "without_fred_gap": {k: a_no_gap[k] for k in ("mean_excess_pct", "t_excess_nw3")},
                     "SPY_TLT": month_end(fd, spy, tlt, *real_span)},
        "B_STACK1": {"long_history": stacked(d, r, month_trades(d, stock, bond, *span), *span),
                     "SSO_SPY_TLT": stacked(fd, real, month_trades(fd, spy, tlt, *real_span), *real_span)},
        "C_FEDTLT1": {"long_history": fed(d, bond, meetings), "TLT": fed(fd, tlt, meetings)},
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", help="ignored")
    ap.add_argument("--budget-min", type=float, help="ignored")
    ap.add_argument("--out", default="research/results/V8")
    args = ap.parse_args(argv)
    try:
        long = parse_french(fetch("Ken French daily factors", FRENCH).content)
        long = long[long.index < END]
        yields = parse_fred(fetch("FRED DGS20", FRED).text)
        yields = yields[yields.index < END]
        check_long(long, yields)
        long["bond"] = bond_returns(long.index, yields)
        funds = load_funds()
        check_funds(funds, long)
        meetings = pd.DatetimeIndex(pd.read_csv(FED_DATES)["meeting"]).sort_values()
        check(meetings.is_unique and meetings[0] >= pd.Timestamp("1994-02-01") and meetings[-1] < END,
              "Fed dates: repeated or outside February 1994 to September 2025")
        result = evaluate(long, yields, funds, meetings)
    except V8Error as e:
        print(f"V8 stopped: {e}", file=sys.stderr)
        return 1
    text = json.dumps(result, indent=2, allow_nan=False)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "V8_result.json.tmp"
    tmp.write_text(text + "\n")
    tmp.replace(out / "V8_result.json")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())

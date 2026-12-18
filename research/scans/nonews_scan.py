"""Descriptive scan (no returns, no trades): what came before the 8%+ movers NX3's news feed never saw?

Reads the lab's mover census (state-lab lab/movers/*.parquet, OPPS1) and the forward SEC filing log
(state leads/sec/*.jsonl), plus FINRA Reg SHO daily short volume. For main + penny movers labelled
"observation: no news" vs all other main + penny movers vs every traded symbol, it reports how often each
was preceded by:
  - an SEC filing public before the open (filed date = previous session or a non-trading day since;
    or an 8-K / 13D accepted on the day before 9:30 ET), by form group;
  - a high off-exchange short-volume ratio on the previous session;
and how clustered the no-news movers are on a few market-wide days.
Base rates over "every traded symbol" include thin names, so lifts are rough. Hypothesis generation only:
any rule built from this gets its own registration and an untouched test period.

Usage: python -m research.scans.nonews_scan --movers DIR --sec DIR --out DIR
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from core import sec, shortdata

GROUPS = {"offering": ("S-1", "S-1/A", "S-3", "424B1", "424B3", "424B4", "424B5"), "8-K": ("8-K",),
          "13D": ("SC 13D", "SC 13D/A", "SCHEDULE 13D", "SCHEDULE 13D/A"), "form 4": ("4",),
          "late filing": ("NT 10-K", "NT 10-Q")}
TICKERS = "https://www.sec.gov/files/company_tickers_exchange.json"
EXCH = {"Nasdaq", "NYSE", "NYSE American", "NYSE Arca", "CBOE"}


def ticker_map(j):
    f = j["fields"]
    ic, it, ix = f.index("cik"), f.index("ticker"), f.index("exchange")
    out = {}
    for r in j["data"]:
        if r[it] and r[ix] in EXCH:
            out.setdefault(int(r[ic]), set()).add(str(r[it]).upper().replace("-", "."))
    return out


def filings(sec_dir, tmap):
    rows = []
    for p in sorted(Path(sec_dir).glob("*.jsonl")):
        for ln in p.read_text().splitlines():
            r = json.loads(ln)
            grp = next((g for g, fs in GROUPS.items() if r["form"] in fs), None)
            for t in tmap.get(int(r["cik"]), ()):
                rows.append({"symbol": t, "filed": r["filed"], "group": grp, "accepted_et": r.get("accepted_et")})
    return pd.DataFrame(rows)


def before_open(fl, days):
    """{(symbol, day): set(groups)} for filings public before `day`'s open, for each session in `days`."""
    days = sorted(days)
    out = {}
    fl = fl.copy()
    fl["filed"] = pd.to_datetime(fl["filed"])
    fl["acc"] = pd.to_datetime(fl["accepted_et"], errors="coerce")
    for prev, d in zip(days, days[1:]):
        dd = pd.Timestamp(d)
        w = fl[(fl["filed"] >= pd.Timestamp(prev)) & (fl["filed"] < dd)]
        same = fl[(fl["filed"] == dd) & fl["acc"].notna() & (fl["acc"] < dd + pd.Timedelta(hours=9, minutes=30))]
        for r in pd.concat([w, same]).itertuples():
            out.setdefault((r.symbol, d), set()).add(r.group)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--movers", required=True)
    ap.add_argument("--sec", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    m = pd.concat([pd.read_parquet(p) for p in sorted(Path(a.movers).glob("*.parquet"))], ignore_index=True)
    m = m[m["tier"].isin(["main", "penny"])].copy()
    m["day"] = m["day"].astype(str)
    m["grp"] = (m["label"] == "observation: no news").map({True: "no news", False: "other movers"})
    days = sorted(m["day"].unique())

    tmap = ticker_map(sec.get(TICKERS).json())
    fl = filings(a.sec, tmap)
    bo = before_open(fl, days)

    # every traded symbol per day (FINRA files list them), for base rates
    short_prev, univ = {}, {}
    for prev, d in zip(days, days[1:]):
        f, _ = shortdata.regsho_day(prev)
        if f is not None:
            f = f[f["total"] > 0].assign(ratio=lambda x: x["short"] / x["total"])
            short_prev[d] = f.set_index("symbol")["ratio"]
        g, _ = shortdata.regsho_day(d)
        if g is not None:
            univ[d] = set(g["symbol"])
    m = m[m["day"].isin(short_prev.keys())].copy()
    m["filing"] = [bo.get((s, d), set()) for s, d in zip(m["symbol"], m["day"])]
    m["short_prev"] = [short_prev[d].get(s) for s, d in zip(m["symbol"], m["day"])]

    res = {"days": len(short_prev), "first": min(short_prev), "last": max(short_prev), "groups": {}}
    base_rows = [{"filing": bo.get((s, d), set()), "short_prev": short_prev[d].get(s)}
                 for d in short_prev for s in univ.get(d, ())]
    base = pd.DataFrame(base_rows)
    frames = {"no news": m[m["grp"] == "no news"], "other movers": m[m["grp"] == "other movers"],
              "every traded symbol": base}
    for name, f in frames.items():
        r = {"n": int(len(f)), "any filing": float(f["filing"].map(bool).mean())}
        for g in GROUPS:
            r[g] = float(f["filing"].map(lambda s: g in s).mean())
        sp = f["short_prev"].dropna()
        r["short ratio median"] = float(sp.median()) if len(sp) else None
        r["short ratio >= 0.6"] = float((sp >= 0.6).mean()) if len(sp) else None
        r["short ratio missing"] = float(f["short_prev"].isna().mean())
        res["groups"][name] = r
    nn = frames["no news"]
    for side in ("up", "down"):
        s = nn[nn["dir_final"] == side]
        res["groups"][f"no news {side}"] = {"n": int(len(s)), "any filing": float(s["filing"].map(bool).mean()),
                                           "offering": float(s["filing"].map(lambda x: "offering" in x).mean()),
                                           "8-K": float(s["filing"].map(lambda x: "8-K" in x).mean()),
                                           "short ratio median": float(s["short_prev"].dropna().median())}
    per_day = nn.groupby("day").agg(n=("symbol", "size"), up=("dir_final", lambda x: float((x == "up").mean())))
    top5 = per_day["n"].nlargest(5)
    res["clustering"] = {"median per day": float(per_day["n"].median()), "top 5 days": top5.to_dict(),
                         "share on top 5 days": float(top5.sum() / per_day["n"].sum()),
                         "days >= 80% one direction": int(((per_day["up"] >= 0.8) | (per_day["up"] <= 0.2)).sum()),
                         "share of movers on those days": float(per_day.loc[(per_day["up"] >= 0.8) | (per_day["up"] <= 0.2), "n"].sum() / per_day["n"].sum())}
    (out / "nonews_scan.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()

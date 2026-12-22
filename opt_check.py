import datetime as dt, glob, json, os, re, statistics as st, urllib.error, urllib.request

H = {"APCA-API-KEY-ID": os.environ["K"].strip(), "APCA-API-SECRET-KEY": os.environ["S"].strip()}


def get(u):
    try:
        with urllib.request.urlopen(urllib.request.Request("https://data.alpaca.markets" + u, headers=H), timeout=30) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, e.read()[:150].decode("utf8", "replace")


syms = []
for f in sorted(glob.glob("bs/boomshort/ledger/days/*.json"))[-3:]:
    d = json.load(open(f)); syms += [p["symbol"] for p in d.get("picks") or [] if p["symbol"] not in syms]
today = dt.date.today(); hi = today + dt.timedelta(days=45)
code, tr = get("/v2/stocks/trades/latest?feed=iex&symbols=" + ",".join(syms))
px = {s: t["p"] for s, t in tr["trades"].items()} if code == 200 else {}
ok = 0; spreads = []; strad = []
for feed in ("opra", "indicative"):
    print(feed, get(f"/v1beta1/options/snapshots/AAPL?feed={feed}&limit=1")[0])
for s in syms:
    c, j = get(f"/v1beta1/options/snapshots/{s}?feed=indicative&limit=1000&expiration_date_gte={today}&expiration_date_lte={hi}")
    if c != 200: print(s, c, j); continue
    sn = j.get("snapshots") or {}; p = px.get(s); rows = []
    for k, v in sn.items():
        m = re.match(r"^(.+?)(\d{6})([CP])(\d{8})$", k); q = v.get("latestQuote") or {}
        if p and q.get("bp") and q.get("ap"):
            rows.append((abs(int(m[4]) / 1000 / p - 1), m[2], m[3], int(m[4]) / 1000, q["bp"], q["ap"], v.get("impliedVolatility"), q.get("t", "")[:16]))
    exp = sorted({r[1] for r in rows}); near = None
    for e in exp:
        for k in sorted({(r[0], r[3]) for r in rows if r[1] == e}):
            a = {r[2]: r for r in rows if r[1] == e and r[3] == k[1]}
            if len(a) == 2 and k[0] <= .1: near = (e, a["C"], a["P"]); break
        if near: break
    if not near: print(s, p, "contracts", len(sn), "no usable near-the-money pair"); continue
    e, C, P = near; mid = lambda r: (r[4] + r[5]) / 2; sp = (C[5] - C[4] + P[5] - P[4]) / (mid(C) + mid(P))
    ok += 1; spreads.append(sp); strad.append((mid(C) + mid(P)) / p)
    print(s, p, "contracts", len(sn), "exp", e, f"straddle {strad[-1]:.1%} of price, bid-ask {sp:.0%} of its cost", "IV call/put", C[6], P[6], C[7])
print("stocks", len(syms), "with a usable pair", ok, "median bid-ask share", st.median(spreads) if spreads else None, "median straddle", st.median(strad) if strad else None)

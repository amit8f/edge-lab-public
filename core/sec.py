# ORIGIN: rate limiter and GET from breakout-scanner pipeline/p02f_edgar_form4.py, daily index parser from
# shadow/sources.py, copied on 2026-10-11.
"""SEC EDGAR access under SEC's fair-access limit: request starts are spaced >= MIN_GAP seconds apart
(<= 8 per second, under the 10 per second cap), shared across threads."""
import re
import threading
import time

import pandas as pd
import requests
from pandas.tseries.holiday import USFederalHolidayCalendar

from core.env import sec_headers

MIN_GAP = 0.125
_lock = threading.Lock()
_next = [0.0]


def _wait_turn():
    with _lock:
        now = time.monotonic()
        start = max(now, _next[0])
        _next[0] = start + MIN_GAP
    time.sleep(max(0.0, start - now))


def get(url, headers=None, tries=8):
    """Response on 200, None on 404, raises after `tries` other failures."""
    headers = headers or sec_headers()
    last = "no response"
    for attempt in range(tries):
        _wait_turn()
        try:
            r = requests.get(url, headers=headers, timeout=60)
        except requests.RequestException as e:
            last = repr(e)
            time.sleep(3 * (attempt + 1))
            continue
        if r.status_code == 200:
            return r
        if r.status_code == 404:
            return None
        last = f"HTTP {r.status_code}"
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"{url}: {last}")


def parse_form_index(text):
    """EDGAR daily form index text -> frame (form, company, cik, filed, file)."""
    lines = text.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("----")) + 1
    rows = []
    for ln in lines[start:]:
        m = re.match(r"^(\S+(?: \S+)*?)\s{2,}(.*?)\s{2,}(\d+)\s+(\d{8})\s+(\S+)\s*$", ln)
        if m:
            rows.append(m.groups())
    df = pd.DataFrame(rows, columns=["form", "company", "cik", "filed", "file"])
    df["filed"] = pd.to_datetime(df["filed"], format="%Y%m%d")
    df["cik"] = df["cik"].astype(int)
    return df


# One-off closures by executive order, which the holiday calendar doesn't know: the day of mourning for
# President Carter, and the 2025 Christmas closure (sec.gov "EDGAR will be closed December 24, 2025 through
# December 26, 2025"), and 2026's ("EDGAR Will Be Closed Dec. 24, 2026 and Dec. 25, 2026", sec.gov, Dec. 15, 2026).
# Markets traded on 2025-12-24, 2025-12-26 and 2026-12-24.
EDGAR_CLOSED = {pd.Timestamp(x) for x in ("2025-01-09", "2025-12-24", "2025-12-26", "2026-12-24")}


def edgar_holiday(d):
    """EDGAR is closed on US federal holidays, some of which are stock-market days (Columbus Day, Veterans
    Day). No index is published for them, and SEC answers the request with 403, not 404."""
    d = pd.Timestamp(d).normalize()
    return d in EDGAR_CLOSED or len(USFederalHolidayCalendar().holidays(d, d)) > 0


def daily_form_index(d):
    """EDGAR daily form index for date d: empty on a federal holiday (no filings are dated that day), None
    when not published yet."""
    d = pd.Timestamp(d)
    if edgar_holiday(d):
        return parse_form_index("----\n")
    q = (d.month - 1) // 3 + 1
    r = get(f"https://www.sec.gov/Archives/edgar/daily-index/{d.year}/QTR{q}/form.{d:%Y%m%d}.idx")
    return None if r is None else parse_form_index(r.content.decode("latin-1"))

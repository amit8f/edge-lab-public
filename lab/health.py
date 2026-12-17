"""OPPS1 health report: which inputs a night's build had, which were missing or late, and which live workflows
failed in the last 24 hours. Missing inputs are reported, never filled in."""
import pandas as pd
import requests

# workflow names (the `name:` line) whose failures are reported
WATCH = ["nx3-live", "listen", "boom-short", "boom-screen", "instant-early", "dashboard", "kick", "lab", "watch",
         "scouts", "wire1-live", "day1-live", "chr-live"]
MIN_BAR_SHARE = 0.80


def check_inputs(d, nx3_rec, boom_rec, n_universe, n_with_bar, n_movers, n_minute_missing):
    """List of {item, status (ok / warn / missing), note} for day d's inputs."""
    d = str(pd.Timestamp(d).date())
    out = []
    if nx3_rec is None:
        out.append({"item": "NX3 day log", "status": "missing", "note": f"no nx3/nx3/days/{d}.json"})
    else:
        w = str(nx3_rec.get("written_utc", ""))[:10]
        st = "ok" if w in (d, str((pd.Timestamp(d) + pd.Timedelta(days=1)).date())) else "warn"
        c = nx3_rec.get("counts", {})
        out.append({"item": "NX3 day log", "status": st,
                    "note": f"{c.get('events')} events, {c.get('decided')} decided, {c.get('fired')} fired, "
                            f"{c.get('missed')} missed, written {nx3_rec.get('written_utc')}"})
        if c.get("missed"):
            out.append({"item": "NX3 missed events", "status": "warn", "note": f"{c['missed']} events missed live"})
    if boom_rec is None:
        out.append({"item": "BOOM1 picks", "status": "missing", "note": f"no boomshort/ledger/days/{d}.json"})
    else:
        out.append({"item": "BOOM1 picks", "status": "ok",
                    "note": f"{len(boom_rec.get('picks', []))} picks, decided {boom_rec.get('decided_at')}"})
    share = n_with_bar / n_universe if n_universe else 0.0
    out.append({"item": "Daily bars", "status": "ok" if share >= MIN_BAR_SHARE else "warn",
                "note": f"{n_with_bar} of {n_universe} symbols have a bar ({share:.0%})"})
    out.append({"item": "Minute bars for movers", "status": "ok" if not n_minute_missing else "warn",
                "note": f"{n_movers} movers, {n_minute_missing} without minute bars"})
    return out


def job_failures(repo, token, now=None, get=requests.get):
    """Last run of each watched workflow and every failed run in the past 24 hours (scheduled or dispatched)."""
    if not token or not repo:
        return {"status": "unknown", "note": "no GitHub token", "last": [], "failed_24h": []}
    now = now or pd.Timestamp.now(tz="UTC")
    runs = []
    try:
        for page in (1, 2, 3):
            r = get(f"https://api.github.com/repos/{repo}/actions/runs", params={"per_page": 100, "page": page},
                    headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
                    timeout=30)
            got = r.json().get("workflow_runs", [])
            runs += got
            if len(got) < 100 or pd.Timestamp(got[-1]["created_at"]) < now - pd.Timedelta(hours=24):
                break
    except (requests.RequestException, ValueError) as e:
        return {"status": "unknown", "note": f"GitHub API: {type(e).__name__}", "last": [], "failed_24h": []}
    last, failed = {}, []
    for x in runs:
        if x.get("name") not in WATCH:
            continue
        last.setdefault(x["name"], {"name": x["name"], "conclusion": x.get("conclusion") or x.get("status"),
                                    "at": x["created_at"]})
        if x.get("conclusion") in ("failure", "timed_out", "startup_failure") and \
                pd.Timestamp(x["created_at"]) >= now - pd.Timedelta(hours=24):
            failed.append({"name": x["name"], "conclusion": x["conclusion"], "at": x["created_at"],
                           "url": x.get("html_url")})
    return {"status": "fail" if failed else "ok", "last": sorted(last.values(), key=lambda v: v["name"]),
            "failed_24h": failed}


def overall(inputs, jobs):
    if any(x["status"] == "missing" for x in inputs) or jobs.get("status") == "fail":
        return "fail"
    if any(x["status"] == "warn" for x in inputs) or jobs.get("status") == "unknown":
        return "warn"
    return "ok"

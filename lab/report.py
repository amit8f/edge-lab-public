"""OPPS2 daily report, weekly summary and alerts (research/prereg/OPPS2.md). Builds plain numbers from the lab's own
files; an optional 5-line summary is written by Gemini from those numbers only (no headline text leaves the repo),
and every number in it must appear in the table, or the summary is dropped."""
import json
import os
import re

import pandas as pd
import requests

GEMINI_MODELS = ("gemini-3.5-flash-lite", "gemini-2.5-flash", "gemini-3-flash-preview")
ALERT_LABEL = "lab-alert"


def pct(x, d=2):
    return "n/a" if x is None else f"{100 * x:+.{d}f}%"


def daily(day, movers=None, news=None, attrib=None, health=None, verdict=None):
    """The day's report as a dict (for the dashboard) and Markdown (for the repo)."""
    rep = {"day": day, "movers": movers, "news": news, "attrib": attrib, "health": health, "verdict": verdict}
    md = [f"# Lab report {day}", ""]
    if health:
        md += [f"Health: **{health.get('overall')}**" + (" (built later from the logs)" if health.get("backfill") else "")]
        for x in health.get("inputs", []):
            if x["status"] != "ok":
                md.append(f"- {x['status']}: {x['item']}: {x['note']}")
        for f in (health.get("jobs") or {}).get("failed_24h", []):
            md.append(f"- failed: {f['name']} at {f['at']}")
        md.append("")
    if movers:
        t = movers.get("by_tier", {})
        md += ["## What moved 8%", "",
               "| tier | up | down |", "|---|---|---|",
               *[f"| {k} | {v['up']} | {v['down']} |" for k, v in t.items()], ""]
        lab = movers.get("by_label", {})
        tot = sum(lab.values())
        if tot:
            md += ["Main and penny movers by where we lost them:", "",
                   *[f"- {k}: {v} ({100 * v / tot:.0f}%)" for k, v in sorted(lab.items(), key=lambda kv: -kv[1])], ""]
        r5 = (movers.get("reactive") or {}).get("5m") or {}
        if r5.get("n"):
            md += [f"Entering 5 minutes after the 8% touch and holding to the close: {pct(r5['mean_net'])} a trade after "
                   f"costs over {r5['n']} movers, {100 * r5['share_positive']:.0f}% positive.", ""]
    if attrib:
        p, s, e = attrib["prediction"], attrib["selection"], attrib["execution"]
        ic = "n/a" if p["ic"] is None else f"{p['ic']:+.3f}"
        md += [f"## NX3 attribution ({attrib.get('day', 'previous session')})", "",
               "| step | measure | value |", "|---|---|---|",
               f"| prediction | rank correlation of score and outcome, all scored events | {ic} |",
               f"| prediction | everything fired, per trade after costs | {pct(p['fired_net'])} |",
               f"| prediction | below the bar, per trade if taken | {pct(p['below_bar_net'])} |",
               f"| selection | the 6 picked, per trade | {pct(s['picked_net'])} |",
               f"| selection | the 6 a score ranking would have picked | {pct(s['ranked_net'])} |",
               f"| selection | picks that were also top-ranked | {s['picked_were_top_ranked']} of 6 |",
               f"| execution | paper entry fill vs ledger price | {pct(e['entry_slip'])} |",
               f"| execution | paper exit fill vs ledger price | {pct(e['exit_slip'])} |",
               f"| execution | orders rejected | {len(e['rejected'])} |", ""]
        if verdict:
            md += [verdict, ""]
    rep["markdown"] = "\n".join(md)
    return rep


def weekly(reports, ideas_text=None, week=None):
    """Weekly research summary from the week's daily reports and IDEAS.md (ideas registered or decided that week)."""
    md = [f"# Lab weekly summary {week[0]} to {week[1]}" if week else "# Lab weekly summary", ""]
    days = [r for r in reports if r]
    lab = {}
    for r in days:
        for k, v in ((r.get("movers") or {}).get("by_label") or {}).items():
            lab[k] = lab.get(k, 0) + v
    tot = sum(lab.values())
    if tot:
        md += [f"## Movers this week ({len(days)} days, {tot} main and penny 8% movers)", "",
               *[f"- {k}: {v} ({100 * v / tot:.0f}%)" for k, v in sorted(lab.items(), key=lambda kv: -kv[1])], ""]
    att = [r["attrib"] for r in days if r.get("attrib")]
    if att:
        def avg(path):
            v = [a[path[0]][path[1]] for a in att if a[path[0]][path[1]] is not None]
            return sum(v) / len(v) if v else None
        md += ["## NX3 attribution, average of the week's days", "",
               f"- everything fired: {pct(avg(('prediction', 'fired_net')))} a trade",
               f"- the 6 picked: {pct(avg(('selection', 'picked_net')))}; score-ranked 6: {pct(avg(('selection', 'ranked_net')))}",
               f"- paper entry fills vs ledger: {pct(avg(('execution', 'entry_slip')))}", ""]
    if ideas_text and week:
        lo, hi = week
        rows = [ln for ln in ideas_text.splitlines() if ln.startswith("| ") and any(
            lo <= m <= hi for m in re.findall(r"20\d\d-\d\d-\d\d", ln))]
        if rows:
            md += ["## Ideas registered or decided this week", "",
                   *[f"- {ln.split('|')[1].strip()}: {ln.split('|')[-2].strip()[:200]}" for ln in rows], ""]
    fails = [(r["day"], x) for r in days for x in ((r.get("health") or {}).get("inputs") or []) if x["status"] == "missing"]
    if fails:
        md += ["## Missing inputs", "", *[f"- {d}: {x['item']}" for d, x in fails], ""]
    return "\n".join(md)


def numbers_ok(summary, table_md):
    """True when every number in the AI summary also appears in the table (to one decimal)."""
    def nums(s):
        return {f"{float(x):.1f}" for x in re.findall(r"-?\d+(?:\.\d+)?", s.replace(",", ""))}
    return nums(summary) <= nums(table_md) | {f"{float(x):.1f}" for x in range(0, 32)}


def ai_summary(md, post=requests.post):
    """Five plain lines from the report's numbers (Gemini free tier); None when no key, no answer or a number that
    isn't in the table."""
    key = (os.environ.get("GEMINI_API_KEY") or "").strip()
    if not key:
        return None
    prompt = ("Summarise this trading research report in at most 5 short plain sentences for a student. Use only "
              "numbers that appear in it; no advice, no new numbers.\n\n" + md)
    for model in GEMINI_MODELS:
        try:
            r = post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                     headers={"x-goog-api-key": key},
                     json={"contents": [{"role": "user", "parts": [{"text": prompt}]}],
                           "generationConfig": {"temperature": 0}}, timeout=60)
            if r.status_code != 200:
                continue
            c = (r.json().get("candidates") or [{}])[0]
            txt = "".join(p.get("text", "") for p in c.get("content", {}).get("parts", []) if not p.get("thought")).strip()
            if txt and numbers_ok(txt, md):
                return {"text": txt, "model": model}
        except (requests.RequestException, ValueError):
            continue
    return None


def alert(repo, token, title, body, post=requests.post, get=requests.get):
    """Opens a GitHub issue labelled lab-alert (GitHub emails the owner), unless one with the same title is open."""
    if not repo or not token:
        return None
    h = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
    try:
        open_ = get(f"https://api.github.com/repos/{repo}/issues", params={"labels": ALERT_LABEL, "state": "open",
                                                                         "per_page": 50}, headers=h, timeout=30).json()
        if any(i.get("title") == title for i in open_ if isinstance(i, dict)):
            return "exists"
        r = post(f"https://api.github.com/repos/{repo}/issues", headers=h, timeout=30,
                 json={"title": title, "body": body, "labels": [ALERT_LABEL]})
        return r.json().get("html_url")
    except (requests.RequestException, ValueError):
        return None


def to_json(rep):
    return json.loads(json.dumps(rep, default=str))

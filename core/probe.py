"""Throwaway: which daily index files does SEC list for late December 2026? (branch only, never merged)"""
import re
import requests
from core.env import sec_headers
h = sec_headers()
B = "https://www.sec.gov/Archives/edgar/daily-index/2026/QTR4/"
for u in ("index.json", ""):
    r = requests.get(B + u, headers=h, timeout=60)
    print("LIST", u or "html", r.status_code, len(r.content))
    if u and r.ok:
        for i in r.json()["directory"]["item"]:
            if re.search(r"202612(2[2-9]|3)", i["name"]):
                print("  ", i["name"], i["last-modified"], i["size"])
for f in ("form.20261228.idx", "form.20261229.idx", "master.20261229.idx", "company.20261229.idx", "crawler.20261229.idx",
          "sitemap.20261229.xml", "form.20261230.idx", "form.20261231.idx"):
    r = requests.get(B + f, headers=h, timeout=60)
    print("FILE", f, r.status_code, len(r.content), "" if r.ok else re.sub(r"<[^>]+>|\s+", " ", r.text)[:200])
r = requests.get("https://www.sec.gov/Archives/edgar/full-index/2026/QTR4/form.idx", headers=h, timeout=120)
print("FULL", r.status_code, r.headers.get("Last-Modified"), {d: r.text.count(d) for d in ("2026-12-28", "2026-12-29", "2026-12-30")} if r.ok else "")

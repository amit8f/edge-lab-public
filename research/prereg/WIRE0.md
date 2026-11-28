# WIRE0: how much earlier the free wires are than Benzinga (descriptive)

Registered 2026-11-28. Source: Amit, 2026-11-28 ("All three"; the wire feeds from the pre-news plan). Descriptive,
not counted (count stays 205).

The listener (core/listener.py, running since late October) already logs PR Newswire and Business Wire every 20
seconds with a hash of each normalised title. `tracks/news/wire_speed.py` (workflow wire-speed.yml) matches the last
20 finished days with Benzinga's headlines from Alpaca by that hash and reports, per wire: matched headlines, median
lead (Benzinga's time minus our first sight; a day's first read is left out), and the share seen 30 s, 60 s and 5
minutes earlier. GlobeNewswire answers 403 from GitHub and stays out.

If the wires are a minute or more earlier on a large share of NX3's events, the next step is a registered rule that
lets NX3 decide on the wire's copy (a new idea); if not, the wire path is dropped.

## Amendment 1 (2026-11-28, after the first run, before any rule uses it): check the lead

The first run (46143807767) matched 472 PR Newswire headlines with a median lead of 2 hours (99% earlier) and no
Business Wire headline at all. A lead that large is more likely Benzinga's own later write-ups than wire copies, so
the report adds a check (descriptive, no rule): title-matched leads by Benzinga author; for wire items with a ticker,
the first same-symbol Benzinga article of any title from 10 minutes before our first sight (median lead, share within
2 and 10 minutes after, share where Benzinga was first); leads by the hour we first saw the item. Benzinga's author
field is kept; headlines are still only hashed, never written.

# N1B: hand check of 100 labels

Done by Claude on 2026-12-28, before any N1B return was computed (research/prereg/N1.md, "Label check"). The 100 headlines
are the fixed random sample in `label_sample.json`. The model labels were visible while I judged, so this is a check for
bugs, not a blind test. The headline text isn't published here.

**No bug found; the returns stage can run.** Labels match their headlines: a mix-up between lines would show as random
labels, and only 1 of 100 headlines got the opposite of the right label (number 29, a cut price target that Gemini called
POS).

| | agree with the hand label |
|---|---|
| Gemini 2.5 Flash | 83 of 100 |
| gpt-oss-120b | 88 of 100 |
| Gemini and gpt-oss with each other | 87 of 100 (79.8% over all 15,000) |

- **What N1B trades, both NEG:** 15 of the 100, and I called all 15 NEG. No false alarm in this sample.
- **What it misses:** I called 25 NEG, so 10 bad headlines give no signal. Nine of the ten are Gemini saying NEU or POS.
- **Why:** of 16 cut price targets, Gemini called 7 NEG and 8 NEU, gpt-oss 15 NEG. Raised targets it called POS 23 times of 24.
  Gemini reads a cut as routine and a raise as good news. The prompt is fixed, so this stays; it makes fewer trades.
- Both models call some routine company news POS (numbers 39, 43, 68, 91). That only touches the exploratory long leg.

Counts over the 15,000: both NEG 1,976, both POS 5,034.

| # | symbol | date | Gemini | gpt-oss | hand |
|---|---|---|---|---|---|
| 1 | VFC | 2025-05-22 | NEU | NEG | NEG |
| 2 | COF | 2025-09-01 | NEU | NEU | NEU |
| 3 | ESS | 2025-02-19 | POS | POS | POS |
| 4 | YUM | 2025-03-05 | NEU | NEU | POS |
| 5 | BRKR | 2025-05-08 | NEG | NEG | NEG |
| 6 | ADBE | 2025-07-09 | NEU | NEU | NEU |
| 7 | ACGL | 2025-09-16 | NEU | NEU | NEU |
| 8 | TTWO | 2025-08-08 | POS | POS | POS |
| 9 | RDN | 2025-04-08 | NEU | NEG | NEG |
| 10 | UGI | 2025-07-01 | NEU | NEG | NEU |
| 11 | MAS | 2025-08-04 | POS | POS | POS |
| 12 | DLR | 2025-02-13 | NEG | NEG | NEG |
| 13 | GPC | 2025-04-04 | POS | POS | POS |
| 14 | MDB | 2025-05-13 | NEU | NEU | NEU |
| 15 | NPCE | 2025-03-04 | NEU | NEU | NEU |
| 16 | TRU | 2025-04-25 | POS | POS | POS |
| 17 | HOG | 2025-05-01 | NEG | NEG | NEG |
| 18 | NAVI | 2025-07-09 | NEU | NEU | NEU |
| 19 | CART | 2025-05-01 | NEG | NEG | NEG |
| 20 | PGR | 2025-03-19 | POS | POS | POS |
| 21 | INTU | 2025-06-13 | POS | NEU | POS |
| 22 | MNR | 2025-02-10 | POS | POS | POS |
| 23 | NVDA | 2025-03-18 | POS | POS | NEU |
| 24 | BXC | 2025-05-01 | NEU | NEU | NEG |
| 25 | TRV | 2025-04-11 | NEG | NEG | NEG |
| 26 | SEDG | 2025-06-25 | POS | POS | POS |
| 27 | YUM | 2025-02-07 | POS | POS | POS |
| 28 | NCNO | 2025-04-02 | NEG | NEG | NEG |
| 29 | RPM | 2025-04-09 | POS | NEG | NEG |
| 30 | WWW | 2025-08-27 | NEU | NEU | NEU |
| 31 | RKLB | 2025-08-07 | NEU | NEU | NEU |
| 32 | ASH | 2025-05-06 | NEU | NEG | NEG |
| 33 | DRI | 2025-09-17 | NEU | NEU | NEU |
| 34 | ZION | 2025-04-22 | NEU | NEU | NEU |
| 35 | ATMU | 2025-08-11 | POS | POS | POS |
| 36 | TILE | 2025-05-02 | NEU | POS | NEU |
| 37 | ENOV | 2025-08-08 | NEG | NEG | NEG |
| 38 | VRRM | 2025-05-07 | NEU | NEU | NEU |
| 39 | JPM | 2025-07-15 | POS | POS | NEU |
| 40 | ALL | 2025-05-06 | POS | POS | POS |
| 41 | SJM | 2025-06-10 | NEG | NEG | NEG |
| 42 | LMB | 2025-07-02 | POS | POS | POS |
| 43 | ALV | 2025-06-30 | POS | POS | NEU |
| 44 | HGV | 2025-07-21 | POS | POS | POS |
| 45 | FCX | 2025-05-14 | NEU | NEU | NEU |
| 46 | RKLB | 2025-07-28 | NEU | NEU | NEU |
| 47 | TSLA | 2025-06-23 | NEU | NEU | NEU |
| 48 | CSCO | 2025-08-13 | POS | POS | POS |
| 49 | ANAB | 2025-08-12 | POS | POS | POS |
| 50 | AKR | 2025-07-29 | NEU | NEU | NEU |
| 51 | BBY | 2025-03-03 | NEU | NEU | NEU |
| 52 | WMT | 2025-02-11 | POS | POS | POS |
| 53 | SNOW | 2025-08-26 | NEU | NEU | NEU |
| 54 | SHO | 2025-02-21 | NEG | NEU | NEG |
| 55 | VTR | 2025-03-10 | POS | POS | POS |
| 56 | LII | 2025-06-30 | NEU | NEU | NEU |
| 57 | VCEL | 2025-05-08 | NEU | NEU | NEU |
| 58 | ANAB | 2025-08-07 | POS | POS | POS |
| 59 | LHX | 2025-07-25 | POS | POS | POS |
| 60 | PAYC | 2025-05-06 | NEU | NEU | NEU |
| 61 | WFC | 2025-09-19 | NEU | NEU | NEU |
| 62 | CYRX | 2025-08-06 | NEU | NEU | NEU |
| 63 | RLJ | 2025-02-18 | NEG | NEG | NEG |
| 64 | ES | 2025-06-25 | POS | POS | POS |
| 65 | CMG | 2025-02-04 | NEG | NEG | NEG |
| 66 | TCBX | 2025-04-25 | NEU | NEG | NEG |
| 67 | RGA | 2025-04-02 | NEU | NEU | NEU |
| 68 | AMZN | 2025-06-10 | POS | POS | NEU |
| 69 | PH | 2025-07-18 | NEU | NEU | NEU |
| 70 | NATL | 2025-08-06 | POS | POS | POS |
| 71 | VCYT | 2025-05-08 | NEU | NEU | NEU |
| 72 | TNDM | 2025-04-30 | NEU | NEU | NEU |
| 73 | CSL | 2025-04-23 | POS | POS | POS |
| 74 | SLB | 2025-07-18 | NEG | NEG | NEG |
| 75 | ILMN | 2025-03-25 | POS | NEU | NEU |
| 76 | AAPL | 2025-05-02 | POS | POS | POS |
| 77 | CC | 2025-06-18 | POS | POS | NEU |
| 78 | CCK | 2025-04-22 | NEG | NEG | NEG |
| 79 | PCAR | 2025-03-18 | NEU | NEU | NEU |
| 80 | WM | 2025-08-26 | NEU | NEU | NEU |
| 81 | CAKE | 2025-05-01 | POS | POS | POS |
| 82 | EWBC | 2025-08-06 | NEU | NEU | NEU |
| 83 | NX | 2025-03-10 | POS | POS | POS |
| 84 | SNOW | 2025-02-10 | NEU | NEU | NEU |
| 85 | FN | 2025-02-04 | POS | POS | POS |
| 86 | CUBE | 2025-08-25 | NEG | NEG | NEG |
| 87 | ITW | 2025-02-19 | NEU | NEG | NEG |
| 88 | CABO | 2025-07-31 | NEG | NEG | NEG |
| 89 | MCD | 2025-05-01 | NEU | NEU | NEU |
| 90 | CBRE | 2025-07-02 | POS | POS | POS |
| 91 | ROIV | 2025-06-18 | POS | POS | NEU |
| 92 | BSX | 2025-09-08 | NEU | NEU | NEU |
| 93 | VAC | 2025-05-06 | NEU | NEU | NEU |
| 94 | FISI | 2025-03-11 | NEU | NEU | NEU |
| 95 | EXC | 2025-02-13 | POS | POS | POS |
| 96 | EXEL | 2025-07-29 | NEU | NEG | NEG |
| 97 | NVDA | 2025-09-11 | NEU | NEU | NEU |
| 98 | CG | 2025-07-14 | POS | POS | POS |
| 99 | MTDR | 2025-04-28 | NEG | NEG | NEG |
| 100 | GPK | 2025-03-24 | NEU | NEG | NEG |

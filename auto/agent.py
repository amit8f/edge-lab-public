"""AUTO1-AUTO7's agent step (research/prereg/AUTO1.md, AUTO2.md, AUTO5.md): ask a free model for one change to
candidate.py.

    python -m auto.agent --candidate auto/candidate.py --trials research/results/AUTO1/trials.jsonl --out /tmp/new.py
    python -m auto.agent --repair /tmp/new.py --error /tmp/smoke_err.txt --out /tmp/new.py   (fix a crash, 2026-12-16)

Writes the proposed file and prints its IDEA line. Never runs the code (the harness and auto.smoke do, offline).
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

from tracks.news import llm

HISTORY = 15
# free models, each with its own daily quota, tried in order. 2026-12-02: Groq removed kimi-k2-instruct, qwen3-32b and
# llama-3.3-70b-versatile (404) and Google gemini-2.5-flash-lite, so the loops ran out after 2 trials; these are the
# names the scouts use today (adaptive/scouts.py). gpt-oss-120b is often spent by K7 (ai_wide) first.
# 2026-12-16: Groq's free tier fell to 100 requests a day per model (AUTO2 ran 6 of 15 trials on 12-15), so Gemini is
# asked first and Groq is the fallback (AUTO2.md Clarification 2026-12-16). The proposer only; scoring is unchanged.
GROQ_MODELS = ("openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b")
GEMINI_MODELS = ("gemini-3-flash-preview", "gemini-3.5-flash-lite", "gemini-2.5-flash")


def prompt(program, src, trials):
    blind = any("verdict" in t for t in trials)      # AUTO5-7: the agent sees kept / which gate failed, not Sharpe
    hist = "\n".join((f"- {t['verdict']}" if blind else f"- score {t.get('score')}, "
                       f"{'KEPT' if t.get('kept') else 'thrown away'}") + f": {t.get('idea', '')}"
                      + (f" (error: {t['error'][:120]})" if t.get("error") else "") for t in trials[-HISTORY:])
    best = max([t["score"] for t in trials if t.get("kept") and t.get("score") is not None], default=None)
    head = "" if blind else f"Best kept score so far: {best}\n\n"
    return (f"{program}\n\n{head}Recent trials:\n{hist or '- none yet'}\n\n"
            f"Current candidate.py:\n```python\n{src}\n```")


def extract(text):
    """(idea, code) from a reply; code None when there is no python block."""
    m = re.search(r"```python\s*\n(.*?)```", text or "", re.DOTALL)
    idea = re.search(r"^\s*IDEA:\s*(.+)$", text or "", re.MULTILINE)
    return (idea.group(1).strip()[:200] if idea else ""), (m.group(1) if m else None)


def _groq(text):
    if not os.environ.get("GROQ_API_KEY"):
        return None
    head = {"Authorization": f"Bearer {os.environ['GROQ_API_KEY'].strip()}"}
    for model in GROQ_MODELS:
        body = {"model": model, "temperature": 0.7, "messages": [{"role": "user", "content": text}],
                **({"reasoning_effort": "medium"} if "gpt-oss" in model else {})}
        try:
            j = llm._post("https://api.groq.com/openai/v1/chat/completions", head, body, "groq")
            return j["choices"][0]["message"]["content"]
        except (llm.QuotaExhausted, RuntimeError, OSError) as e:
            print(f"[agent] {model}: {str(e)[:120]}", file=sys.stderr)
    return None


def _gemini(text):
    if not os.environ.get("GEMINI_API_KEY"):
        return None
    for model in GEMINI_MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        try:
            j = llm._post(url, {"x-goog-api-key": os.environ["GEMINI_API_KEY"].strip()},
                          {"contents": [{"role": "user", "parts": [{"text": text}]}],
                           "generationConfig": {"temperature": 0.7}}, "gemini")
            parts = (j.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
            return "".join(p.get("text", "") for p in parts)
        except (llm.QuotaExhausted, RuntimeError, OSError) as e:
            print(f"[agent] {model}: {str(e)[:120]}", file=sys.stderr)
    return None


def ask(text, providers=None):
    for f in providers or (_gemini, _groq):
        out = f(text)
        if out is not None:
            return out
    raise llm.QuotaExhausted("every free model is out of quota")


REPAIR = ("Your candidate.py crashed in a quick test run on a small slice of the data. Fix only the error below and "
          "keep the idea the same. Don't wrap code in broad try/except to hide errors. Reply with the full fixed file "
          "in one ```python block, preceded by one line starting `IDEA:` that repeats the idea.\n\nError:\n{err}\n\n"
          "candidate.py:\n```python\n{src}\n```")


def repair_prompt(src, err):
    return REPAIR.format(err=(err or "")[-2000:], src=src)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", default="auto/candidate.py")
    ap.add_argument("--trials", default="research/results/AUTO1/trials.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--program", default=str(Path(__file__).parent / "program.md"))
    ap.add_argument("--repair", help="a proposal that crashed the smoke test: ask for a fix instead of a new idea")
    ap.add_argument("--error", help="the smoke test's error text (with --repair)")
    a = ap.parse_args()
    if a.repair:
        err = Path(a.error).read_text() if a.error and Path(a.error).exists() else ""
        idea, code = extract(ask(repair_prompt(Path(a.repair).read_text(), err)))
    else:
        tf = Path(a.trials)
        trials = [json.loads(x) for x in tf.read_text().splitlines() if x.strip()] if tf.exists() else []
        program = Path(a.program).read_text()
        idea, code = extract(ask(prompt(program, Path(a.candidate).read_text(), trials)))
    Path(a.out).write_text(code or "")
    print(json.dumps({"idea": idea, "has_code": code is not None}))


if __name__ == "__main__":
    main()

#!/usr/bin/env bash
# One night of trials for one loop (research/prereg/AUTO2.md, AUTO5.md). Called by auto-models.yml and
# auto-models2.yml from the loop's own branch. Each trial: the agent proposes candidate.py (Gemini first, then Groq);
# a 40-day smoke run checks it (no score shown) and on a crash the agent gets the error for up to REPAIRS fixes; then
# the frozen harness scores it in the sandbox (no secrets, no network) and the loop's decide step keeps or throws it.
# Env: L (loop), N (trials tonight), MAX_TRIALS, HARNESS (auto.harness2|auto.harness3), DECIDE (auto.decide|auto.decide3),
#      PROGRAM (agent instructions), LIMIT (seconds per scoring run), REPAIRS (default 2).
set -u
T="research/results/${L^^}/trials.jsonl"
C="auto/loops/$L/candidate.py"
REPAIRS="${REPAIRS:-2}"
mkdir -p "$(dirname "$T")"
sandbox() {   # the candidate runs with no secrets and no network
  local secs="$1"; shift
  sudo unshare -n -- sudo -u "$USER" env -i PATH="$PATH" HOME="$HOME" PYTHONPATH=. timeout "$secs" .venv/bin/python "$@"
}
for i in $(seq 1 "$N"); do
  done_n=$( [ -f "$T" ] && wc -l < "$T" || echo 0 )
  [ "$done_n" -ge "$MAX_TRIALS" ] && { echo "$L reached $MAX_TRIALS trials; run stage check"; break; }
  if [ "$done_n" -eq 0 ]; then
    cp "auto/loops/$L/start.py" /tmp/new.py && echo '{"idea": "starting recipe (the frozen model)"}' > /tmp/idea.json
  else
    PYTHONPATH=. .venv/bin/python -m auto.agent --program "$PROGRAM" --candidate "$C" --trials "$T" --out /tmp/new.py > /tmp/idea.json \
      || { echo "agent failed (quota?)"; break; }
    r=0
    while ! sandbox 300 -m auto.smoke --events cache/auto2/events.parquet --candidate /tmp/new.py > /dev/null 2> /tmp/smoke_err.txt \
          && [ "$r" -lt "$REPAIRS" ] && [ -s /tmp/new.py ]; do
      r=$((r + 1))
      echo "$L trial $done_n: smoke test crashed, repair $r"
      PYTHONPATH=. .venv/bin/python -m auto.agent --repair /tmp/new.py --error /tmp/smoke_err.txt --out /tmp/fix.py > /tmp/fix.json \
        || break
      [ -s /tmp/fix.py ] && cp /tmp/fix.py /tmp/new.py || break
    done
    python3 -c "import json,sys; d=json.load(open('/tmp/idea.json')); d['repairs']=$r; json.dump(d,open('/tmp/idea.json','w'))"
  fi
  sandbox "$LIMIT" -m "$HARNESS" --stage tune --loop "$L" --events cache/auto2/events.parquet --candidate /tmp/new.py \
    > /tmp/score.json 2> /tmp/err.txt || true
  [ -s /tmp/score.json ] || tail -c 300 /tmp/err.txt | tr '\n' ' ' > /tmp/score.json
  PYTHONPATH=. .venv/bin/python -m "$DECIDE" --new /tmp/new.py --idea-json /tmp/idea.json --score-json /tmp/score.json \
    --candidate "$C" --trials "$T"
  git add "research/results/${L^^}" "$C" && git commit -q -m "${L^^} trial $done_n" || true
  [ $((i % 5)) -eq 0 ] && git push -q origin "$L" || true
done
git push -q origin "$L"

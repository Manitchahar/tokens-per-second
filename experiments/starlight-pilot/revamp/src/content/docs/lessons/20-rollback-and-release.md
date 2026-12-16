---
title: "Plan a rollback and write a release note"
description: "Restore a last-known-good local configuration, verify that a client can use it, and explain when to roll back."
---

**Time:** 15–20 minutes. **Prerequisites:** Lesson 18's broken-alias run and **server-baseline.json**, or the analogous CPU fixtures.

## Predict

Readiness turns green after restart. What must a real client prove before you declare recovery?

## Try

**Optional GPU route:** save the failed result with UTC. Stop **only** the test server with Ctrl+C in its terminal. From the same project root, restore the saved baseline parameters; don't edit the candidate and call that a rollback.

~~~bash
vllm serve "$PWD/model-snapshot" --served-model-name inference-lab \
  --host 127.0.0.1 --port 8000 --load-format safetensors --dtype float16 \
  --max-model-len 1024 --max-num-seqs 1
~~~

Wait using Lesson 17's readiness check, then run the same correctly addressed request that failed in Lesson 18. Save its actual output.

~~~bash
base=http://127.0.0.1:8000
date -u '+%Y-%m-%dT%H:%M:%SZ'
curl -fsS --max-time 5 "$base/v1/models" > evidence/models-recovered.json
curl -fsS --max-time 15 -o evidence/recovery.json \
  -H 'Content-Type: application/json' \
  -d '{"model":"inference-lab","messages":[{"role":"user","content":"Reply with only OK."}],"temperature":0,"max_tokens":8}' \
  "$base/v1/chat/completions"
python - <<'PY'
import json
from pathlib import Path
root = Path("evidence")
models = json.loads((root / "models-recovered.json").read_text())["data"]
reply = json.loads((root / "recovery.json").read_text())
assert any(model["id"] == "inference-lab" for model in models)
assert reply["model"] == "inference-lab"
assert reply["choices"][0]["message"]["content"].strip()
print("Client contract recovered; next rerun the fixed quality cases.")
PY
python quality.py evidence/quality-recovered.json
~~~

### CPU fixture route: pass, reject, recover

No server, network, model, or GPU is used. Save as `recovery_fixture.py` and run `python recovery_fixture.py`. Keep the request fixed and change only the simulated service alias.

~~~python
import json
from pathlib import Path

alias = "inference-lab"
request = {"model": alias, "prompt": "Reply with only OK."}

def reply(served_alias):
    if request["model"] != served_alias:
        return 404, {"error": "unknown model"}
    return 200, {"model": served_alias, "content": "OK"}

def passes(status, body):
    return status == 200 and body.get("model") == alias and body.get("content") == "OK"

baseline = reply(alias)
negative = reply(alias + "-broken")
restored = reply(alias)
assert passes(*baseline)
assert negative[0] == 404 and not passes(*negative)
assert passes(*restored) and restored == baseline

out = Path("evidence")
out.mkdir(parents=True, exist_ok=True)
out.joinpath("cpu-recovery.json").write_text(json.dumps({
    "mode": "cpu-fixture",
    "baseline_status": baseline[0],
    "negative_status": negative[0],
    "recovered_status": restored[0],
    "measured_gpu": False,
}, indent=2) + "\n", encoding="utf-8")
print("CPU fixture: baseline PASS -> wrong alias REJECTED -> baseline PASS")
~~~

Expect statuses **200 → 404 → 200**. This proves the fixture contract and recovery exercise, not a real server rollback.

## Check your understanding

Recovery means the negative control failed as intended and the baseline answers the same request and passes the fixed quality cases. Health alone isn't proof. CPU results prove fixture recovery only.

## Save your evidence

Write **evidence/release-note.md** as a one-page handoff. Include UTC and hardware or simulation mode; baseline and candidate config filenames; the change and hypothesis; workload, TTFT and errors with units; quality cases and newly failing IDs; decision and reasons; rollback trigger, recovery command and proof; limitations and one next action. “Reject; keep baseline” is a good outcome when evidence supports it.

---
title: "Health, readiness, logs, and metrics"
description: "Read queue and latency signals, then reproduce an alias error without touching a deployed service."
---

**Time:** 15–20 minutes. **Prerequisites:** Lesson 17's launch configs and your loopback GPU service, or Lesson 19's CPU fixture.

## Predict

Both health checks pass, but **inference-lab** requests fail. Would you change scheduling or check the advertised model name first? Predict the HTTP status family.

## Try

**Practice route:** assume both probes return 200, the listed alias is `inference-lab-broken`, and the request for `inference-lab` returns 404. Diagnose the mismatch, then complete the runnable fixture in Lessons 19 and 20.

**Optional GPU route:** after baseline requests, capture [Prometheus metrics](https://docs.vllm.ai/en/v0.35.0/usage/metrics/). A growing queue with higher time to first token (TTFT) suggests waiting. Slow output tokens with little queue suggest decode. These are clues, not proof. Record client errors and timeouts too.

~~~bash
curl -fsS --max-time 5 http://127.0.0.1:8000/metrics > evidence/metrics-baseline.prom
grep -E '^vllm:(num_requests_waiting|request_queue_time_seconds_count|time_to_first_token_seconds_count|request_time_per_output_token_seconds_count)' evidence/metrics-baseline.prom
~~~

Stop the known-good baseline in its own terminal. Copy its config and break only the alias, keeping the one-sequence limit. The drill does not depend on the eight-sequence trial working.

~~~bash
python - <<'PY'
import json
from pathlib import Path
cfg = json.loads(Path("evidence/server-baseline.json").read_text())
args = cfg["argv"]
args[args.index("--served-model-name") + 1] = "inference-lab-broken"
Path("evidence/server-negative-control.json").write_text(json.dumps(cfg, indent=2) + "\n")
PY

vllm serve "$PWD/model-snapshot" --served-model-name inference-lab-broken \
  --host 127.0.0.1 --port 8000 --load-format safetensors --dtype float16 \
  --max-model-len 1024 --max-num-seqs 1
~~~

Once ready, use Terminal B. The POST deliberately saves error status and body instead of treating curl success as an API pass.

~~~bash
base=http://127.0.0.1:8000
curl -fsS --max-time 5 "$base/health" -o /dev/null
curl -fsS --max-time 10 "$base/health_generate?timeout_s=2" -o /dev/null
curl -fsS --max-time 5 "$base/v1/models" > evidence/models-negative-control.json
curl -sS --max-time 15 -o evidence/negative-control.json -w '%{http_code}\n' \
  -H 'Content-Type: application/json' \
  -d '{"model":"inference-lab","messages":[{"role":"user","content":"Reply with only OK."}],"temperature":0,"max_tokens":8}' \
  "$base/v1/chat/completions" | tee evidence/negative-control-status.txt
~~~

## Check your understanding

Expect **200** for both probes, the wrong alias in the model list, and **4xx** for generation under the original alias. A timeout or 5xx is not evidence of this failure. On CPU, reproduce the mismatch in the fixture.

## Save your evidence

Save the failing request's status, model list, and error JSON under **evidence/**. Record the symptom and your diagnosis in the manifest. Leave the failed rehearsal for Lesson 20's recovery.

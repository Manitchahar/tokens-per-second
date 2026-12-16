---
title: "Diagnose a failing request"
description: "Make a safe request error on localhost and prove that a known-good request still works."
---

Prerequisite: lesson 7's working request or a clear practice fixture.

## Predict

If you send **a wrong model alias** to a reachable server, will you see an HTTP response or “connection refused”?

## Try

**Optional live route:** change only the model name and keep the localhost address.

```bash
curl -sS -i http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"not-inference-lab","messages":[{"role":"user","content":"Name one fruit."}],"max_tokens":16}'
```

Then run the known-good request from lesson 7 again. **Practice route:** classify these sample outputs: `HTTP 404 — model not found` and `curl: couldn't connect to server`.

## Check your understanding

The first case reached the server but was rejected. The second never got an HTTP response. On the live route, record the actual error status rather than expecting a specific error message, then confirm the good request still streams. If the server never started, that is a setup issue, not a passing wrong-alias test.

## Save your evidence

Keep both outputs, the changed input, and your diagnosis. Next, freeze the configuration before measuring load.

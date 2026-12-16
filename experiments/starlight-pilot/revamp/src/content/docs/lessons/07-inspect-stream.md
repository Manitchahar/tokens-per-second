---
title: "Send and inspect a streamed request"
description: "Mark the first visible text event and the end of a localhost stream."
---

Prerequisite: either a reachable localhost server from lesson 6 or the example stream from lesson 3.

## Predict

If curl displays each event immediately, did that alone make the model faster?

## Try

**Optional live route:** send one short prompt to your own loopback server.

```bash
curl -fNsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inference-lab","messages":[{"role":"user","content":"Name one fruit."}],"max_tokens":16,"temperature":0,"stream":true}'
```

**Practice route:** return to lesson 3 and make the same annotations on its fixture. On either route, mark the first nonempty content delta and the completion event. Don't gate the test on one exact fruit.

## Check your understanding

The `-N` option affects display buffering, not inference speed. A role-only event doesn't count. If there's no content, inspect the server log and the finish reason. Successful streaming is a smoke test, not evidence of speed or correctness.

## Save your evidence

Keep a short transcript with the two marks, labeled live or practice. Remove secrets and use only a harmless, non-sensitive prompt.

## Go deeper

[vLLM quickstart](https://docs.vllm.ai/en/v0.35.0/getting_started/quickstart/).

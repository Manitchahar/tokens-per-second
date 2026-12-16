---
title: "Start vLLM and list the model"
description: "Bind a vLLM server to localhost and confirm the name clients should use."
---

Prerequisite: choose your route in lesson 5. Practice learners can complete this with the fixture below.

## Predict

Should an API client use the path on disk or the name the server advertises?

## Try

**Optional live route:** in the pinned Linux environment, keep the server in one terminal. It listens only on your machine.

```bash
vllm serve "$PWD/model-snapshot" --served-model-name inference-lab \
  --host 127.0.0.1 --port 8000 --load-format safetensors --dtype float16 \
  --max-model-len 1024 --max-num-seqs 1
```

From a second terminal on that same host:

```bash
curl -fsS http://127.0.0.1:8000/v1/models
```

**Practice fixture:**

```json
{"object":"list","data":[{"id":"inference-lab"}]}
```

## Check your understanding

The client uses `inference-lab`, not the directory name. The listing confirms a reachable endpoint and one advertised model; it doesn't prove generation. Connection refused means check the process, host, and port. A memory error during startup belongs in the build log, not in your list of successful tests.

## Save your evidence

Keep the exact launch command and the list response, labeled live or practice. The one-sequence cap here makes a small smoke test; the benchmark stage deliberately changes its configuration.

## Go deeper

[vLLM serve options](https://docs.vllm.ai/en/v0.35.0/cli/serve/).

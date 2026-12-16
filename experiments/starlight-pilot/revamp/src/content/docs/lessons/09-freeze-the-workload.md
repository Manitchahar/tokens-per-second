---
title: "Freeze the workload"
description: "Set the rules for a fair comparison before you collect numbers."
---

**Outcome:** Write a small test plan someone else can reproduce. **You need:** the working `inference-lab` server from Serve, vLLM 0.35.0, and the path to the same pinned Qwen2.5-0.5B-Instruct snapshot (`MODEL_DIR`).

## Predict

Imagine timing two delivery riders, but only the second rider gets the short route. A faster finish tells you very little about the rider. A serving benchmark has the same problem. Before you change anything, predict which will get worse first as several requests overlap: the wait for the first token or the total number of tokens the server can deliver per second. Write one sentence; being wrong is useful.

## Try

**Practice route first:** write the workload card below without running a server. Mark hardware and outputs as not measured.

**Optional GPU route:** confirm that the client is talking to the right server. Record the snapshot revision used to fetch the model, not just its model name.

```bash
export MODEL_DIR="$PWD/model-snapshot"
vllm --version
printf 'Pinned snapshot directory: %s\n' "$MODEL_DIR"
curl -fsS http://127.0.0.1:8000/v1/models
```

## Check your understanding

The model list should contain `inference-lab`, the API name. The benchmark tokenizer must come from `MODEL_DIR`, not from that alias. If the model list is empty or unreachable, fix the server smoke test first. Do not start a benchmark to debug a missing endpoint.

## Save your evidence

Create `evidence/workload.md`. Record GPU, model revision, vLLM version, launch flags (`--max-num-seqs 1`), and this workload: 100 timed synthetic attempts, seed 42, 128 requested prompt tokens, 32 requested output tokens, 8 offered requests per second, client cap 8, five warm-up requests. Reuse the same model, environment, cache policy and protocol for both server versions. Request lengths are configured targets; retain actual counts too. The [versioned benchmark options](https://docs.vllm.ai/en/v0.35.0/cli/bench/serve/) describe each control.

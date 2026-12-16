---
title: "Check the environment and pin your stack"
description: "Choose a practice or real-GPU route and record a reproducible setup."
---

You can finish the course with the supplied fixtures. Use a real GPU only if you already have a suitable Linux environment and choose to run it. WSL needs working GPU passthrough; these commands aren't for native Windows.

## Predict

Does seeing a GPU in `nvidia-smi` prove a particular model and context size will fit?

## Try

**Practice route:** record “fixture, no GPU run.” Read the expected outputs in lessons 6–8 and continue with the fixtures.

**Optional real route:** use a supported NVIDIA GPU, a CUDA 13-compatible driver, Python 3.12 with uv, and disk/network access. Check `nvidia-smi` against the [official installation guide](https://docs.vllm.ai/en/v0.35.0/getting_started/installation/gpu/). In a fresh scratch directory on that Linux machine, pin the stack and model snapshot:

```bash
uv venv --python 3.12 --seed --managed-python
source .venv/bin/activate
uv pip install 'vllm==0.35.0' --torch-backend=cu130
hf download Qwen/Qwen2.5-0.5B-Instruct \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 \
  --local-dir ./model-snapshot
```

If `hf` is missing, use the [official CLI setup](https://huggingface.co/docs/huggingface_hub/en/guides/cli) and record its version. This example uses the [pinned model revision](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/commit/7ae557604adf67be50417f59c2c2f167def9a775), listed as Apache-2.0, and does not request remote model code.

## Check your understanding

A driver listing confirms the GPU is visible. It doesn't prove the model will fit, the CUDA setup is compatible, or a server ran. If your constraints don't match, use the fixture instead of guessing a compatible build.

## Save your evidence

Record your route. For live work, include GPU, driver, Python and runtime versions, and model revision. Never put credentials in your notes. The optional commands are documented here; this course does not claim a verified hardware run for you.

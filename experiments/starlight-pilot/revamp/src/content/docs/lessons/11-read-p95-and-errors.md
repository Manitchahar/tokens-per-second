---
title: "Read p95 without hiding failures"
description: "Tell apart wait time, output rate and the requests that never succeeded."
---

**Outcome:** Explain three numbers together: p95 time to first token, output tokens per second, and failed attempts. **You need:** a benchmark result or Python for the practice below.

## Predict

Which service would you trust: one where most replies start quickly but 1 in 10 fails, or one where replies start a bit later and all finish? Your answer needs both speed and reliability. p95 alone cannot answer the question.

## Try

This is a **made-up practice fixture**, not measured GPU performance. There are 100 attempts, 90 successful streams with timings and ten failures. Run this in Python.

```python
from math import ceil

successful_ttft_ms = sorted([80] * 86 + [200] * 4)
attempted, tokens, seconds = 100, 900, 10
completed = len(successful_ttft_ms)
p95 = successful_ttft_ms[ceil(0.95 * completed) - 1]
print(f"p95={p95} ms; output={tokens / seconds:g} tok/s; "
      f"failed={attempted - completed}/{attempted}")
```

## Check your understanding

The answer is `80 ms; 90 tok/s; failed=10/100`. p95 of successful streams summarizes when nearly all successful replies began. It says nothing about when a failed request would have begun. Never assign a failed attempt a zero time. The fixture uses nearest rank; the real [vLLM calculation](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/benchmarks/serve.py) uses an interpolated percentile, so small samples may differ. Benchmark TTFT starts at client dispatch. It excludes time behind the benchmark client's concurrency cap, so it isn't an end-user SLA. Its output rate divides successful output tokens by elapsed benchmark time. That is not the speed of one person's stream.

## Save your evidence

For the fixture, keep the printed values labeled as practice. From real JSON only, record `completed`, `failed`, `p95_ttft_ms` and `output_throughput` together. Confirm completed plus failed equals 100 timed attempts. If none completes, write p95 as unavailable, even if the file displays zero. Add one sentence explaining why a fast p95 cannot excuse a failed workload.

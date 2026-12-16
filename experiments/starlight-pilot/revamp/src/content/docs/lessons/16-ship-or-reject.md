---
title: "Decide whether to ship or reject"
description: "Turn timing, throughput and correctness into one reviewable engineering decision."
---

**Outcome:** Defend a keep, adopt or investigate decision. **You need:** exactly three valid runs per side for the live report, passing live correctness reports, and the p95 ceiling you chose before looking at tuned results.

## Predict

Suppose tuned serves more output tokens per second but goes over the p95 ceiling. Would you ship it for interactive chat? A tuning decision is about which promise matters. The faster-looking row does not get to change the promise.

## Try

**Practice route:** do not run the live report on fixture files. If the candidate has more output tokens per second but fails a fixed label, write “reject; keep baseline” and explain which gate failed. Record performance as not measured.

**Optional GPU route:** run this report against your six real JSON files. This check rejects incomplete or failed runs; flag those separately as an investigation. Pass your preselected ceiling in milliseconds where the example says `500`; it is a course example, not an industry target.

```bash
python - 500 <<'PY'
import json, math, statistics, sys
from pathlib import Path

ceiling = float(sys.argv[1])
assert math.isfinite(ceiling) and ceiling > 0, "Choose a positive p95 ceiling"
medians = {}
within_budget = {}
for variant, prefix in [("baseline", "baseline"), ("candidate", "tuned")]:
    quality = json.loads(Path(f"evidence/quality-{variant}.json").read_text())
    assert quality["mode"] == "live" and len(quality["cases"]) == 3
    assert all(row["passed"] for row in quality["cases"]), f"{variant}: quality failed"
    times, rates = [], []
    for i in range(1, 4):
        data = json.loads(Path(f"evidence/{prefix}-{i}.json").read_text())
        assert data["completed"] == 100 and data["failed"] == 0, f"{variant} {i}: failures"
        delay, rate = data["p95_ttft_ms"], data["output_throughput"]
        assert isinstance(delay, (int, float)) and math.isfinite(delay) and delay > 0, "No measured p95"
        assert isinstance(rate, (int, float)) and math.isfinite(rate) and rate > 0, "No measured throughput"
        print(variant, i, f"p95={delay:.1f} ms", f"output={rate:.1f} tok/s")
        times.append(delay)
        rates.append(rate)
    medians[variant] = statistics.median(rates)
    within_budget[variant] = all(delay <= ceiling for delay in times)
print("All runs under budget:", within_budget)
print("Median output rates:", medians)
PY
```

## Check your understanding

Adopt only if quality holds, the candidate stays within the limit, and its speed benefit is large enough to stand apart from run-to-run variation. If evidence is mixed or the script stops, report which line failed and why. If the baseline also misses the budget, you have not shown a safe serving configuration merely by improving one number. Benchmark TTFT begins at client dispatch; it excludes waiting before the benchmark concurrency cap lets the request start and is not an end-user SLA. These metric fields come from the [versioned benchmark implementation](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/benchmarks/serve.py).

## Save your evidence

In `evidence/decision.md`, state the change, fixed workload, per-run results, failures, ceiling, likely bottleneck, and your decision. Distinguish what you measured from what you infer. Include exact commands so someone can reproduce your claim. If you only used fixtures, report a practiced decision, not an engine speedup.
